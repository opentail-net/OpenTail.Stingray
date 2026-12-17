namespace OpenTail.Stingray.Engine;

/// <summary>
/// Adapter that lets <see cref="ContinuousBatchingEngine"/> drive a qwen4exp model (Phase 2 of the Qwen 3.8 plan).
/// Each admitted request gets its own <see cref="Qwen4ExpSequenceState"/>; the model weights are shared. The first
/// version runs the requests of a batch one after another through the per-sequence forward pass, which is the
/// sequential path the plan asks for. Batched GEMM is not used, so no numerics change relative to single-sequence runs.
/// </summary>
public sealed class Qwen4ExpBatchedForwardPass : IBatchedForwardPass, IPrefixCacheableBatchedForwardPass
{
    private readonly Qwen4ExpForwardPass _pass;
    private readonly int _kvBytesPerToken;
    private readonly int _maxSeqLen;

    public Qwen4ExpBatchedForwardPass(Qwen4ExpForwardPass pass, Qwen4ExpHyperparams hp, int numLayers)
    {
        _pass = pass ?? throw new ArgumentNullException(nameof(pass));
        ArgumentNullException.ThrowIfNull(hp);
        _maxSeqLen = pass.MaxSeqLen; // honour the pass's configured context cap, not native length

        // Growing per-token state, counted exactly by the pass: K and V rows, the raw and pooled indexer keys of each
        // attention layer that has an indexer, and the PLE token history.
        _kvBytesPerToken = (int)Math.Min(int.MaxValue, pass.PerTokenStateBytes);
    }

    public ISequenceKvCache CreateCache() => new Cache(_pass.CreateSequenceState());

    public ReadOnlySpan<float> PrefillWithCache(IReadOnlyList<int> tokens, ISequenceKvCache cache, int startPos = 0)
    {
        var c = ToCache(cache);
        MarkTurnStart(c, startPos);
        var last = _pass.PrefillSequence(tokens, startPos, c.State, wantLogits: true);
        c.LastPrefillEnd = startPos + tokens.Count;
        return last;
    }

    public float[]?[] PrefillPackedMulti(
        ReadOnlyMemory<int>[] chunks, int[] startPos, ISequenceKvCache[] caches, bool[] wantLogits)
    {
        var result = new float[]?[chunks.Length];
        for (int s = 0; s < chunks.Length; s++)
        {
            var c = ToCache(caches[s]);
            var span = chunks[s].Span;
            MarkTurnStart(c, startPos[s]);
            if (span.Length > 0)
            {
                var last = _pass.PrefillSequence(span.ToArray(), startPos[s], c.State, wantLogits[s]);
                if (wantLogits[s]) result[s] = last.ToArray();
            }
            c.LastPrefillEnd = startPos[s] + span.Length;
        }
        return result;
    }

    public float[][] BatchForwardMulti(int[] tokens, int[] positions, ISequenceKvCache[] caches)
    {
        var result = new float[tokens.Length][];
        for (int s = 0; s < tokens.Length; s++)
            result[s] = _pass.Forward(tokens[s], positions[s], ToCache(caches[s]).State).ToArray();
        return result;
    }

    public bool SnapKvEnabled => false;

    public long KvBytesPerToken => _kvBytesPerToken;

    /// <summary>Recurrent conv and state plus PLE history, held by every sequence whatever its length.</summary>
    public long FixedBytesPerSequence => _pass.FixedStateBytesPerSequence;

    /// <summary>A turn that starts after earlier positions keeps a turn-start snapshot (see <see cref="MarkTurnStart"/>).</summary>
    public bool KeepsTurnSnapshot => true;

    public int MaxSeqLen => _maxSeqLen;

    public bool PrefillDequantCacheActive => false;

    /// <summary>Recurrent state has no pages: a prefix is any token count, captured as a deep copy.</summary>
    public int PrefixCacheBlockSize => 1;

    /// <summary>Recurrent state cannot be rolled back, so the engine must capture at the exact boundary.</summary>
    public bool RequiresExactPrefixBoundary => true;

    /// <summary>
    /// Deep copy of the sequence at exactly <paramref name="prefixLength"/> tokens. The recurrent GDN state cannot be
    /// rolled back, so capture is only valid when the sequence stands at that position.
    /// </summary>
    public ISequenceKvCache CapturePrefix(ISequenceKvCache cache, int prefixLength)
    {
        var state = ToCache(cache).State;
        if (state.TokensProcessed != prefixLength)
            throw new InvalidOperationException(
                $"qwen4exp prefix capture at {prefixLength} but the sequence stands at {state.TokensProcessed}.");
        return new Cache(state.Clone());
    }

    /// <summary>A writable sequence starting from a copy of the retained prefix.</summary>
    public ISequenceKvCache ForkPrefix(ISequenceKvCache prefix) => new Cache(ToCache(prefix).State.Clone());

    public void BindToCurrentThread() { }

    private static Cache ToCache(ISequenceKvCache cache) =>
        cache as Cache ?? throw new ArgumentException("Cache was not created by this Qwen4Exp forward pass.", nameof(cache));

    /// <summary>
    /// A prefill that does not continue the previous prefill chunk starts a new turn. Its state is kept as the turn-start
    /// snapshot, so a cancelled or failed turn can be rolled back to exactly that position.
    /// </summary>
    private static void MarkTurnStart(Cache c, int startPos)
    {
        if (startPos > 0 && startPos != c.LastPrefillEnd && c.State.TokensProcessed == startPos)
        {
            c.TurnSnapshot?.Dispose();
            c.TurnSnapshot = c.State.Clone();
        }
    }

    /// <summary>A sequence cache. Rewinds only to the turn-start snapshot (or to an empty sequence).</summary>
    private sealed class Cache(Qwen4ExpSequenceState state) : ISequenceKvCache, IRewindableSequenceKvCache, ISnapshotAccountedSequenceKvCache,
        IPersistableSequenceKvCache
    {
        public Qwen4ExpSequenceState State { get; } = state;

        /// <summary>The whole sequence state (cold sessions: suspend to disk). See <see cref="Qwen4ExpSequenceState.Export"/>.</summary>
        public byte[] ExportKvState() => State.Export();

        /// <summary>
        /// The state as it stands, as a snapshot that is written later, possibly on another thread (saved caches). Taking
        /// it is cheap: the QSA rows are shared. See <see cref="Qwen4ExpSequenceState.ExportTo"/>.
        /// </summary>
        public SavedStateBody SnapshotKvState() => new Qwen4ExpStateBody(State.Snapshot());

        /// <summary>Restores a state written by <see cref="ExportKvState"/>; the cache then stands at that state's position.</summary>
        public void ImportKvState(ReadOnlySpan<byte> kvStateBytes)
        {
            State.Import(kvStateBytes);
            AfterImport();
        }

        /// <summary>
        /// Streams <paramref name="length"/> bytes of a state written by <see cref="ExportTo"/> into this cache, without a
        /// buffer the size of the state. The cache stands at that state's position afterwards.
        /// </summary>
        public void ImportKvState(Stream kvState, long length)
        {
            State.ImportFrom(kvState, length);
            AfterImport();
        }

        private void AfterImport()
        {
            TurnSnapshot?.Dispose();
            TurnSnapshot = null;
            LastPrefillEnd = -1;
        }

        /// <summary>The turn-start snapshot's own bytes: its buffers, its list references and its PLE history copy.</summary>
        public long HeldSnapshotBytes => TurnSnapshot?.HeldBytes ?? 0;

        /// <summary>Position of the last completed prefill chunk; -1 when none, so a new prefill starts a new turn.</summary>
        public int LastPrefillEnd { get; set; } = -1;

        /// <summary>State at the start of the current turn (null when none is held).</summary>
        public Qwen4ExpSequenceState? TurnSnapshot { get; set; }

        public int LogicalPosition => State.TokensProcessed;

        public bool CanRewindTo(int logicalPosition) =>
            logicalPosition == 0 || (TurnSnapshot is not null && TurnSnapshot.TokensProcessed == logicalPosition);

        public void RewindTo(int logicalPosition)
        {
            if (!CanRewindTo(logicalPosition))
                throw new InvalidOperationException($"qwen4exp cannot rewind to {logicalPosition}.");
            if (logicalPosition == 0)
                State.Reset();
            else
                State.Restore(TurnSnapshot!);
            TurnSnapshot?.Dispose();
            TurnSnapshot = null;
            LastPrefillEnd = -1;
        }

        public void Dispose()
        {
            TurnSnapshot?.Dispose();
            TurnSnapshot = null;
            State.Dispose();
        }
    }
}
