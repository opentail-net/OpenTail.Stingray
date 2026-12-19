namespace OpenTail.Stingray.Engine;

/// <summary>
/// Adapter that lets <see cref="ContinuousBatchingEngine"/> drive a qwen4exp model (Phase 2 of the Qwen 3.8 plan).
/// Requests share weights and verification scratch. Each has a separate sequence state,
/// latest hidden row and draft vocabulary window. The scheduler visits requests in turn,
/// verifying several positions at once for eligible greedy requests.
/// </summary>
public sealed class Qwen4ExpBatchedForwardPass : IBatchedForwardPass, IPrefixCacheableBatchedForwardPass
{
    private readonly Qwen4ExpForwardPass _pass;
    private readonly int _kvBytesPerToken;
    private readonly int _maxSeqLen;
    private readonly SpeculationSettings _spec;
    private readonly bool _shareGdnProjections;

    public Qwen4ExpBatchedForwardPass(Qwen4ExpForwardPass pass, Qwen4ExpHyperparams hp, int numLayers,
        bool? shareGdnProjections = null)
        : this(pass, hp, EngineEnvironment.ReadTuning().Speculation)
    {
        if (shareGdnProjections.HasValue) _shareGdnProjections = shareGdnProjections.Value;
    }

    internal Qwen4ExpBatchedForwardPass(Qwen4ExpForwardPass pass, Qwen4ExpHyperparams hp, SpeculationSettings spec)
    {
        _shareGdnProjections = Environment.GetEnvironmentVariable("STINGRAY_Q4E_SHARE_GDN") != "0";
        _spec = spec;
        _pass = pass ?? throw new ArgumentNullException(nameof(pass));
        ArgumentNullException.ThrowIfNull(hp);
        _maxSeqLen = pass.MaxSeqLen; // honour the pass's configured context cap, not native length

        // Growing per-token state, counted exactly by the pass: K and V rows, the raw and pooled indexer keys of each
        // attention layer that has an indexer, and the PLE token history.
        _kvBytesPerToken = (int)Math.Min(int.MaxValue, pass.PerTokenStateBytes + pass.DraftCacheBytesPerToken);
    }

    public ISequenceKvCache CreateCache() => new Cache(_pass.CreateSequenceState());

    public ReadOnlySpan<float> PrefillWithCache(IReadOnlyList<int> tokens, ISequenceKvCache cache, int startPos = 0)
    {
        var c = ToCache(cache);
        return Prefill(tokens, c, startPos, wantLogits: true);
    }

    public float[]?[] PrefillPackedMulti(
        ReadOnlyMemory<int>[] chunks, int[] startPos, ISequenceKvCache[] caches, bool[] wantLogits)
    {
        var result = new float[]?[chunks.Length];
        for (int s = 0; s < chunks.Length; s++)
        {
            var c = ToCache(caches[s]);
            var span = chunks[s].Span;
            var last = Prefill(span.ToArray(), c, startPos[s], wantLogits[s]);
            if (wantLogits[s] && span.Length > 0) result[s] = last.ToArray();
        }
        return result;
    }

    // A retained session may need a per-token reservation or a rollback to the
    // turn boundary. The scheduler keeps it on the plain, one-token path.
    internal void PrepareDrafts(ISequenceKvCache cache, SamplingParams sp, int uncached)
    {
        var c = ToCache(cache);
        c.Draft = _spec.MtpEnabled && _spec.BatchVerify && _pass.SupportsBatchVerify &&
            _pass.HasMtpHead && (sp.SpecType == SpecType.Mtp || (sp.SpecType == SpecType.Auto && _pass.MtpAutoEligible)) &&
            sp.Temperature <= 0 && !sp.HasHistoryPenalty && sp.LogitBias is not { Count: > 0 } &&
            sp.Constraint is null && sp.AllowedChoices is not { Count: > 0 } &&
            sp.MaxThinkingTokens <= 0 && sp.MaxNewTokens > 1 && sp.SpecDraftNMax <= 1 && _spec.MtpDraftN <= 1 &&
            _pass.MtpHistoryMaxTokens > _pass.MaxBatchVerifyTokens && MtpDecoder.CanAmortizeReplay(sp, uncached) &&
            (c.LogicalPosition == 0 || (c.LastHidden != null && c.State.QsaKeyCache[_pass.NumLayers].Count == c.LogicalPosition));
    }

    private ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, Cache c, int start, bool wantLogits)
    {
        MarkTurnStart(c, start);
        c.LastPrefillEnd = start + tokens.Count;
        if (!c.Draft || tokens.Count == 0)
        {
            c.LastHidden = null;
            return _pass.PrefillSequence(tokens, start, c.State, wantLogits);
        }
        // A caller can disable scheduler chunking. Still bound the head replay to
        // one trunk chunk and leave room for the previous chunk's final hidden.
        int size = _pass.DraftPrefillSize;
        int[] ids = tokens as int[] ?? tokens.ToArray();
        float[] last = [];
        for (int offset = 0; offset < ids.Length; offset += size)
        {
            var part = new ArraySegment<int>(ids, offset, Math.Min(size, ids.Length - offset));
            int position = start + offset;
            bool final = wantLogits && offset + part.Count == ids.Length;
            last = _pass.WithDraftWindow(c.State, c.LastHidden, ref c.RecentHigh, () =>
            {
                var logits = _pass.PrefillWithHead(part, position, final);
                c.LastHidden = _pass.LastHidden.ToArray();
                return logits;
            });
        }
        return last;
    }

    internal MtpDecoder? StartDrafts(ISequenceKvCache cache, int[] prompt, float[] logits)
    {
        var c = ToCache(cache);
        if (!c.Draft || c.LastHidden is null) return null;
        var decoder = new MtpDecoder(_pass, _spec);
        decoder.Initialize(prompt.Length, logits, c.LastHidden);
        if (MtpDecoder.CopyDraftsByDefault(_pass)) decoder.EnableCopyDrafts(prompt);
        return decoder;
    }

    internal int VerifyBlock(ISequenceKvCache cache, MtpDecoder decoder, int pending, int limit,
        System.Collections.Immutable.ImmutableArray<int> stops, List<int> accepted)
    {
        var c = ToCache(cache);
        return _pass.WithDraftWindow(c.State, c.LastHidden, ref c.RecentHigh, () =>
        {
            int next = decoder.DecodeGreedyBlock(pending, limit, stops.AsSpan(), accepted);
            c.LastHidden = _pass.LastHidden.ToArray();
            return next;
        });
    }

    internal float[] ForwardOne(int token, int position, ISequenceKvCache cache)
    {
        var c = ToCache(cache);
        c.LastHidden = null;
        return _pass.Forward(token, position, c.State).ToArray();
    }

    public float[][] BatchForwardMulti(int[] tokens, int[] positions, ISequenceKvCache[] caches)
    {
        if (tokens.Length != positions.Length || tokens.Length != caches.Length)
            throw new ArgumentException("Tokens, positions and caches must have equal lengths.");
        var result = new float[tokens.Length][];
        if (_shareGdnProjections && _pass.CanShareGdn && tokens.Length is >= 2 and <= 4)
        {
            var states = caches.Select(c => ToCache(c).State).ToArray();
            if (states.Distinct().Count() == states.Length)
            {
                foreach (var cache in caches) ToCache(cache).LastHidden = null;
                return _pass.ForwardSharedGdn(tokens, positions, states);
            }
        }
        // Bound temporary logits storage. The trunk still advances each independent state in order.
        // The shared output projection reads the Q8_0 weights once for the group.
        const int maxHeadBatch = 4;
        if (_pass.CanBatchHead)
        {
            int start = 0, width = _pass.HeadInputSize;
            for (; start + 1 < tokens.Length;)
            {
                int count = Math.Min(maxHeadBatch, tokens.Length - start);
                var inputs = new float[checked(count * width)];
                for (int i = 0; i < count; i++)
                {
                    var c = ToCache(caches[start + i]);
                    c.LastHidden = null;
                    _pass.ForwardHeadInput(tokens[start + i], positions[start + i], c.State, inputs.AsSpan(i * width, width));
                }
                var logits = _pass.ProjectHeadInputs(inputs, count);
                Array.Copy(logits, 0, result, start, count);
                start += count;
            }
            if (start < tokens.Length) result[start] = ForwardOne(tokens[start], positions[start], caches[start]);
            return result;
        }
        for (int s = 0; s < tokens.Length; s++)
            result[s] = ForwardOne(tokens[s], positions[s], caches[s]);
        return result;
    }

    public bool SnapKvEnabled => false;

    public long KvBytesPerToken => _kvBytesPerToken;

    /// <summary>Recurrent conv and state plus PLE history, held by every sequence whatever its length.</summary>
    public long FixedBytesPerSequence => _pass.FixedStateBytesPerSequence +
        (_pass.HasMtpHead ? (long)_pass.LastHidden.Length * sizeof(float) : 0);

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
        var c = ToCache(cache);
        var state = c.State;
        if (state.TokensProcessed != prefixLength)
            throw new InvalidOperationException(
                $"qwen4exp prefix capture at {prefixLength} but the sequence stands at {state.TokensProcessed}.");
        return c.Fork();
    }

    /// <summary>A writable sequence starting from a copy of the retained prefix.</summary>
    public ISequenceKvCache ForkPrefix(ISequenceKvCache prefix) => ToCache(prefix).Fork();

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
        public bool Draft;
        public uint RecentHigh;
        public float[]? LastHidden; // immutable row shared with a captured prefix
        public Cache Fork() => new(State.Clone()) { LastHidden = LastHidden, RecentHigh = RecentHigh };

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
