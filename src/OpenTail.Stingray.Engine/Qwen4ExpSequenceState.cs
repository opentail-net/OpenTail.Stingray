namespace OpenTail.Stingray.Engine;

/// <summary>
/// Mutable, conversation-specific state of one qwen4exp sequence (Phase 1 of the Qwen 3.8 plan).
/// Model weights and model-wide configuration are not stored here. Execution scratch (the per-token
/// residual stream, matmul buffers) stays in <see cref="Qwen4ExpForwardPass"/> because it is rebuilt on every call.
/// Clone, Restore and Dispose are deep: nothing is shared between two states except immutable model tables.
/// </summary>
public sealed class Qwen4ExpSequenceState : IDisposable
{
    private bool _disposed;

    /// <summary>GDN depthwise conv history per layer (empty for attention layers).</summary>
    public float[][] GdnConvState { get; private set; }

    /// <summary>GDN recurrent matrix state per layer, FP32 (empty for attention layers).</summary>
    public float[][] GdnState { get; private set; }

    /// <summary>PLE depthwise conv history, [histSlots * hcDim].</summary>
    public float[] PleConvHistory { get; private set; }

    /// <summary>Number of tokens pushed through the PLE path so far.</summary>
    public int PleTokensSeen { get; set; }

    /// <summary>Absolute position after the last forwarded token (0 for a fresh sequence).</summary>
    public int TokensProcessed { get; set; }

    /// <summary>PLE n-gram token history (null when the model has no PLE table).</summary>
    public Qwen4ExpPleHasher? PleHasher { get; private set; }

    /// <summary>QSA attention K/V and indexer history, one list per layer.</summary>
    public List<float[]>[] QsaKeyCache { get; private set; }
    public List<float[]>[] QsaValCache { get; private set; }
    public List<float[]>[] QsaRawIndexKCache { get; private set; }
    public List<float[]>[] QsaPooledKeys { get; private set; }

    public Qwen4ExpSequenceState(
        int numLayers,
        Func<int, bool> isRecurrent,
        int gdnConvLength,
        int gdnStateLength,
        int pleHistoryLength,
        Qwen4ExpPleHasher? pleHasher)
    {
        GdnConvState = new float[numLayers][];
        GdnState = new float[numLayers][];
        for (int l = 0; l < numLayers; l++)
        {
            if (isRecurrent(l))
            {
                GdnConvState[l] = new float[Math.Max(1, gdnConvLength)];
                GdnState[l] = new float[Math.Max(1, gdnStateLength)];
            }
            else
            {
                GdnConvState[l] = Array.Empty<float>();
                GdnState[l] = Array.Empty<float>();
            }
        }

        PleConvHistory = new float[pleHistoryLength];
        PleHasher = pleHasher;

        QsaKeyCache = EmptyLists(numLayers);
        QsaValCache = EmptyLists(numLayers);
        QsaRawIndexKCache = EmptyLists(numLayers);
        QsaPooledKeys = EmptyLists(numLayers);
    }

    private Qwen4ExpSequenceState(Qwen4ExpSequenceState source)
    {
        GdnConvState = CopyArrays(source.GdnConvState);
        GdnState = CopyArrays(source.GdnState);
        PleConvHistory = (float[])source.PleConvHistory.Clone();
        PleTokensSeen = source.PleTokensSeen;
        TokensProcessed = source.TokensProcessed;
        PleHasher = source.PleHasher?.Clone();
        QsaKeyCache = CopyLists(source.QsaKeyCache);
        QsaValCache = CopyLists(source.QsaValCache);
        QsaRawIndexKCache = CopyLists(source.QsaRawIndexKCache);
        QsaPooledKeys = CopyLists(source.QsaPooledKeys);
    }

    /// <summary>
    /// Bytes a sequence holds before its first token, with the same sizing rule as the constructor: the GDN conv and
    /// recurrent state of each recurrent layer, and the PLE conv history. The QSA caches and the PLE hasher grow with
    /// tokens and are not included. Used to charge a retained prefix's fixed state against its cache budget.
    /// </summary>
    public static long FixedFloatBytes(
        int numLayers, Func<int, bool> isRecurrent, int gdnConvLength, int gdnStateLength, int pleHistoryLength)
    {
        long floats = pleHistoryLength;
        for (int l = 0; l < numLayers; l++)
            if (isRecurrent(l)) floats += Math.Max(1, gdnConvLength) + Math.Max(1, gdnStateLength);
        return floats * sizeof(float);
    }

    /// <summary>
    /// Bytes one token adds to a sequence's growing state, by the rows the forward pass writes per token: K and V for
    /// every attention layer; for each attention layer that has an indexer, the raw indexer key (one per token) and the
    /// pooled key (one per <paramref name="indexerKPool"/> tokens, amortised and rounded up); and, when PLE is present,
    /// one token in its history (an int).
    /// </summary>
    public static long PerTokenBytes(
        int attentionLayers, int indexerLayers, int numHeadsKv, int headDim, int indexerKeyLength, int indexerKPool, bool hasPle)
    {
        long kv = 2L * numHeadsKv * headDim * sizeof(float);
        long keyRow = (long)indexerKeyLength * sizeof(float);
        long pooledPerToken = indexerKPool > 0 ? (keyRow + indexerKPool - 1) / indexerKPool : keyRow;
        long bytes = attentionLayers * kv + indexerLayers * (keyRow + pooledPerToken);
        if (hasPle) bytes += sizeof(int);
        return bytes;
    }

    /// <summary>
    /// Bytes this state holds beyond the QSA rows it shares with its clones: the GDN and PLE conv buffers, one reference
    /// per row in each QSA list (the list spines), and this copy's PLE token history. Counted from the real arrays and
    /// lists, so it is exact for the state as it stands.
    /// </summary>
    public long HeldBytes
    {
        get
        {
            long floats = PleConvHistory.Length;
            for (int l = 0; l < GdnConvState.Length; l++)
                floats += GdnConvState[l].Length + GdnState[l].Length;

            long references = 0;
            for (int l = 0; l < QsaKeyCache.Length; l++)
                references += QsaKeyCache[l].Count + QsaValCache[l].Count + QsaRawIndexKCache[l].Count + QsaPooledKeys[l].Count;

            long hasherBytes = (long)(PleHasher?.HistoryLength ?? 0) * sizeof(int);
            return floats * sizeof(float) + references * IntPtr.Size + hasherBytes;
        }
    }

    /// <summary>Deep copy: the clone and this sequence can continue independently.</summary>
    public Qwen4ExpSequenceState Clone()
    {
        ThrowIfDisposed();
        return new Qwen4ExpSequenceState(this);
    }

    /// <summary>Snapshot of the current state; restore it later with <see cref="Restore"/>.</summary>
    public Qwen4ExpSequenceState Snapshot() => Clone();

    /// <summary>Replaces this sequence's state with a deep copy of <paramref name="snapshot"/>.</summary>
    public void Restore(Qwen4ExpSequenceState snapshot)
    {
        ThrowIfDisposed();
        var copy = snapshot.Clone();
        GdnConvState = copy.GdnConvState;
        GdnState = copy.GdnState;
        PleConvHistory = copy.PleConvHistory;
        PleTokensSeen = copy.PleTokensSeen;
        TokensProcessed = copy.TokensProcessed;
        PleHasher = copy.PleHasher;
        QsaKeyCache = copy.QsaKeyCache;
        QsaValCache = copy.QsaValCache;
        QsaRawIndexKCache = copy.QsaRawIndexKCache;
        QsaPooledKeys = copy.QsaPooledKeys;
    }

    /// <summary>
    /// Rolls the trunk back to a position inside a speculative-verify block from per-position copies taken while the
    /// block ran: the GDN recurrent and conv states of each recurrent layer among the first <paramref name="trunkLayers"/>,
    /// the PLE conv history, token count and hasher, and the QSA rows truncated to the position (attention and indexer
    /// rows are append-only, so the rows up to the position are exactly the ones it had). Layers from
    /// <paramref name="trunkLayers"/> on (the MTP head's slot) are left alone: the block never writes them.
    /// </summary>
    internal void RestoreVerifyPosition(int tokensProcessed, int trunkLayers, float[]?[] gdnState, float[]?[] gdnConv,
        float[] pleConvHistory, int pleTokensSeen, Qwen4ExpPleHasher? pleHasher, int indexerKPool)
    {
        ThrowIfDisposed();
        for (int l = 0; l < trunkLayers; l++)
        {
            if (gdnState[l] is { } s) s.AsSpan().CopyTo(GdnState[l]);
            if (gdnConv[l] is { } c) c.AsSpan().CopyTo(GdnConvState[l]);
            Truncate(QsaKeyCache[l], tokensProcessed);
            Truncate(QsaValCache[l], tokensProcessed);
            Truncate(QsaRawIndexKCache[l], tokensProcessed);
            if (indexerKPool > 0) Truncate(QsaPooledKeys[l], tokensProcessed / indexerKPool);
        }
        pleConvHistory.AsSpan().CopyTo(PleConvHistory);
        PleTokensSeen = pleTokensSeen;
        if (pleHasher != null) PleHasher = pleHasher.Clone();
        TokensProcessed = tokensProcessed;

        static void Truncate(List<float[]> list, int count)
        {
            if (count < list.Count) list.RemoveRange(count, list.Count - count);
        }
    }

    // ── Saving to bytes (cold sessions: suspend a conversation to disk, restore it later) ──
    // Layout, little-endian: magic "Q4ES", version, layer count, TokensProcessed, PleTokensSeen; per layer the GDN conv and
    // recurrent arrays (length + floats); the PLE conv history (length + floats); the PLE hasher's token history (count + ints,
    // -1 when there is no hasher); per layer, for each QSA list (K, V, raw indexer K, pooled indexer K): row count, row length,
    // then the rows' floats. Every float is written exactly, so a restored sequence continues bit-identically.
    private const uint SaveMagic = 0x53453451; // "Q4ES"
    private const int SaveVersion = 1;

    /// <summary>The whole state as bytes (<see cref="Import"/> reads it back into a state of the same model).</summary>
    public byte[] Export()
    {
        ThrowIfDisposed();
        long size = 4 + 4 + 4 + 4 + 4;
        for (int l = 0; l < GdnState.Length; l++) size += 8 + 4L * (GdnConvState[l].Length + GdnState[l].Length);
        size += 4 + 4L * PleConvHistory.Length;
        size += 4 + 4L * (PleHasher?.HistoryLength ?? 0);
        for (int l = 0; l < QsaKeyCache.Length; l++)
            foreach (var list in new[] { QsaKeyCache[l], QsaValCache[l], QsaRawIndexKCache[l], QsaPooledKeys[l] })
                size += 8 + 4L * list.Count * (list.Count > 0 ? list[0].Length : 0);
        if (size > Array.MaxLength)
            throw new NotSupportedException(
                $"qwen4exp sequence state is {size / (1024 * 1024)} MiB, past the {Array.MaxLength / (1024 * 1024)} MiB a single save buffer holds.");

        var bytes = GC.AllocateUninitializedArray<byte>((int)size);
        var w = new SpanWriter(bytes);
        w.U32(SaveMagic); w.I32(SaveVersion); w.I32(GdnState.Length); w.I32(TokensProcessed); w.I32(PleTokensSeen);
        for (int l = 0; l < GdnState.Length; l++) { w.Floats(GdnConvState[l]); w.Floats(GdnState[l]); }
        w.Floats(PleConvHistory);
        if (PleHasher is { } h)
        {
            var hist = h.History;
            w.I32(hist.Count);
            for (int i = 0; i < hist.Count; i++) w.I32(hist[i]);
        }
        else w.I32(-1);
        for (int l = 0; l < QsaKeyCache.Length; l++)
            foreach (var list in new[] { QsaKeyCache[l], QsaValCache[l], QsaRawIndexKCache[l], QsaPooledKeys[l] })
                w.Rows(list);
        if (w.Position != bytes.Length) throw new InvalidOperationException("qwen4exp state export size mismatch.");
        return bytes;
    }

    /// <summary>
    /// Replaces this state with one written by <see cref="Export"/> from a state of the same model (same layer layout and
    /// buffer sizes, which are checked). Bad or truncated bytes throw <see cref="InvalidDataException"/> and leave the
    /// state reset (empty), never half-loaded.
    /// </summary>
    public void Import(ReadOnlySpan<byte> bytes)
    {
        ThrowIfDisposed();
        try
        {
            ImportCore(bytes);
        }
        catch (Exception ex) when (ex is InvalidDataException or ArgumentOutOfRangeException or ArgumentException)
        {
            Reset();
            throw ex as InvalidDataException ?? new InvalidDataException("Truncated or corrupt qwen4exp sequence state.", ex);
        }
    }

    private void ImportCore(ReadOnlySpan<byte> bytes)
    {
        var r = new SpanReader(bytes);
        if (r.U32() != SaveMagic) throw new InvalidDataException("Not a qwen4exp sequence state.");
        int version = r.I32();
        if (version != SaveVersion) throw new InvalidDataException($"qwen4exp sequence state version {version}; this build reads {SaveVersion}.");
        int layers = r.I32();
        if (layers != GdnState.Length) throw new InvalidDataException($"Saved state has {layers} layers; this model has {GdnState.Length}.");
        int tokensProcessed = r.I32(), pleSeen = r.I32();
        for (int l = 0; l < layers; l++) { r.FloatsInto(GdnConvState[l]); r.FloatsInto(GdnState[l]); }
        r.FloatsInto(PleConvHistory);
        int histCount = r.I32();
        if ((histCount < 0) != (PleHasher is null)) throw new InvalidDataException("Saved state and model disagree on the PLE hasher.");
        if (PleHasher is { } h)
        {
            h.Reset();
            for (int i = 0; i < histCount; i++) h.PushToken(r.I32());
        }
        for (int l = 0; l < layers; l++)
            foreach (var list in new[] { QsaKeyCache[l], QsaValCache[l], QsaRawIndexKCache[l], QsaPooledKeys[l] })
                r.RowsInto(list);
        if (r.Position != bytes.Length) throw new InvalidDataException("Trailing bytes after the qwen4exp sequence state.");
        TokensProcessed = tokensProcessed;
        PleTokensSeen = pleSeen;
    }

    private ref struct SpanWriter(Span<byte> dst)
    {
        private readonly Span<byte> _dst = dst;
        public int Position;
        public void U32(uint v) { System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(_dst.Slice(Position), v); Position += 4; }
        public void I32(int v) { System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(_dst.Slice(Position), v); Position += 4; }
        public void Floats(float[] a)
        {
            I32(a.Length);
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(a.AsSpan()).CopyTo(_dst.Slice(Position));
            Position += a.Length * 4;
        }
        public void Rows(List<float[]> rows)
        {
            int len = rows.Count > 0 ? rows[0].Length : 0;
            I32(rows.Count); I32(len);
            foreach (var row in rows)
            {
                if (row.Length != len) throw new InvalidOperationException("qwen4exp state rows of one list differ in length.");
                System.Runtime.InteropServices.MemoryMarshal.AsBytes(row.AsSpan()).CopyTo(_dst.Slice(Position));
                Position += len * 4;
            }
        }
    }

    private ref struct SpanReader(ReadOnlySpan<byte> src)
    {
        private readonly ReadOnlySpan<byte> _src = src;
        public int Position;
        public uint U32() { uint v = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(_src.Slice(Position)); Position += 4; return v; }
        public int I32() { int v = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(_src.Slice(Position)); Position += 4; return v; }
        public void FloatsInto(float[] a)
        {
            int n = I32();
            if (n != a.Length) throw new InvalidDataException($"Saved buffer has {n} floats; this model's has {a.Length}.");
            _src.Slice(Position, n * 4).CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(a.AsSpan()));
            Position += n * 4;
        }
        public void RowsInto(List<float[]> rows)
        {
            int count = I32(), len = I32();
            if (count < 0 || len < 0) throw new InvalidDataException("Negative row count or length in a qwen4exp state.");
            rows.Clear();
            rows.Capacity = Math.Max(rows.Capacity, count);
            for (int i = 0; i < count; i++)
            {
                var row = new float[len];
                _src.Slice(Position, len * 4).CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(row.AsSpan()));
                Position += len * 4;
                rows.Add(row);
            }
        }
    }

    /// <summary>Returns the sequence to the state of a fresh sequence (no tokens seen).</summary>
    public void Reset()
    {
        ThrowIfDisposed();
        PleTokensSeen = 0;
        TokensProcessed = 0;
        PleHasher?.Reset();
        Array.Clear(PleConvHistory);
        for (int l = 0; l < GdnConvState.Length; l++)
        {
            if (GdnConvState[l].Length > 0) Array.Clear(GdnConvState[l]);
            if (GdnState[l].Length > 0) Array.Clear(GdnState[l]);
            QsaKeyCache[l].Clear();
            QsaValCache[l].Clear();
            QsaRawIndexKCache[l].Clear();
            QsaPooledKeys[l].Clear();
        }
    }

    /// <summary>True once the sequence is disposed; a disposed sequence rejects further use.</summary>
    public bool IsDisposed => _disposed;

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        GdnConvState = Array.Empty<float[]>();
        GdnState = Array.Empty<float[]>();
        PleConvHistory = Array.Empty<float>();
        PleHasher = null;
        QsaKeyCache = Array.Empty<List<float[]>>();
        QsaValCache = Array.Empty<List<float[]>>();
        QsaRawIndexKCache = Array.Empty<List<float[]>>();
        QsaPooledKeys = Array.Empty<List<float[]>>();
    }

    internal void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(Qwen4ExpSequenceState));
    }

    private static List<float[]>[] EmptyLists(int n)
    {
        var lists = new List<float[]>[n];
        for (int l = 0; l < n; l++) lists[l] = new List<float[]>();
        return lists;
    }

    private static float[][] CopyArrays(float[][] src)
    {
        var dst = new float[src.Length][];
        for (int l = 0; l < src.Length; l++) dst[l] = (float[])src[l].Clone();
        return dst;
    }

    /// <summary>
    /// Copies the QSA history lists but shares their rows. A row is written once, when it is appended, and never
    /// changed afterwards (the forward pass only appends and reads), so a copy can share the rows and copy only the
    /// list spine. Without this, every snapshot duplicated the whole attention history (the per-session doubling).
    /// </summary>
    private static List<float[]>[] CopyLists(List<float[]>[] src)
    {
        var dst = new List<float[]>[src.Length];
        for (int l = 0; l < src.Length; l++)
            dst[l] = new List<float[]>(src[l]);
        return dst;
    }
}
