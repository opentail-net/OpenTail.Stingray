using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Standalone CPU forward pass for the llama.cpp <c>bitnet</c> graph (36d818e16 <c>src/models/bitnet.cpp</c>), contracts 1 to 13 of
/// docs/2-coverage/2026-11-29-bitnet-port-plan.md. Per layer: RMS norm, separate Q/K/V (no bias), NEOX RoPE on Q and K, causal
/// attention scaled by 1/sqrt(head_dim), an RMS norm of the attention context (<c>attn_sub_norm</c>) before the output projection,
/// a residual, RMS norm, a SiLU-gated FFN, an RMS norm of the gated product (<c>ffn_sub_norm</c>) before <c>ffn_down</c>, a residual.
/// The output head is the token embedding matrix (tied).
/// Two projection paths, chosen by the number of rows (plan step 13): a single token (decode) reads the F16 weights as stored, which is
/// bandwidth-efficient (F32 would read twice the bytes per token); a batch of tokens (prefill) uses a packed F32 copy of each weight
/// (exact from F16), through the packed GEMM, which reuses every weight across the batch. The token lookup and the output head use the
/// F16 table in both cases.
/// </summary>
internal sealed unsafe class BitNetForwardPass : IForwardPass
{
    // Plain structs, not records: records may not hold pointer fields (CS8908).
    private readonly struct Mat
    {
        public readonly byte* Data;
        public readonly DType Type;
        public readonly int Rows, Cols;

        public Mat(byte* data, DType type, int rows, int cols)
        {
            Data = data; Type = type; Rows = rows; Cols = cols;
        }
    }

    /// <summary>A projection: the F16 weights as stored (single-token path) and their packed F32 copy (batched path).</summary>
    private readonly struct Proj
    {
        public readonly Mat W;
        public readonly PackedLinearF32 P;

        public Proj(Mat w, PackedLinearF32 p)
        {
            W = w; P = p;
        }
    }

    private readonly struct Layer
    {
        public readonly float* AttnNorm, AttnSubNorm, FfnNorm, FfnSubNorm;
        public readonly Proj Q, K, V, O, Gate, Up, Down;

        public Layer(float* attnNorm, Proj q, Proj k, Proj v, Proj o, float* attnSubNorm,
            float* ffnNorm, Proj gate, Proj up, Proj down, float* ffnSubNorm)
        {
            AttnNorm = attnNorm; AttnSubNorm = attnSubNorm; FfnNorm = ffnNorm; FfnSubNorm = ffnSubNorm;
            Q = q; K = k; V = v; O = o; Gate = gate; Up = up; Down = down;
        }
    }

    private readonly int _nLayer, _nEmbd, _nFf, _nHead, _nHeadKv, _headDim, _kvDim, _vocab, _maxSeq;
    private readonly float _eps, _attnScale;
    private readonly float[] _invFreq;
    private readonly Layer[] _layers;
    private readonly Mat _tokEmbd;               // F16 token table: the input lookup and the tied output head
    private readonly float* _outputNorm;
    private readonly float* _kT, _vCache;        // K: [layer][kv head][dimension][position], padded to _maxSeqPad; V: [layer][position][kvDim]
    private readonly int _maxSeqPad;
    private readonly float* _ropeCos, _ropeSin;  // [position][pair]: the cos and sin the per-call evaluation gave, computed once
    // Batch scratch, sized for the longest sequence (maxSeq rows); only the first n rows are used per call.
    private readonly float* _x, _h, _q, _k, _v, _ctx, _ctxN, _attn, _h2, _gate, _up, _act, _actN, _down, _y, _scores;
    private readonly float* _logits;
    private readonly List<nint> _allocations = [];
    private int _len;
    private bool _disposed;

    /// <summary>Factory used by <see cref="BitNetArchitecture"/>. The pass is tracked so the load context disposes it.</summary>
    public static IForwardPass Create(ArchitectureLoadContext ctx)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        var gguf = ctx.Probe.Gguf ?? throw new InvalidOperationException("bitnet: the probe has no GGUF model.");
        var pass = new BitNetForwardPass(gguf, ctx.ContextSize);
        ctx.TrackDisposable(pass);
        return pass;
    }

    public BitNetForwardPass(GgufModel gguf, int requestedContext)
    {
        _nLayer = (int)Meta(gguf, "bitnet.block_count");
        _nEmbd = (int)Meta(gguf, "bitnet.embedding_length");
        _nFf = (int)Meta(gguf, "bitnet.feed_forward_length");
        _nHead = (int)Meta(gguf, "bitnet.attention.head_count");
        _nHeadKv = (int)Meta(gguf, "bitnet.attention.head_count_kv");
        int contextLength = (int)Meta(gguf, "bitnet.context_length");
        _eps = (float)MetaDouble(gguf, "bitnet.attention.layer_norm_rms_epsilon");
        float freqBase = gguf.Metadata.ContainsKey("bitnet.rope.freq_base") ? (float)MetaDouble(gguf, "bitnet.rope.freq_base") : 10000f;

        if (_nEmbd % _nHead != 0) throw new InvalidDataException($"bitnet: embedding_length {_nEmbd} is not a multiple of {_nHead} heads.");
        if (_nHeadKv <= 0 || _nHead % _nHeadKv != 0) throw new InvalidDataException($"bitnet: {_nHead} heads do not group onto {_nHeadKv} KV heads.");
        _headDim = _nEmbd / _nHead;
        if (_headDim % 2 != 0) throw new InvalidDataException($"bitnet: head dimension {_headDim} is odd (NEOX RoPE needs pairs).");
        _kvDim = _nHeadKv * _headDim;
        _attnScale = 1f / MathF.Sqrt(_headDim);

        _vocab = (int)Need(gguf, "token_embd.weight").Dimensions[1];
        _tokEmbd = LoadMat(gguf, "token_embd.weight", _vocab, _nEmbd);

        _maxSeq = Math.Min(requestedContext > 0 ? requestedContext : contextLength, contextLength);
        if (_maxSeq <= 0) throw new InvalidDataException("bitnet: no usable context length.");

        _invFreq = new float[_headDim / 2];
        for (int i = 0; i < _invFreq.Length; i++)
            _invFreq[i] = MathF.Pow(freqBase, -2f * i / _headDim);

        _outputNorm = LoadVec(gguf, "output_norm.weight", _nEmbd);
        _layers = new Layer[_nLayer];
        for (int il = 0; il < _nLayer; il++)
        {
            string p = $"blk.{il}.";
            _layers[il] = new Layer(
                attnNorm: LoadVec(gguf, p + "attn_norm.weight", _nEmbd),
                q: LoadProj(gguf, p + "attn_q.weight", _nEmbd, _nEmbd),
                k: LoadProj(gguf, p + "attn_k.weight", _kvDim, _nEmbd),
                v: LoadProj(gguf, p + "attn_v.weight", _kvDim, _nEmbd),
                o: LoadProj(gguf, p + "attn_output.weight", _nEmbd, _nEmbd),
                attnSubNorm: LoadVec(gguf, p + "attn_sub_norm.weight", _nEmbd),
                ffnNorm: LoadVec(gguf, p + "ffn_norm.weight", _nEmbd),
                gate: LoadProj(gguf, p + "ffn_gate.weight", _nFf, _nEmbd),
                up: LoadProj(gguf, p + "ffn_up.weight", _nFf, _nEmbd),
                down: LoadProj(gguf, p + "ffn_down.weight", _nEmbd, _nFf),
                ffnSubNorm: LoadVec(gguf, p + "ffn_sub_norm.weight", _nFf));
        }

        _maxSeqPad = (_maxSeq + 7) & ~7;
        _kT = Alloc((long)_nLayer * _nHeadKv * _headDim * _maxSeqPad, zero: true);
        _vCache = Alloc((long)_nLayer * _maxSeq * _kvDim, zero: true);
        long rows = _maxSeq;
        _x = Alloc(rows * _nEmbd, zero: false); _h = Alloc(rows * _nEmbd, zero: false);
        _q = Alloc(rows * _nEmbd, zero: false); _k = Alloc(rows * _kvDim, zero: false); _v = Alloc(rows * _kvDim, zero: false);
        _ctx = Alloc(rows * _nEmbd, zero: false); _ctxN = Alloc(rows * _nEmbd, zero: false);
        _attn = Alloc(rows * _nEmbd, zero: false); _h2 = Alloc(rows * _nEmbd, zero: false);
        _gate = Alloc(rows * _nFf, zero: false); _up = Alloc(rows * _nFf, zero: false);
        _act = Alloc(rows * _nFf, zero: false); _actN = Alloc(rows * _nFf, zero: false);
        _down = Alloc(rows * _nEmbd, zero: false); _y = Alloc(_nEmbd, zero: false);
        _scores = Alloc(_maxSeqPad, zero: false); _logits = Alloc(_vocab, zero: false);
        int halfDim = _headDim / 2;
        _ropeCos = Alloc((long)_maxSeq * halfDim, zero: false); _ropeSin = Alloc((long)_maxSeq * halfDim, zero: false);
        for (int pos = 0; pos < _maxSeq; pos++)
            for (int i = 0; i < halfDim; i++)
            {
                float theta = pos * _invFreq[i];
                _ropeCos[(long)pos * halfDim + i] = MathF.Cos(theta);
                _ropeSin[(long)pos * halfDim + i] = MathF.Sin(theta);
            }
    }

    public int VocabSize => _vocab;
    public int MaxSeqLen => _maxSeq;

    public void ResetCache() => _len = 0;

    public void TruncateTo(int length) => _len = Math.Clamp(length, 0, _len);

    public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        if (tokens.Count == 0) throw new ArgumentException("Prefill needs at least one token.", nameof(tokens));
        var batch = new int[tokens.Count];
        for (int i = 0; i < batch.Length; i++) batch[i] = tokens[i];
        return RunBatch(batch, startPos);
    }

    public ReadOnlySpan<float> Forward(int token, int position) => RunBatch(new[] { token }, position);

    /// <summary>One pass over <paramref name="tokens"/> at positions <paramref name="startPos"/>.. ; returns the logits of the last token.</summary>
    private ReadOnlySpan<float> RunBatch(ReadOnlySpan<int> tokens, int startPos)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int n = tokens.Length, e = _nEmbd;
        foreach (int tok in tokens)
            if ((uint)tok >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(tokens), $"Token {tok} is outside the vocabulary ({_vocab}).");
        if (startPos < 0 || startPos + n > _maxSeq)
            throw new ArgumentOutOfRangeException(nameof(startPos), $"Positions {startPos}..{startPos + n - 1} are outside the context ({_maxSeq}).");
        if (startPos > _len) throw new InvalidOperationException($"Position {startPos} skips ahead of the cache length {_len}.");

        long rowBytes = DTypeInfo.ByteSize(e, _tokEmbd.Type);
        for (int t = 0; t < n; t++)
            Dequantize.ToFloat32(new ReadOnlySpan<byte>(_tokEmbd.Data + tokens[t] * rowBytes, checked((int)rowBytes)),
                new Span<float>(_x + (long)t * e, e), _tokEmbd.Type, e);

        for (int il = 0; il < _nLayer; il++)
            LayerBatch(il, startPos, n);

        SimdKernels.RmsNorm(_y, _x + (long)(n - 1) * e, _outputNorm, e, _eps);
        SimdKernels.MatVec(_logits, _tokEmbd.Data, _y, _vocab, e, _tokEmbd.Type);
        _len = Math.Max(_len, startPos + n);
        return new ReadOnlySpan<float>(_logits, _vocab);
    }

    /// <summary>
    /// <c>output[n, outDim] = input[n, inDim] · Wᵀ</c>. One row: the F16 weights as stored (decode). Several rows: the packed F32 GEMM
    /// (prefill). Both are the same mathematical product; they differ only in float summation order.
    /// </summary>
    private static void Project(in Proj p, float* input, float* output, int outDim, int inDim, int n)
    {
        if (n == 1)
            SimdKernels.MatVec(output, p.W.Data, input, outDim, inDim, p.W.Type);
        else
            p.P.Forward(new ReadOnlySpan<float>(input, n * inDim), new Span<float>(output, n * outDim), n);
    }

    private void LayerBatch(int il, int startPos, int n)
    {
        var L = _layers[il];
        int e = _nEmbd, ff = _nFf;

        // Attention block.
        for (int t = 0; t < n; t++)
            SimdKernels.RmsNorm(_h + (long)t * e, _x + (long)t * e, L.AttnNorm, e, _eps);
        Project(L.Q, _h, _q, e, e, n);
        Project(L.K, _h, _k, _kvDim, e, n);
        Project(L.V, _h, _v, _kvDim, e, n);

        for (int t = 0; t < n; t++)
        {
            int pos = startPos + t;
            ApplyRopeNeox(_q + (long)t * e, _nHead, pos);
            ApplyRopeNeox(_k + (long)t * _kvDim, _nHeadKv, pos);
            long row = ((long)il * _maxSeq + pos) * _kvDim;
            float* kRow = _k + (long)t * _kvDim;
            for (int kvh = 0; kvh < _nHeadKv; kvh++)
                for (int d = 0; d < _headDim; d++)
                    _kT[((long)(il * _nHeadKv + kvh) * _headDim + d) * _maxSeqPad + pos] = kRow[kvh * _headDim + d];
            new ReadOnlySpan<float>(_v + (long)t * _kvDim, _kvDim).CopyTo(new Span<float>(_vCache + row, _kvDim));
        }

        for (int t = 0; t < n; t++)
            Attention(il, startPos + t, _q + (long)t * e, _ctx + (long)t * e);

        // attn_sub_norm sits between the attention context and the output projection (bitnet.cpp, attention block).
        for (int t = 0; t < n; t++)
            SimdKernels.RmsNorm(_ctxN + (long)t * e, _ctx + (long)t * e, L.AttnSubNorm, e, _eps);
        Project(L.O, _ctxN, _attn, e, e, n);
        for (int i = 0; i < n * e; i++) _x[i] += _attn[i];   // ffn_inp = attention output + residual

        // Gated FFN.
        for (int t = 0; t < n; t++)
            SimdKernels.RmsNorm(_h2 + (long)t * e, _x + (long)t * e, L.FfnNorm, e, _eps);
        Project(L.Gate, _h2, _gate, ff, e, n);
        Project(L.Up, _h2, _up, ff, e, n);
        for (int i = 0; i < n * ff; i++)
            _act[i] = Silu(_gate[i]) * _up[i];

        // ffn_sub_norm sits between the gated product and ffn_down (bitnet.cpp, FFN block).
        for (int t = 0; t < n; t++)
            SimdKernels.RmsNorm(_actN + (long)t * ff, _act + (long)t * ff, L.FfnSubNorm, ff, _eps);
        Project(L.Down, _actN, _down, e, ff, n);
        for (int i = 0; i < n * e; i++) _x[i] += _down[i];
    }

    /// <summary>
    /// Causal attention for one query row: keys and values at positions 0..<paramref name="pos"/> of this layer. The vector
    /// code runs its lanes over positions (scores) and over dimensions (values), so every element is still accumulated in
    /// the scalar loop's order: the result is bit-identical to the scalar form (the scalar form is the fallback without AVX).
    /// </summary>
    private void Attention(int il, int pos, float* q, float* outCtx)
    {
        int hd = _headDim, group = _nHead / _nHeadKv, len = pos + 1;
        int lenPad = (len + 7) & ~7;
        float* kLayer = _kT + (long)il * _nHeadKv * hd * _maxSeqPad;
        float* vLayer = _vCache + (long)il * _maxSeq * _kvDim;
        float* scores = _scores;
        bool vec = Avx.IsSupported && hd % 8 == 0;
        for (int hh = 0; hh < _nHead; hh++)
        {
            int kvh = hh / group;
            float* qh = q + hh * hd;
            float* outh = outCtx + hh * hd;
            float* kh = kLayer + (long)kvh * hd * _maxSeqPad;   // kh[d * _maxSeqPad + j] is dimension d of key j

            // scores[j] = (sum over d of q[d] * key_j[d]) * scale, the sum over d in order.
            if (vec)
            {
                var scale = Vector256.Create(_attnScale);
                for (int j0 = 0; j0 < lenPad; j0 += 8)
                {
                    var acc = Vector256<float>.Zero;
                    for (int d = 0; d < hd; d++)
                        acc = Avx.Add(acc, Avx.Multiply(Vector256.Create(qh[d]), Avx.LoadVector256(kh + (long)d * _maxSeqPad + j0)));
                    Avx.Store(scores + j0, Avx.Multiply(acc, scale));
                }
            }
            else
            {
                for (int j = 0; j < len; j++)
                {
                    float dot = 0f;
                    for (int d = 0; d < hd; d++) dot += qh[d] * kh[(long)d * _maxSeqPad + j];
                    scores[j] = dot * _attnScale;
                }
            }

            float maxScore = float.NegativeInfinity;
            for (int j = 0; j < len; j++)
                if (scores[j] > maxScore) maxScore = scores[j];

            float sum = 0f;
            for (int j = 0; j < len; j++)
            {
                float w = MathF.Exp(scores[j] - maxScore);
                scores[j] = w;
                sum += w;
            }
            float inv = 1f / sum;
            for (int j = 0; j < len; j++) scores[j] *= inv;

            // outh[d] = sum over positions j, in order, of scores[j] * value_j[d].
            if (vec)
            {
                for (int d0 = 0; d0 < hd; d0 += 8)
                {
                    var acc = Vector256<float>.Zero;
                    for (int j = 0; j < len; j++)
                        acc = Avx.Add(acc, Avx.Multiply(Vector256.Create(scores[j]), Avx.LoadVector256(vLayer + (long)j * _kvDim + kvh * hd + d0)));
                    Avx.Store(outh + d0, acc);
                }
            }
            else
            {
                new Span<float>(outh, hd).Clear();
                for (int j = 0; j < len; j++)
                {
                    float* vj = vLayer + (long)j * _kvDim + kvh * hd;
                    for (int d = 0; d < hd; d++) outh[d] += scores[j] * vj[d];
                }
            }
        }
    }

    /// <summary>NEOX (rotate-half) RoPE: pair i with i + head_dim/2, angle = position * freq_base^(-2i/head_dim).</summary>
    private void ApplyRopeNeox(float* x, int heads, int pos)
    {
        int half = _headDim / 2;
        for (int hh = 0; hh < heads; hh++)
        {
            float* xh = x + hh * _headDim;
            for (int i = 0; i < half; i++)
            {
                float c = _ropeCos[(long)pos * half + i], s = _ropeSin[(long)pos * half + i];
                float x0 = xh[i], x1 = xh[i + half];
                xh[i] = x0 * c - x1 * s;
                xh[i + half] = x0 * s + x1 * c;
            }
        }
    }

    private static float Silu(float v) => v / (1f + MathF.Exp(-v));

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var L in _layers)
        {
            foreach (var p in new[] { L.Q, L.K, L.V, L.O, L.Gate, L.Up, L.Down })
                p.P.Dispose();
        }
        foreach (nint p in _allocations)
            NativeMemory.AlignedFree((void*)p);
        _allocations.Clear();
        GC.SuppressFinalize(this);
    }

    private float* Alloc(long count, bool zero)
    {
        var p = (float*)NativeMemory.AlignedAlloc((nuint)(count * sizeof(float)), 64);
        if (zero) new Span<float>(p, checked((int)count)).Clear();
        _allocations.Add((nint)p);
        return p;
    }

    private static GgufTensorInfo Need(GgufModel gguf, string name) =>
        gguf.FindTensor(name) ?? throw new InvalidDataException($"bitnet: tensor '{name}' is missing.");

    private static Mat LoadMat(GgufModel gguf, string name, int rows, int cols)
    {
        var t = Need(gguf, name);
        if (t.Dimensions.Length < 2 || t.Dimensions[0] != cols || t.Dimensions[1] != rows)
            throw new InvalidDataException($"bitnet: tensor '{name}' has shape [{string.Join(", ", t.Dimensions)}], expected [{cols}, {rows}].");
        return new Mat(gguf.GetTensorDataPtr(t), t.DType, rows, cols);
    }

    /// <summary>A projection: its F16 weights as stored, and a packed F32 copy (exact dequantisation) for the batched path.</summary>
    private static Proj LoadProj(GgufModel gguf, string name, int rows, int cols)
    {
        var m = LoadMat(gguf, name, rows, cols);
        return new Proj(m, new PackedLinearF32(Dequant(m), null, rows, cols));
    }

    private static float[] Dequant(Mat m)
    {
        long count = (long)m.Rows * m.Cols;
        var w = new float[count];
        Dequantize.ToFloat32(new ReadOnlySpan<byte>(m.Data, checked((int)DTypeInfo.ByteSize(count, m.Type))), w, m.Type, count);
        return w;
    }

    private static float* LoadVec(GgufModel gguf, string name, int length)
    {
        var t = Need(gguf, name);
        if (t.DType != DType.Float32 || t.ElementCount != length)
            throw new InvalidDataException($"bitnet: tensor '{name}' must be F32 with {length} elements.");
        return (float*)gguf.GetTensorDataPtr(t);
    }

    private static long Meta(GgufModel gguf, string key) =>
        gguf.Metadata.TryGetValue(key, out var v) ? Convert.ToInt64(v, CultureInfo.InvariantCulture)
            : throw new InvalidDataException($"bitnet: missing metadata '{key}'.");

    private static double MetaDouble(GgufModel gguf, string key) =>
        gguf.Metadata.TryGetValue(key, out var v) ? Convert.ToDouble(v, CultureInfo.InvariantCulture)
            : throw new InvalidDataException($"bitnet: missing metadata '{key}'.");
}
