using System.Globalization;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Standalone CPU forward pass for the llama.cpp <c>bitnet</c> graph (36d818e16 <c>src/models/bitnet.cpp</c>), contracts 1 to 13 of
/// docs/2-coverage/2026-11-29-bitnet-port-plan.md. Per layer: RMS norm, separate Q/K/V (no bias), NEOX RoPE on Q and K, causal
/// attention scaled by 1/sqrt(head_dim), an RMS norm of the attention context (<c>attn_sub_norm</c>) before the output projection,
/// a residual, RMS norm, a SiLU-gated FFN, an RMS norm of the gated product (<c>ffn_sub_norm</c>) before <c>ffn_down</c>, a residual.
/// The output head is the token embedding matrix (tied). Token at a time; <see cref="Prefill"/> loops <see cref="Forward"/>.
/// Weights are read through the existing CPU kernels as they are stored (F16 here); no quantisation is added.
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

    private readonly struct Layer
    {
        public readonly float* AttnNorm, AttnSubNorm, FfnNorm, FfnSubNorm;
        public readonly Mat Q, K, V, O, Gate, Up, Down;

        public Layer(float* AttnNorm, Mat Q, Mat K, Mat V, Mat O, float* AttnSubNorm,
            float* FfnNorm, Mat Gate, Mat Up, Mat Down, float* FfnSubNorm)
        {
            this.AttnNorm = AttnNorm; this.AttnSubNorm = AttnSubNorm; this.FfnNorm = FfnNorm; this.FfnSubNorm = FfnSubNorm;
            this.Q = Q; this.K = K; this.V = V; this.O = O;
            this.Gate = Gate; this.Up = Up; this.Down = Down;
        }
    }

    private readonly int _nLayer, _nEmbd, _nFf, _nHead, _nHeadKv, _headDim, _kvDim, _vocab, _maxSeq;
    private readonly float _eps, _attnScale;
    private readonly float[] _invFreq;
    private readonly Layer[] _layers;
    private readonly Mat _tokEmbd;
    private readonly float* _outputNorm;
    private readonly float* _kCache, _vCache;   // [layer][position][kvDim]
    private readonly float* _x, _h, _q, _k, _v, _ctx, _ctxN, _attn, _h2, _gate, _up, _act, _actN, _down, _y, _scores, _logits;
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

        var tokEmbd = Need(gguf, "token_embd.weight");
        _vocab = (int)tokEmbd.Dimensions[1];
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
                AttnNorm: LoadVec(gguf, p + "attn_norm.weight", _nEmbd),
                Q: LoadMat(gguf, p + "attn_q.weight", _nEmbd, _nEmbd),
                K: LoadMat(gguf, p + "attn_k.weight", _kvDim, _nEmbd),
                V: LoadMat(gguf, p + "attn_v.weight", _kvDim, _nEmbd),
                O: LoadMat(gguf, p + "attn_output.weight", _nEmbd, _nEmbd),
                AttnSubNorm: LoadVec(gguf, p + "attn_sub_norm.weight", _nEmbd),
                FfnNorm: LoadVec(gguf, p + "ffn_norm.weight", _nEmbd),
                Gate: LoadMat(gguf, p + "ffn_gate.weight", _nFf, _nEmbd),
                Up: LoadMat(gguf, p + "ffn_up.weight", _nFf, _nEmbd),
                Down: LoadMat(gguf, p + "ffn_down.weight", _nEmbd, _nFf),
                FfnSubNorm: LoadVec(gguf, p + "ffn_sub_norm.weight", _nFf));
        }

        _kCache = Alloc((long)_nLayer * _maxSeq * _kvDim);
        _vCache = Alloc((long)_nLayer * _maxSeq * _kvDim);
        _x = Alloc(_nEmbd); _h = Alloc(_nEmbd); _q = Alloc(_nEmbd); _k = Alloc(_kvDim); _v = Alloc(_kvDim);
        _ctx = Alloc(_nEmbd); _ctxN = Alloc(_nEmbd); _attn = Alloc(_nEmbd); _h2 = Alloc(_nEmbd);
        _gate = Alloc(_nFf); _up = Alloc(_nFf); _act = Alloc(_nFf); _actN = Alloc(_nFf);
        _down = Alloc(_nEmbd); _y = Alloc(_nEmbd); _scores = Alloc(_maxSeq); _logits = Alloc(_vocab);
    }

    public int VocabSize => _vocab;
    public int MaxSeqLen => _maxSeq;

    public void ResetCache() => _len = 0;

    public void TruncateTo(int length) => _len = Math.Clamp(length, 0, _len);

    public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        if (tokens.Count == 0) throw new ArgumentException("Prefill needs at least one token.", nameof(tokens));
        ReadOnlySpan<float> last = default;
        for (int i = 0; i < tokens.Count; i++)
            last = Forward(tokens[i], startPos + i);
        return last;
    }

    public ReadOnlySpan<float> Forward(int token, int position)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)token >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(token), $"Token {token} is outside the vocabulary ({_vocab}).");
        if ((uint)position >= (uint)_maxSeq) throw new ArgumentOutOfRangeException(nameof(position), $"Position {position} is outside the context ({_maxSeq}).");
        if (position > _len) throw new InvalidOperationException($"Position {position} skips ahead of the cache length {_len}.");

        long rowBytes = DTypeInfo.ByteSize(_nEmbd, _tokEmbd.Type);
        Dequantize.ToFloat32(new ReadOnlySpan<byte>(_tokEmbd.Data + token * rowBytes, checked((int)rowBytes)),
            new Span<float>(_x, _nEmbd), _tokEmbd.Type, _nEmbd);

        for (int il = 0; il < _nLayer; il++)
            LayerForward(il, position);

        SimdKernels.RmsNorm(_y, _x, _outputNorm, _nEmbd, _eps);
        SimdKernels.MatVec(_logits, _tokEmbd.Data, _y, _vocab, _nEmbd, _tokEmbd.Type);
        _len = Math.Max(_len, position + 1);
        return new ReadOnlySpan<float>(_logits, _vocab);
    }

    private void LayerForward(int il, int pos)
    {
        var L = _layers[il];
        int e = _nEmbd;

        // Attention.
        SimdKernels.RmsNorm(_h, _x, L.AttnNorm, e, _eps);
        SimdKernels.MatVec(_q, L.Q.Data, _h, e, e, L.Q.Type);
        SimdKernels.MatVec(_k, L.K.Data, _h, _kvDim, e, L.K.Type);
        SimdKernels.MatVec(_v, L.V.Data, _h, _kvDim, e, L.V.Type);
        ApplyRopeNeox(_q, _nHead, pos);
        ApplyRopeNeox(_k, _nHeadKv, pos);

        long rowOffset = ((long)il * _maxSeq + pos) * _kvDim;
        new ReadOnlySpan<float>(_k, _kvDim).CopyTo(new Span<float>(_kCache + rowOffset, _kvDim));
        new ReadOnlySpan<float>(_v, _kvDim).CopyTo(new Span<float>(_vCache + rowOffset, _kvDim));

        Attention(il, pos);

        // attn_sub_norm sits between the attention context and the output projection (bitnet.cpp, attention block).
        SimdKernels.RmsNorm(_ctxN, _ctx, L.AttnSubNorm, e, _eps);
        SimdKernels.MatVec(_attn, L.O.Data, _ctxN, e, e, L.O.Type);
        for (int i = 0; i < e; i++) _x[i] += _attn[i];   // ffn_inp = attention output + residual

        // Gated FFN.
        SimdKernels.RmsNorm(_h2, _x, L.FfnNorm, e, _eps);
        SimdKernels.MatVec(_gate, L.Gate.Data, _h2, _nFf, e, L.Gate.Type);
        SimdKernels.MatVec(_up, L.Up.Data, _h2, _nFf, e, L.Up.Type);
        for (int i = 0; i < _nFf; i++)
            _act[i] = Silu(_gate[i]) * _up[i];

        // ffn_sub_norm sits between the gated product and ffn_down (bitnet.cpp, FFN block).
        SimdKernels.RmsNorm(_actN, _act, L.FfnSubNorm, _nFf, _eps);
        SimdKernels.MatVec(_down, L.Down.Data, _actN, e, _nFf, L.Down.Type);
        for (int i = 0; i < e; i++) _x[i] += _down[i];
    }

    private void Attention(int il, int pos)
    {
        int hd = _headDim, group = _nHead / _nHeadKv;
        float* kLayer = _kCache + (long)il * _maxSeq * _kvDim;
        float* vLayer = _vCache + (long)il * _maxSeq * _kvDim;
        for (int hh = 0; hh < _nHead; hh++)
        {
            int kvh = hh / group;
            float* qh = _q + hh * hd;
            float* outh = _ctx + hh * hd;

            float maxScore = float.NegativeInfinity;
            for (int j = 0; j <= pos; j++)
            {
                float* kj = kLayer + (long)j * _kvDim + kvh * hd;
                float dot = 0f;
                for (int d = 0; d < hd; d++) dot += qh[d] * kj[d];
                dot *= _attnScale;
                _scores[j] = dot;
                if (dot > maxScore) maxScore = dot;
            }

            float sum = 0f;
            for (int j = 0; j <= pos; j++)
            {
                float w = MathF.Exp(_scores[j] - maxScore);
                _scores[j] = w;
                sum += w;
            }
            float inv = 1f / sum;

            new Span<float>(outh, hd).Clear();
            for (int j = 0; j <= pos; j++)
            {
                float w = _scores[j] * inv;
                float* vj = vLayer + (long)j * _kvDim + kvh * hd;
                for (int d = 0; d < hd; d++) outh[d] += w * vj[d];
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
                float theta = pos * _invFreq[i];
                float c = MathF.Cos(theta), s = MathF.Sin(theta);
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
        foreach (nint p in _allocations)
            NativeMemory.AlignedFree((void*)p);
        _allocations.Clear();
        GC.SuppressFinalize(this);
    }

    private float* Alloc(long count)
    {
        var p = (float*)NativeMemory.AlignedAlloc((nuint)(count * sizeof(float)), 64);
        new Span<float>(p, checked((int)count)).Clear();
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
