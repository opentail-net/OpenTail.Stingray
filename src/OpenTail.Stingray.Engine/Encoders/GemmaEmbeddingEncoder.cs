using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>
/// The <c>gemma-embedding</c> (EmbeddingGemma) GGUF encoder, after llama.cpp 36d818e16 <c>src/models/gemma-embedding.cpp</c> and
/// <c>build_dense_out</c>. Pre-norm blocks with RMS norms, post-attention and post-FFN norms, per-head QK norms, NEOX rotary (base
/// <c>rope.freq_base_swa</c> on sliding layers, <c>rope.freq_base</c> on full layers), 3 query heads over one KV head of width 256, a symmetric
/// sliding window (a key is masked when it is more than <c>sliding_window / 2</c> away) on layers <c>il % 6 &lt; 5</c>, GeGLU with the tanh GELU,
/// the <c>sqrt(d)</c> embedding scale, a final RMS norm, mean pooling, and the dense head (<c>dense_2</c>, <c>dense_3</c>, no bias).
/// The token table is dequantised one row at a time (it is 262144 by 768).
/// </summary>
public sealed unsafe class GemmaEmbeddingEncoder : IDisposable
{
    private readonly byte* _tokBase;
    private readonly DType _tokType;
    private readonly int _tokBytesPerRow;
    private readonly int _vocab, _hidden, _heads, _kvHeads, _headDim, _ffn, _window, _maxPositions;
    private readonly float _eps, _ropeFull, _ropeSwa;
    private readonly Layer[] _layers;
    private readonly float[] _outNorm;
    private readonly PackedLinearF32 _dense2, _dense3;

    /// <summary>Width of the pooled-and-projected embedding (the <c>dense_3</c> output).</summary>
    public int EmbeddingDimensions => _hidden;

    /// <summary>Longest input the position scheme takes (<c>context_length</c>).</summary>
    public int MaxSequenceLength => _maxPositions;

    private sealed class Layer : IDisposable
    {
        public required float[] AttnNorm, QNorm, KNorm, PostAttnNorm, FfnNorm, PostFfwNorm;
        public required PackedLinearF32 Q, K, V, O, Gate, Up, Down;

        public void Dispose()
        {
            Q.Dispose(); K.Dispose(); V.Dispose(); O.Dispose(); Gate.Dispose(); Up.Dispose(); Down.Dispose();
        }
    }

    private GemmaEmbeddingEncoder(byte* tokBase, DType tokType, int tokBytesPerRow, int vocab, int hidden, int heads,
        int kvHeads, int headDim, int ffn, int window, int maxPositions, float eps, float ropeFull, float ropeSwa, Layer[] layers,
        float[] outNorm, PackedLinearF32 dense2, PackedLinearF32 dense3)
    {
        _tokBase = tokBase; _tokType = tokType; _tokBytesPerRow = tokBytesPerRow;
        _vocab = vocab; _hidden = hidden; _heads = heads; _kvHeads = kvHeads; _headDim = headDim; _ffn = ffn;
        _window = window; _maxPositions = maxPositions; _eps = eps; _ropeFull = ropeFull; _ropeSwa = ropeSwa;
        _layers = layers; _outNorm = outNorm; _dense2 = dense2; _dense3 = dense3;
    }

    /// <summary>Loads the encoder from an open <c>gemma-embedding</c> GGUF. The model stays open (the token table is read per row).</summary>
    public static GemmaEmbeddingEncoder Load(GgufModel m)
    {
        string arch = m.Metadata.TryGetValue("general.architecture", out var a) ? Convert.ToString(a) ?? "" : "";
        if (arch != "gemma-embedding")
            throw new NotSupportedException($"GemmaEmbeddingEncoder: architecture '{arch}' is not gemma-embedding.");
        int I(string key) => m.Metadata.TryGetValue($"{arch}.{key}", out var v) ? Convert.ToInt32(v, System.Globalization.CultureInfo.InvariantCulture)
            : throw new InvalidDataException($"GGUF is missing '{arch}.{key}'.");
        float F(string key, float fallback) => m.Metadata.TryGetValue($"{arch}.{key}", out var v)
            ? Convert.ToSingle(v, System.Globalization.CultureInfo.InvariantCulture) : fallback;

        int hidden = I("embedding_length"), heads = I("attention.head_count"), kvHeads = I("attention.head_count_kv");
        int headDim = I("attention.key_length"), nLayers = I("block_count"), ffn = I("feed_forward_length");
        int window = I("attention.sliding_window");
        if (I("attention.value_length") != headDim)
            throw new NotSupportedException("gemma-embedding with value_length different from key_length is not supported.");

        var tok = m.FindTensor("token_embd.weight") ?? throw new InvalidDataException("GGUF is missing token_embd.weight.");
        int vocab = (int)tok.Dimensions[1];
        int tokBytesPerRow = (int)(hidden / DTypeInfo.BlockSize(tok.DType) * DTypeInfo.BytesPerBlock(tok.DType));
        byte* tokBase = m.GetTensorDataPtr(tok);

        float[] R(string name) => TransformerEncoder.ReadGgufF32(m, name);
        PackedLinearF32 Lin(string name)
        {
            var t = m.FindTensor(name) ?? throw new InvalidDataException($"GGUF is missing tensor '{name}'.");
            return new PackedLinearF32(R(name), null, (int)t.Dimensions[1], (int)t.Dimensions[0]);
        }

        var layers = new Layer[nLayers];
        for (int il = 0; il < nLayers; il++)
        {
            string l = $"blk.{il}.";
            layers[il] = new Layer
            {
                AttnNorm = R(l + "attn_norm.weight"),
                QNorm = R(l + "attn_q_norm.weight"),
                KNorm = R(l + "attn_k_norm.weight"),
                PostAttnNorm = R(l + "post_attention_norm.weight"),
                FfnNorm = R(l + "ffn_norm.weight"),
                PostFfwNorm = R(l + "post_ffw_norm.weight"),
                Q = Lin(l + "attn_q.weight"),
                K = Lin(l + "attn_k.weight"),
                V = Lin(l + "attn_v.weight"),
                O = Lin(l + "attn_output.weight"),
                Gate = Lin(l + "ffn_gate.weight"),
                Up = Lin(l + "ffn_up.weight"),
                Down = Lin(l + "ffn_down.weight"),
            };
        }

        return new GemmaEmbeddingEncoder(tokBase, tok.DType, tokBytesPerRow, vocab, hidden, heads, kvHeads, headDim, ffn, window,
            I("context_length"), F("attention.layer_norm_rms_epsilon", 1e-6f), F("rope.freq_base", 1e6f), F("rope.freq_base_swa", 1e4f),
            layers, R("output_norm.weight"), Lin("dense_2.weight"), Lin("dense_3.weight"));
    }

    /// <summary>Whether layer <paramref name="il"/> uses the sliding window (llama.cpp <c>set_swa_pattern</c>, pattern 6, dense last).</summary>
    public static bool IsSlidingLayer(int il) => il % 6 < 5;

    /// <summary>The pooled, dense-projected embedding (unnormalised) of one token-id sequence.</summary>
    public float[] Encode(IReadOnlyList<int> ids)
    {
        int n = ids.Count, h = _hidden;
        if (n == 0) throw new ArgumentException("Empty input.", nameof(ids));
        if (n > _maxPositions) throw new ArgumentException($"Input has {n} tokens; this model takes at most {_maxPositions}.");

        var x = new float[n * h];
        float escale = MathF.Sqrt(h);
        for (int i = 0; i < n; i++)
        {
            if ((uint)ids[i] >= (uint)_vocab) throw new ArgumentException($"Token id {ids[i]} is outside the vocab ({_vocab}).");
            var row = x.AsSpan(i * h, h);
            DequantTokenRow(ids[i], row);
            TensorPrimitives.Multiply(row, escale, row);
        }

        for (int il = 0; il < _layers.Length; il++)
            x = RunLayer(il, x, n);

        var y = RmsRows(x, n, h, _outNorm, _eps);
        var pooled = new float[h];
        for (int i = 0; i < n; i++)
            TensorPrimitives.Add(pooled, y.AsSpan(i * h, h), pooled);
        TensorPrimitives.Divide(pooled, n, pooled);

        var z = new float[_dense2.OutDim];
        _dense2.Forward(pooled, z, 1);
        var w = new float[_dense3.OutDim];
        _dense3.Forward(z, w, 1);
        return w;
    }

    private void DequantTokenRow(int id, Span<float> dst)
    {
        fixed (float* d = dst)
            SimdKernels.DequantRow(_tokBase + (long)id * _tokBytesPerRow, d, _hidden, _tokType);
    }

    private float[] RunLayer(int il, float[] x, int n)
    {
        var L = _layers[il];
        int h = _hidden, hd = _headDim, nh = _heads, kh = _kvHeads, qd = nh * hd, kd = kh * hd;
        bool swa = IsSlidingLayer(il);
        float ropeBase = swa ? _ropeSwa : _ropeFull;

        var hN = RmsRows(x, n, h, L.AttnNorm, _eps);
        var q = new float[n * qd];
        L.Q.Forward(hN, q, n);
        var k = new float[n * kd];
        L.K.Forward(hN, k, n);
        var v = new float[n * kd];
        L.V.Forward(hN, v, n);

        NormHeads(q, n, nh, hd, L.QNorm);
        NormHeads(k, n, kh, hd, L.KNorm);
        Rope(q, n, nh, hd, ropeBase);
        Rope(k, n, kh, hd, ropeBase);

        // llama.cpp scales Q by f_attention_scale = 1/sqrt(head_dim) and uses kq scale 1.0: the same product.
        float scale = 1f / MathF.Sqrt(hd);
        var ctx = new float[n * qd];
        var p = new float[n];
        int half = _window / 2;
        for (int hh = 0; hh < nh; hh++)
        {
            int kvh = hh * kh / nh;   // grouped query: every head maps to its group's KV head (one KV head here)
            for (int i = 0; i < n; i++)
            {
                var qi = q.AsSpan(i * qd + hh * hd, hd);
                float max = float.NegativeInfinity;
                for (int j = 0; j < n; j++)
                {
                    if (swa && Math.Abs(i - j) > half) { p[j] = float.NegativeInfinity; continue; }
                    float s = TensorPrimitives.Dot(qi, k.AsSpan(j * kd + kvh * hd, hd)) * scale;
                    p[j] = s;
                    if (s > max) max = s;
                }
                float sum = 0f;
                for (int j = 0; j < n; j++)
                {
                    float e = float.IsNegativeInfinity(p[j]) ? 0f : MathF.Exp(p[j] - max);
                    p[j] = e;
                    sum += e;
                }
                var outRow = ctx.AsSpan(i * qd + hh * hd, hd);
                outRow.Clear();
                for (int j = 0; j < n; j++)
                {
                    if (p[j] == 0f) continue;
                    TensorPrimitives.MultiplyAdd(v.AsSpan(j * kd + kvh * hd, hd), p[j] / sum, outRow, outRow);
                }
            }
        }

        var attn = new float[n * h];
        L.O.Forward(ctx, attn, n);
        var a = RmsRows(attn, n, h, L.PostAttnNorm, _eps);
        var sa = new float[n * h];
        TensorPrimitives.Add(x, a, sa);

        var h2 = RmsRows(sa, n, h, L.FfnNorm, _eps);
        var g = new float[n * _ffn];
        L.Gate.Forward(h2, g, n);
        var u = new float[n * _ffn];
        L.Up.Forward(h2, u, n);
        TransformerEncoder.GeluTanhInPlace(g);          // gelu_tanh(gate) · up (GeGLU)
        TensorPrimitives.Multiply(g, u, g);
        var f = new float[n * h];
        L.Down.Forward(g, f, n);
        var fo = RmsRows(f, n, h, L.PostFfwNorm, _eps);

        var next = new float[n * h];
        TensorPrimitives.Add(sa, fo, next);
        return next;
    }

    /// <summary>RMS-normalises each of <paramref name="rows"/> rows of width <paramref name="dim"/>, then scales by <paramref name="w"/>.</summary>
    private static float[] RmsRows(float[] src, int rows, int dim, float[] w, float eps)
    {
        var dst = new float[rows * dim];
        for (int r = 0; r < rows; r++)
        {
            var s = src.AsSpan(r * dim, dim);
            float ms = TensorPrimitives.SumOfSquares(s) / dim;
            float inv = 1f / MathF.Sqrt(ms + eps);
            var d = dst.AsSpan(r * dim, dim);
            TensorPrimitives.Multiply(s, inv, d);
            TensorPrimitives.Multiply(d, w, d);
        }
        return dst;
    }

    /// <summary>Per-head RMS norm (the QK norms): each head of width <paramref name="hd"/> is normalised, then scaled by <paramref name="w"/>.</summary>
    private void NormHeads(float[] buf, int n, int heads, int hd, float[] w)
    {
        for (int i = 0; i < n; i++)
            for (int hh = 0; hh < heads; hh++)
            {
                var s = buf.AsSpan(i * heads * hd + hh * hd, hd);
                float ms = TensorPrimitives.SumOfSquares(s) / hd;
                float inv = 1f / MathF.Sqrt(ms + _eps);
                TensorPrimitives.Multiply(s, inv, s);
                TensorPrimitives.Multiply(s, w, s);
            }
    }

    /// <summary>NEOX rotary on each head of width <paramref name="hd"/>: pairs (k, k + hd/2), angle = pos · base^(-2k/hd).</summary>
    private static void Rope(float[] buf, int n, int heads, int hd, float ropeBase)
    {
        int half = hd / 2, stride = heads * hd;
        var invFreq = new float[half];
        for (int k = 0; k < half; k++) invFreq[k] = 1f / MathF.Pow(ropeBase, 2f * k / hd);
        for (int i = 0; i < n; i++)
            for (int hh = 0; hh < heads; hh++)
            {
                var v = buf.AsSpan(i * stride + hh * hd, hd);
                for (int k = 0; k < half; k++)
                {
                    float angle = i * invFreq[k];
                    float c = MathF.Cos(angle), s = MathF.Sin(angle);
                    float a = v[k], b = v[k + half];
                    v[k] = a * c - b * s;
                    v[k + half] = b * c + a * s;
                }
            }
    }

    public void Dispose()
    {
        foreach (var l in _layers) l.Dispose();
        _dense2.Dispose();
        _dense3.Dispose();
    }
}
