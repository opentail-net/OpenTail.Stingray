using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>
/// The <c>modern-bert</c> backbone and its classifier head, after llama.cpp 36d818e16 <c>src/models/modern-bert.cpp</c>. Pre-norm
/// LayerNorm blocks without biases (block 0 has no attention norm), a fused QKV, NEOX rotary with a base per layer type, a symmetric
/// sliding window on the layers that are not multiples of 3 (masked beyond <c>window / 2</c>), a fused GeGLU with the erf GELU, a final
/// LayerNorm, mean pooling, and the classifier head (dense, erf GELU, LayerNorm, output with bias).
/// </summary>
public sealed unsafe class ModernBertEncoder : IDisposable
{
    private const float LayerNormEps = 1e-5f;

    private readonly byte* _tokBase;
    private readonly DType _tokType;
    private readonly int _tokBytesPerRow;
    private readonly int _vocab, _hidden, _heads, _headDim, _ffn, _window, _maxPositions;
    private readonly float _ropeFull, _ropeSwa;
    private readonly float[] _tokNorm, _outNorm;
    private readonly Layer[] _layers;
    private readonly float[] _clsNorm;
    private readonly PackedLinearF32 _cls, _clsOut;
    private readonly float[] _clsOutBias;

    /// <summary>Longest input the position scheme takes (<c>context_length</c>).</summary>
    public int MaxSequenceLength => _maxPositions;

    /// <summary>Width of the final states and of the pooled embedding (<c>embedding_length</c>).</summary>
    public int HiddenSize => _hidden;

    private sealed class Layer : IDisposable
    {
        public required float[]? AttnNorm;   // null on block 0 (identity)
        public required PackedLinearF32 Qkv, Wo, Up, Down;
        public required float[] FfnNorm;
        public required bool Swa;

        public void Dispose()
        {
            Qkv.Dispose(); Wo.Dispose(); Up.Dispose(); Down.Dispose();
        }
    }

    private ModernBertEncoder(byte* tokBase, DType tokType, int tokBytesPerRow, int vocab, int hidden, int heads, int headDim, int ffn,
        int window, int maxPositions, float ropeFull, float ropeSwa, float[] tokNorm, float[] outNorm, Layer[] layers,
        float[] clsNorm, PackedLinearF32 cls, PackedLinearF32 clsOut, float[] clsOutBias)
    {
        _tokBase = tokBase; _tokType = tokType; _tokBytesPerRow = tokBytesPerRow;
        _vocab = vocab; _hidden = hidden; _heads = heads; _headDim = headDim; _ffn = ffn; _window = window; _maxPositions = maxPositions;
        _ropeFull = ropeFull; _ropeSwa = ropeSwa; _tokNorm = tokNorm; _outNorm = outNorm; _layers = layers;
        _clsNorm = clsNorm; _cls = cls; _clsOut = clsOut; _clsOutBias = clsOutBias;
    }

    /// <summary>Loads the backbone and head from an open <c>modern-bert</c> GGUF. The model stays open (the token table is read per row).</summary>
    public static ModernBertEncoder Load(GgufModel m)
    {
        string arch = m.Metadata.TryGetValue("general.architecture", out var a) ? Convert.ToString(a) ?? "" : "";
        if (arch != "modern-bert")
            throw new NotSupportedException($"ModernBertEncoder: architecture '{arch}' is not modern-bert.");
        int I(string key) => m.Metadata.TryGetValue($"{arch}.{key}", out var v) ? Convert.ToInt32(v, System.Globalization.CultureInfo.InvariantCulture)
            : throw new InvalidDataException($"GGUF is missing '{arch}.{key}'.");
        float F(string key, float fallback) => m.Metadata.TryGetValue($"{arch}.{key}", out var v)
            ? Convert.ToSingle(v, System.Globalization.CultureInfo.InvariantCulture) : fallback;

        int hidden = I("embedding_length"), heads = I("attention.head_count"), nLayers = I("block_count"), ffn = I("feed_forward_length");
        int window = m.Metadata.ContainsKey($"{arch}.attention.sliding_window") ? I("attention.sliding_window") : 0;
        // llama.cpp load_swa_pattern(ml, 3, dense_first = true): the GGUF scalar when present, else 3.
        int pattern = m.Metadata.ContainsKey($"{arch}.attention.sliding_window_pattern") ? I("attention.sliding_window_pattern") : 3;
        if (pattern <= 0) throw new InvalidDataException($"'{arch}.attention.sliding_window_pattern' must be positive, got {pattern}.");
        int headDim = hidden / heads;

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
            bool swa = window > 0 && IsSlidingLayer(il, pattern);
            layers[il] = new Layer
            {
                AttnNorm = il == 0 ? null : R(l + "attn_norm.weight"),
                Qkv = Lin(l + "attn_qkv.weight"),
                Wo = Lin(l + "attn_output.weight"),
                FfnNorm = R(l + "ffn_norm.weight"),
                Up = Lin(l + "ffn_up.weight"),
                Down = Lin(l + "ffn_down.weight"),
                Swa = swa,
            };
        }

        return new ModernBertEncoder(tokBase, tok.DType, tokBytesPerRow, vocab, hidden, heads, headDim, ffn, window, I("context_length"),
            F("rope.freq_base", 160000f), F("rope.freq_base_swa", 10000f), R("token_embd_norm.weight"), R("output_norm.weight"), layers,
            R("cls.norm.weight"), Lin("cls.weight"), Lin("cls.output.weight"), R("cls.output.bias"));
    }

    /// <summary>llama.cpp <c>set_swa_pattern(pattern, dense_first = true)</c>: layer <paramref name="il"/> is full attention when it is a multiple of
    /// <paramref name="pattern"/> (layers 0, 3, 6, ... for 3) and sliding otherwise.</summary>
    public static bool IsSlidingLayer(int il, int pattern) => il % pattern != 0;

    /// <summary>Whether layer <paramref name="il"/> of this model uses the sliding window.</summary>
    public bool UsesSlidingWindow(int il) => _layers[il].Swa;

    /// <summary>Mean over the tokens of <see cref="FinalStates"/> (llama's MEAN pooling, the GGUF default for this model), before the head.</summary>
    public float[] Pool(IReadOnlyList<int> ids)
    {
        var y = FinalStates(ids, out int n);
        int h = _hidden;
        var pooled = new float[h];
        for (int i = 0; i < n; i++) TensorPrimitives.Add(pooled, y.AsSpan(i * h, h), pooled);
        TensorPrimitives.Divide(pooled, (float)n, pooled);
        return pooled;
    }

    /// <summary>Per-token output after the final norm (llama's <c>result_norm</c>), flattened [tokens][hidden], for <paramref name="ids"/>.</summary>
    public float[] FinalStates(IReadOnlyList<int> ids, out int n)
    {
        n = ids.Count;
        int h = _hidden;
        if (n == 0) throw new ArgumentException("Empty input.", nameof(ids));
        if (n > _maxPositions) throw new ArgumentException($"Input has {n} tokens; this model takes at most {_maxPositions}.");

        var x = new float[n * h];
        for (int i = 0; i < n; i++)
        {
            if ((uint)ids[i] >= (uint)_vocab) throw new ArgumentException($"Token id {ids[i]} is outside the vocab ({_vocab}).");
            var row = x.AsSpan(i * h, h);
            DequantTokenRow(ids[i], row);
            LayerNorm(row, _tokNorm, row);
        }

        for (int il = 0; il < _layers.Length; il++)
            x = RunLayer(il, x, n);

        var y = new float[n * h];
        for (int i = 0; i < n; i++) LayerNorm(x.AsSpan(i * h, h), _outNorm, y.AsSpan(i * h, h));
        return y;
    }

    /// <summary>The classifier score (one value) for <paramref name="ids"/>, which the caller frames with BOS and EOS.</summary>
    public float Score(IReadOnlyList<int> ids)
    {
        var p = Pool(ids);
        var z = new float[_hidden];
        _cls.Forward(p, z, 1);
        for (int i = 0; i < z.Length; i++) z[i] = ErfGelu.Apply(z[i]);
        var zn = new float[_hidden];
        LayerNorm(z, _clsNorm, zn);
        var s = new float[1];
        _clsOut.Forward(zn, s, 1);
        return s[0] + _clsOutBias[0];
    }

    private void DequantTokenRow(int id, Span<float> dst)
    {
        fixed (float* d = dst)
            SimdKernels.DequantRow(_tokBase + (long)id * _tokBytesPerRow, d, _hidden, _tokType);
    }

    private static void LayerNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> w, Span<float> y)
    {
        int n = x.Length;
        double mean = 0;
        for (int i = 0; i < n; i++) mean += x[i];
        mean /= n;
        double var = 0;
        for (int i = 0; i < n; i++) { double d = x[i] - mean; var += d * d; }
        var /= n;
        float inv = (float)(1.0 / Math.Sqrt(var + LayerNormEps));
        for (int i = 0; i < n; i++) y[i] = (float)(x[i] - mean) * inv * w[i];
    }

    private float[] RunLayer(int il, float[] x, int n)
    {
        var L = _layers[il];
        int h = _hidden, hd = _headDim, nh = _heads;
        int qkvDim = 3 * h;

        var hn = new float[n * h];
        for (int t = 0; t < n; t++)
        {
            if (L.AttnNorm is null) x.AsSpan(t * h, h).CopyTo(hn.AsSpan(t * h, h));
            else LayerNorm(x.AsSpan(t * h, h), L.AttnNorm, hn.AsSpan(t * h, h));
        }

        var qkv = new float[n * qkvDim];
        L.Qkv.Forward(hn, qkv, n);

        var q = new float[n * h];
        var k = new float[n * h];
        var v = new float[n * h];
        for (int t = 0; t < n; t++)
        {
            qkv.AsSpan(t * qkvDim, h).CopyTo(q.AsSpan(t * h, h));
            qkv.AsSpan(t * qkvDim + h, h).CopyTo(k.AsSpan(t * h, h));
            qkv.AsSpan(t * qkvDim + 2 * h, h).CopyTo(v.AsSpan(t * h, h));
        }

        Rope(q, n, nh, hd, L.Swa ? _ropeSwa : _ropeFull);
        Rope(k, n, nh, hd, L.Swa ? _ropeSwa : _ropeFull);

        float scale = 1f / MathF.Sqrt(hd);
        int half = _window / 2;
        var ctx = new float[n * h];
        var p = new float[n];
        for (int hh = 0; hh < nh; hh++)
        {
            for (int i = 0; i < n; i++)
            {
                var qi = q.AsSpan(i * h + hh * hd, hd);
                float max = float.NegativeInfinity;
                for (int j = 0; j < n; j++)
                {
                    if (L.Swa && Math.Abs(i - j) > half) { p[j] = float.NegativeInfinity; continue; }
                    float s = TensorPrimitives.Dot(qi, k.AsSpan(j * h + hh * hd, hd)) * scale;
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
                var outRow = ctx.AsSpan(i * h + hh * hd, hd);
                outRow.Clear();
                for (int j = 0; j < n; j++)
                {
                    if (p[j] == 0f) continue;
                    TensorPrimitives.MultiplyAdd(v.AsSpan(j * h + hh * hd, hd), p[j] / sum, outRow, outRow);
                }
            }
        }

        var attn = new float[n * h];
        L.Wo.Forward(ctx, attn, n);
        for (int i = 0; i < x.Length; i++) x[i] += attn[i];

        var h2 = new float[n * h];
        for (int t = 0; t < n; t++) LayerNorm(x.AsSpan(t * h, h), L.FfnNorm, h2.AsSpan(t * h, h));

        var up = new float[n * 2 * _ffn];
        L.Up.Forward(h2, up, n);
        var act = new float[n * _ffn];
        for (int t = 0; t < n; t++)
            for (int i = 0; i < _ffn; i++)
                act[t * _ffn + i] = ErfGelu.Apply(up[t * 2 * _ffn + i]) * up[t * 2 * _ffn + _ffn + i];

        var f = new float[n * h];
        L.Down.Forward(act, f, n);
        for (int i = 0; i < x.Length; i++) x[i] += f[i];
        return x;
    }

    /// <summary>NEOX rotary on each head of width <paramref name="hd"/>: pairs (k, k + hd/2), angle = pos * base^(-2k/hd).</summary>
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
        _cls.Dispose();
        _clsOut.Dispose();
    }
}
