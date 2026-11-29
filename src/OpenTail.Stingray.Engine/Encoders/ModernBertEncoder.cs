using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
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

        var scratch = new LayerScratch(n, h, _ffn, _headDim);
        for (int il = 0; il < _layers.Length; il++)
            x = RunLayer(il, x, n, scratch);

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
        double mean = SumAsDouble(x) / n;
        double var = SumSquaredDeviationsAsDouble(x, mean) / n;
        float inv = (float)(1.0 / Math.Sqrt(var + LayerNormEps));
        for (int i = 0; i < n; i++) y[i] = (float)(x[i] - mean) * inv * w[i];
    }

    /// <summary>Σ x in double; four lanes at a time when AVX is present. The lane order differs from a scalar loop, below double rounding.</summary>
    private static double SumAsDouble(ReadOnlySpan<float> x)
    {
        int i = 0;
        double s = 0;
        if (Avx.IsSupported && x.Length >= 4)
        {
            var acc = Vector256<double>.Zero;
            ref float start = ref MemoryMarshal.GetReference(x);
            for (; i + 4 <= x.Length; i += 4)
                acc = Avx.Add(acc, Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref start, (nuint)i)));
            s = (acc.GetElement(0) + acc.GetElement(1)) + (acc.GetElement(2) + acc.GetElement(3));
        }
        for (; i < x.Length; i++) s += x[i];
        return s;
    }

    /// <summary>Σ (x − mean)² in double, with the same lane layout as <see cref="SumAsDouble"/>.</summary>
    private static double SumSquaredDeviationsAsDouble(ReadOnlySpan<float> x, double mean)
    {
        int i = 0;
        double s = 0;
        if (Avx.IsSupported && x.Length >= 4)
        {
            var acc = Vector256<double>.Zero;
            var m = Vector256.Create(mean);
            ref float start = ref MemoryMarshal.GetReference(x);
            for (; i + 4 <= x.Length; i += 4)
            {
                var d = Avx.Subtract(Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref start, (nuint)i)), m);
                acc = Avx.Add(acc, Avx.Multiply(d, d));
            }
            s = (acc.GetElement(0) + acc.GetElement(1)) + (acc.GetElement(2) + acc.GetElement(3));
        }
        for (; i < x.Length; i++) { double d = x[i] - mean; s += d * d; }
        return s;
    }

    /// <summary>
    /// Buffers for one forward pass, shared by every layer. A fresh set per layer and per attention call was a large-object
    /// allocation and zeroing on every layer. Each buffer is fully written before it is read (each layer and each head
    /// overwrites its whole output), so reusing them does not change any value.
    /// </summary>
    private sealed class LayerScratch
    {
        public readonly float[] Hn, Qkv, Q, K, V, Ctx, Attn, H2, Up, Act, F;
        public readonly float[] Qh, Kh, Vt, S, Oh;

        public LayerScratch(int n, int h, int ffn, int hd)
        {
            Hn = new float[n * h];
            Qkv = new float[n * 3 * h];
            Q = new float[n * h];
            K = new float[n * h];
            V = new float[n * h];
            Ctx = new float[n * h];
            Attn = new float[n * h];
            H2 = new float[n * h];
            Up = new float[n * 2 * ffn];
            Act = new float[n * ffn];
            F = new float[n * h];
            Qh = new float[n * hd];
            Kh = new float[n * hd];
            Vt = new float[hd * n];
            S = new float[n * n];
            Oh = new float[n * hd];
        }
    }

    private float[] RunLayer(int il, float[] x, int n, LayerScratch ws)
    {
        var L = _layers[il];
        int h = _hidden, hd = _headDim, nh = _heads;
        int qkvDim = 3 * h;

        var hn = ws.Hn;
        for (int t = 0; t < n; t++)
        {
            if (L.AttnNorm is null) x.AsSpan(t * h, h).CopyTo(hn.AsSpan(t * h, h));
            else LayerNorm(x.AsSpan(t * h, h), L.AttnNorm, hn.AsSpan(t * h, h));
        }

        var qkv = ws.Qkv;
        L.Qkv.Forward(hn, qkv, n);

        var q = ws.Q;
        var k = ws.K;
        var v = ws.V;
        for (int t = 0; t < n; t++)
        {
            qkv.AsSpan(t * qkvDim, h).CopyTo(q.AsSpan(t * h, h));
            qkv.AsSpan(t * qkvDim + h, h).CopyTo(k.AsSpan(t * h, h));
            qkv.AsSpan(t * qkvDim + 2 * h, h).CopyTo(v.AsSpan(t * h, h));
        }

        var (cos, sin) = RopeTables(n, hd, L.Swa ? _ropeSwa : _ropeFull);
        Rope(q, n, nh, hd, cos, sin);
        Rope(k, n, nh, hd, cos, sin);

        var ctx = ws.Ctx;
        Attention(q, k, v, ctx, n, L.Swa, ws);

        var attn = ws.Attn;
        L.Wo.Forward(ctx, attn, n);
        for (int i = 0; i < x.Length; i++) x[i] += attn[i];

        var h2 = ws.H2;
        for (int t = 0; t < n; t++) LayerNorm(x.AsSpan(t * h, h), L.FfnNorm, h2.AsSpan(t * h, h));

        var up = ws.Up;
        L.Up.Forward(h2, up, n);
        // GeGLU: act = erf-GELU(first half) * second half, row by row through the vector GELU.
        var act = ws.Act;
        for (int t = 0; t < n; t++)
        {
            var gate = act.AsSpan(t * _ffn, _ffn);
            up.AsSpan(t * 2 * _ffn, _ffn).CopyTo(gate);
            ErfGelu.InPlace(gate);
            TensorPrimitives.Multiply(gate, up.AsSpan(t * 2 * _ffn + _ffn, _ffn), gate);
        }

        var f = ws.F;
        L.Down.Forward(act, f, n);
        for (int i = 0; i < x.Length; i++) x[i] += f[i];
        return x;
    }

    /// <summary>
    /// Scaled dot-product attention over all heads. Per head, S = Q·Kᵀ and ctx = softmax(S · scale)·V run through
    /// <see cref="PackedLinearF32"/> (the packed GEMM). The softmax works on the window only: on a sliding layer a key
    /// outside <c>window / 2</c> of the query is masked (its probability is zero), as before the GEMM rewrite.
    /// </summary>
    private void Attention(float[] q, float[] k, float[] v, float[] ctx, int n, bool swa, LayerScratch ws)
    {
        int h = _hidden, hd = _headDim, nh = _heads, half = _window / 2;
        float scale = 1f / MathF.Sqrt(hd);
        var qh = ws.Qh;
        var kh = ws.Kh;
        var vt = ws.Vt;
        var s = ws.S;
        var oh = ws.Oh;
        // With the packed GEMM, K and V are packed straight out of the QKV-layout buffers (PackWeightsStrided): no per-head
        // copy and no transpose. Machines without AVX2+FMA keep the copy path (PackedLinearF32's plain fallback).
        bool strided = PackedSgemmF32.IsSupported;
        fixed (float* kp = k, vp = v, qhp = qh, sp = s, ohp = oh)
        for (int hh = 0; hh < nh; hh++)
        {
            for (int j = 0; j < n; j++)
                q.AsSpan(j * h + hh * hd, hd).CopyTo(qh.AsSpan(j * hd, hd));
            if (!strided)
            {
                for (int j = 0; j < n; j++)
                {
                    k.AsSpan(j * h + hh * hd, hd).CopyTo(kh.AsSpan(j * hd, hd));
                    for (int d = 0; d < hd; d++) vt[d * n + j] = v[j * h + hh * hd + d];
                }
            }

            // S[i, j] = q_i · k_j: the weight is K for this head, [n keys, hd], so the output is [n queries, n keys].
            if (strided)
            {
                float* pk = PackedSgemmF32.PackWeightsStrided(kp + hh * hd, n, hd, h, 1);
                try { PackedSgemmF32.Gemm(sp, qhp, pk, null, n, n, hd); }
                finally { NativeMemory.AlignedFree(pk); }
            }
            else
            {
                using (var keys = new PackedLinearF32(kh, null, n, hd))
                    keys.Forward(qh, s, n);
            }

            for (int i = 0; i < n; i++)
            {
                int lo = swa ? Math.Max(0, i - half) : 0, hi = swa ? Math.Min(n, i + half + 1) : n;
                var row = s.AsSpan(i * n, n);
                var w = row.Slice(lo, hi - lo);
                // Scaling by a positive constant is monotone under rounding, so max(x * scale) == max(x) * scale exactly:
                // the max is taken on the raw scores and one pass does x * scale - max (the same two roundings as a
                // Multiply pass then a Subtract pass).
                ScaleShiftInPlace(w, scale, TensorPrimitives.Max(w) * scale);
                ExpKernels.ExpInPlace(w);
                TensorPrimitives.Divide(w, TensorPrimitives.Sum(w), w);
                row.Slice(0, lo).Clear();
                row.Slice(hi).Clear();
            }

            // ctx[i, d] = Σ_j p[i, j] · v[j, d]: the weight is Vᵀ, [hd, n keys], element (d, j) = v[j * h + hh * hd + d].
            if (strided)
            {
                float* pv = PackedSgemmF32.PackWeightsStrided(vp + hh * hd, hd, n, 1, h);
                try { PackedSgemmF32.Gemm(ohp, sp, pv, null, n, hd, n); }
                finally { NativeMemory.AlignedFree(pv); }
            }
            else
            {
                using (var values = new PackedLinearF32(vt, null, hd, n))
                    values.Forward(s, oh, n);
            }

            for (int j = 0; j < n; j++)
                oh.AsSpan(j * hd, hd).CopyTo(ctx.AsSpan(j * h + hh * hd, hd));
        }
    }
    /// <summary><c>x[i] = x[i] * scale - shift</c> in place: two roundings per element, as a Multiply pass then a Subtract pass.</summary>
    private static void ScaleShiftInPlace(Span<float> x, float scale, float shift)
    {
        int i = 0;
        if (Avx.IsSupported)
        {
            ref float r = ref MemoryMarshal.GetReference(x);
            var sv = Vector256.Create(scale);
            var hv = Vector256.Create(shift);
            for (; i + 8 <= x.Length; i += 8)
                Avx.Subtract(Avx.Multiply(sv, Vector256.LoadUnsafe(ref r, (nuint)i)), hv).StoreUnsafe(ref r, (nuint)i);
        }
        for (; i < x.Length; i++) x[i] = x[i] * scale - shift;
    }

    /// <summary>cos and sin of the NEOX angles, per (position, pair): angle = pos * base^(-2k/hd). Computed once per layer and shared by Q and K.</summary>
    private static (float[] Cos, float[] Sin) RopeTables(int n, int hd, float ropeBase)
    {
        int half = hd / 2;
        var invFreq = new float[half];
        for (int k = 0; k < half; k++) invFreq[k] = 1f / MathF.Pow(ropeBase, 2f * k / hd);
        var cos = new float[n * half];
        var sin = new float[n * half];
        for (int i = 0; i < n; i++)
            for (int k = 0; k < half; k++)
            {
                float angle = i * invFreq[k];
                cos[i * half + k] = MathF.Cos(angle);
                sin[i * half + k] = MathF.Sin(angle);
            }
        return (cos, sin);
    }

    /// <summary>NEOX rotary on each head of width <paramref name="hd"/>, pairs (k, k + hd/2), with the tables from <see cref="RopeTables"/>.</summary>
    private static void Rope(float[] buf, int n, int heads, int hd, float[] cos, float[] sin)
    {
        int half = hd / 2, stride = heads * hd;
        for (int i = 0; i < n; i++)
            for (int hh = 0; hh < heads; hh++)
            {
                var v = buf.AsSpan(i * stride + hh * hd, hd);
                for (int k = 0; k < half; k++)
                {
                    float c = cos[i * half + k], s = sin[i * half + k];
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
