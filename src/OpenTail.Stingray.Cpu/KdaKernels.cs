using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// Kimi Delta Attention (KDA) recurrence: the <c>kda</c> branch of llama.cpp's gated-delta-net op
/// (<c>ggml/src/ggml-cpu/ops.cpp</c>, revision 36d818e16). Unlike the scalar-gate delta rule in <see cref="GdnKernels"/>,
/// the decay is per key channel: row i of the state is scaled by <c>exp(g[i])</c> before the delta-rule update.
/// <para>
/// Per token and head, with S the D x D state (S[i][j] = key channel i, value channel j), D the head dim:
/// <c>S[i][:] *= exp(g[i])</c>; <c>delta[j] = (v[j] - sum_i S[i][j] * k[i]) * beta</c>; <c>S[i][j] += k[i] * delta[j]</c>;
/// <c>out[j] = (1/sqrt(D)) * sum_i S[i][j] * q[i]</c>. q and k are expected L2-normalised by the caller.
/// </para>
/// <para>
/// Layouts: q, k, v, g and out are token-major <c>[T, H, D]</c>; beta is <c>[T, H]</c>; the state is <c>[H, D, D]</c>
/// stored transposed, <c>M[j * D + i] = S[i][j]</c> (row j of M is column j of S, so the dot products are contiguous).
/// </para>
/// </summary>
public static class KdaKernels
{
    /// <summary>
    /// The q and k normalisation of the KDA path (llama.cpp <c>build_gdn_l2_norm</c>): per head of <paramref name="headDim"/> values,
    /// <c>x / sqrt(sum(x^2) + eps)</c>. <see cref="GdnKernels.L2NormPerHead"/> divides by <c>max(sqrt(sum), eps)</c> instead, which
    /// differs from this form when the sum is near zero, so the KDA path uses this one.
    /// </summary>
    public static void L2NormPerHead(Span<float> x, int heads, int headDim, float eps)
    {
        if (x.Length < heads * headDim) throw new ArgumentException("x must hold heads * headDim values.", nameof(x));
        for (int h = 0; h < heads; h++)
        {
            int b = h * headDim;
            double ss = 0;
            for (int i = 0; i < headDim; i++) ss += (double)x[b + i] * x[b + i];
            float inv = (float)(1.0 / Math.Sqrt(ss + eps));
            for (int i = 0; i < headDim; i++) x[b + i] *= inv;
        }
    }

    /// <summary>
    /// The per-channel KDA decay gate (bailingmoe3.cpp): <c>g = lowerBound * sigmoid(a[h] * (pre + dtBias))</c>, where
    /// <paramref name="pre"/> is <c>ssm_f_a · x</c> and <c>[tokens, heads * headDim]</c> token-major, <paramref name="dtBias"/> is
    /// <c>ssm_dt_b</c> (<c>heads * headDim</c>), and <paramref name="a"/> is <c>ssm_a</c> (one value per head). With
    /// <c>lowerBound &lt; 0</c> every <c>g</c> is <c>&lt;= 0</c>, so <c>exp(g)</c> is a decay in (0, 1].
    /// </summary>
    public static void ComputeGate(
        ReadOnlySpan<float> pre,
        ReadOnlySpan<float> dtBias,
        ReadOnlySpan<float> a,
        float lowerBound,
        Span<float> g,
        int tokens,
        int heads,
        int headDim)
    {
        int width = heads * headDim;
        if (pre.Length < (long)tokens * width || g.Length < (long)tokens * width)
            throw new ArgumentException("pre and g must hold tokens * heads * headDim values.");
        if (dtBias.Length < width || a.Length < heads)
            throw new ArgumentException("dtBias must hold heads * headDim values and a must hold heads values.");
        for (int t = 0; t < tokens; t++)
            for (int h = 0; h < heads; h++)
            {
                int at = t * width + h * headDim;
                Span<float> gate = g.Slice(at, headDim);
                TensorPrimitives.Add(pre.Slice(at, headDim), dtBias.Slice(h * headDim, headDim), gate);
                TensorPrimitives.Multiply(gate, a[h], gate);
                TensorPrimitives.Sigmoid(gate, gate);
                TensorPrimitives.Multiply(gate, lowerBound, gate);
            }
    }

    /// <summary>
    /// The KDA output path after the recurrence (bailingmoe3.cpp): per head, RMS-normalise the output with
    /// <paramref name="normWeight"/> (<c>ssm_o_norm</c>, one value per channel), then multiply by <c>sigmoid(gatePre)</c>, where
    /// <paramref name="gatePre"/> is <c>ssm_g_a · x</c>. Updates <paramref name="output"/> in place (token-major <c>[T, H, D]</c>).
    /// </summary>
    public static void OutputGate(
        Span<float> output,
        ReadOnlySpan<float> gatePre,
        ReadOnlySpan<float> normWeight,
        float eps,
        int tokens,
        int heads,
        int headDim)
    {
        int width = heads * headDim;
        if (output.Length < (long)tokens * width || gatePre.Length < (long)tokens * width)
            throw new ArgumentException("output and gatePre must hold tokens * heads * headDim values.");
        if (normWeight.Length < headDim) throw new ArgumentException("normWeight must hold headDim values.", nameof(normWeight));
        Span<float> gate = stackalloc float[headDim];
        for (int at = 0; at < tokens * width; at += headDim)
        {
            Span<float> row = output.Slice(at, headDim);
            TensorPrimitives.Multiply(row, 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(row) / headDim + eps), row);
            TensorPrimitives.Multiply(row, normWeight[..headDim], row);
            TensorPrimitives.Sigmoid(gatePre.Slice(at, headDim), gate);
            TensorPrimitives.Multiply(row, gate, row);
        }
    }

    /// <summary>
    /// Runs the recurrence over <paramref name="tokens"/> tokens for every head, updating <paramref name="state"/> in place.
    /// </summary>
    public static void Recurrence(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        ReadOnlySpan<float> g,
        ReadOnlySpan<float> beta,
        Span<float> state,
        Span<float> output,
        int tokens,
        int heads,
        int headDim)
    {
        if (tokens < 0 || heads <= 0 || headDim <= 0) throw new ArgumentOutOfRangeException(nameof(tokens));
        long vecLen = (long)tokens * heads * headDim;
        if (q.Length < vecLen || k.Length < vecLen || v.Length < vecLen || g.Length < vecLen || output.Length < vecLen)
            throw new ArgumentException("q, k, v, g and output must hold tokens * heads * headDim values.");
        if (beta.Length < (long)tokens * heads) throw new ArgumentException("beta must hold tokens * heads values.", nameof(beta));
        if (state.Length < (long)heads * headDim * headDim) throw new ArgumentException("state must hold heads * headDim^2 values.", nameof(state));

        int d = headDim;
        float scale = 1f / MathF.Sqrt(d);
        Span<float> decay = stackalloc float[d];

        for (int h = 0; h < heads; h++)
        {
            Span<float> m = state.Slice(h * d * d, d * d);
            for (int t = 0; t < tokens; t++)
            {
                int tb = t * heads + h;
                ReadOnlySpan<float> qt = q.Slice(tb * d, d), kt = k.Slice(tb * d, d), vt = v.Slice(tb * d, d);
                Span<float> ot = output.Slice(tb * d, d);
                TensorPrimitives.Exp(g.Slice(tb * d, d), decay);
                // Row j of M holds S[i][j] for every i, and delta[j] needs that row alone, so one visit to the row does all four steps:
                //   S[i][j] *= exp(g[i]);  delta[j] = (v[j] - sum_i S[i][j] * k[i]) * beta;  S[i][j] += k[i] * delta[j];  out[j] = scale * sum_i S[i][j] * q[i]
                for (int j = 0; j < d; j++)
                {
                    Span<float> row = m.Slice(j * d, d);
                    float delta = (vt[j] - ScaleAndDot(row, decay, kt)) * beta[tb];
                    ot[j] = scale * AddAndDot(row, kt, delta, qt);
                }
            }
        }
    }

    /// <summary><c>row *= by</c>, and the sum of the new row times <paramref name="with"/>.</summary>
    private static float ScaleAndDot(Span<float> row, ReadOnlySpan<float> by, ReadOnlySpan<float> with)
    {
        ref float r = ref MemoryMarshal.GetReference(row), b = ref MemoryMarshal.GetReference(by), w = ref MemoryMarshal.GetReference(with);
        Vector256<float> s0 = default, s1 = default, s2 = default, s3 = default;
        int i = 0;
        for (; i <= row.Length - 32; i += 32)
        {
            var r0 = Vector256.LoadUnsafe(ref r, (nuint)i) * Vector256.LoadUnsafe(ref b, (nuint)i);
            var r1 = Vector256.LoadUnsafe(ref r, (nuint)i + 8) * Vector256.LoadUnsafe(ref b, (nuint)i + 8);
            var r2 = Vector256.LoadUnsafe(ref r, (nuint)i + 16) * Vector256.LoadUnsafe(ref b, (nuint)i + 16);
            var r3 = Vector256.LoadUnsafe(ref r, (nuint)i + 24) * Vector256.LoadUnsafe(ref b, (nuint)i + 24);
            r0.StoreUnsafe(ref r, (nuint)i); r1.StoreUnsafe(ref r, (nuint)i + 8); r2.StoreUnsafe(ref r, (nuint)i + 16); r3.StoreUnsafe(ref r, (nuint)i + 24);
            s0 = Vector256.FusedMultiplyAdd(r0, Vector256.LoadUnsafe(ref w, (nuint)i), s0);
            s1 = Vector256.FusedMultiplyAdd(r1, Vector256.LoadUnsafe(ref w, (nuint)i + 8), s1);
            s2 = Vector256.FusedMultiplyAdd(r2, Vector256.LoadUnsafe(ref w, (nuint)i + 16), s2);
            s3 = Vector256.FusedMultiplyAdd(r3, Vector256.LoadUnsafe(ref w, (nuint)i + 24), s3);
        }
        float sum = Vector256.Sum(s0 + s1 + (s2 + s3));
        for (; i < row.Length; i++) { row[i] *= by[i]; sum += row[i] * with[i]; }
        return sum;
    }

    /// <summary><c>row += add * times</c>, and the sum of the new row times <paramref name="with"/>.</summary>
    private static float AddAndDot(Span<float> row, ReadOnlySpan<float> add, float times, ReadOnlySpan<float> with)
    {
        ref float r = ref MemoryMarshal.GetReference(row), a = ref MemoryMarshal.GetReference(add), w = ref MemoryMarshal.GetReference(with);
        var by = Vector256.Create(times);
        Vector256<float> s0 = default, s1 = default, s2 = default, s3 = default;
        int i = 0;
        for (; i <= row.Length - 32; i += 32)
        {
            var r0 = Vector256.FusedMultiplyAdd(Vector256.LoadUnsafe(ref a, (nuint)i), by, Vector256.LoadUnsafe(ref r, (nuint)i));
            var r1 = Vector256.FusedMultiplyAdd(Vector256.LoadUnsafe(ref a, (nuint)i + 8), by, Vector256.LoadUnsafe(ref r, (nuint)i + 8));
            var r2 = Vector256.FusedMultiplyAdd(Vector256.LoadUnsafe(ref a, (nuint)i + 16), by, Vector256.LoadUnsafe(ref r, (nuint)i + 16));
            var r3 = Vector256.FusedMultiplyAdd(Vector256.LoadUnsafe(ref a, (nuint)i + 24), by, Vector256.LoadUnsafe(ref r, (nuint)i + 24));
            r0.StoreUnsafe(ref r, (nuint)i); r1.StoreUnsafe(ref r, (nuint)i + 8); r2.StoreUnsafe(ref r, (nuint)i + 16); r3.StoreUnsafe(ref r, (nuint)i + 24);
            s0 = Vector256.FusedMultiplyAdd(r0, Vector256.LoadUnsafe(ref w, (nuint)i), s0);
            s1 = Vector256.FusedMultiplyAdd(r1, Vector256.LoadUnsafe(ref w, (nuint)i + 8), s1);
            s2 = Vector256.FusedMultiplyAdd(r2, Vector256.LoadUnsafe(ref w, (nuint)i + 16), s2);
            s3 = Vector256.FusedMultiplyAdd(r3, Vector256.LoadUnsafe(ref w, (nuint)i + 24), s3);
        }
        float sum = Vector256.Sum(s0 + s1 + (s2 + s3));
        for (; i < row.Length; i++) { row[i] += add[i] * times; sum += row[i] * with[i]; }
        return sum;
    }
}
