using System;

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
        var expG = new float[d];
        var delta = new float[d];

        for (int h = 0; h < heads; h++)
        {
            Span<float> m = state.Slice(h * d * d, d * d);
            for (int t = 0; t < tokens; t++)
            {
                int tb = t * heads + h;
                ReadOnlySpan<float> qt = q.Slice(tb * d, d);
                ReadOnlySpan<float> kt = k.Slice(tb * d, d);
                ReadOnlySpan<float> vt = v.Slice(tb * d, d);
                ReadOnlySpan<float> gt = g.Slice(tb * d, d);
                float b = beta[tb];

                // Per-channel decay: S[i][j] *= exp(g[i]) for every j, i.e. M[j][i] *= exp(g[i]).
                for (int i = 0; i < d; i++) expG[i] = MathF.Exp(gt[i]);
                for (int j = 0; j < d; j++)
                {
                    int row = j * d;
                    for (int i = 0; i < d; i++) m[row + i] *= expG[i];
                }

                // delta[j] = (v[j] - sum_i S[i][j] * k[i]) * beta, read from the decayed state.
                for (int j = 0; j < d; j++)
                {
                    int row = j * d;
                    float sum = 0f;
                    for (int i = 0; i < d; i++) sum += m[row + i] * kt[i];
                    delta[j] = (vt[j] - sum) * b;
                }

                // Rank-one update: S[i][j] += k[i] * delta[j].
                for (int j = 0; j < d; j++)
                {
                    int row = j * d;
                    float dj = delta[j];
                    for (int i = 0; i < d; i++) m[row + i] += kt[i] * dj;
                }

                // Output: out[j] = scale * sum_i S[i][j] * q[i].
                for (int j = 0; j < d; j++)
                {
                    int row = j * d;
                    float sum = 0f;
                    for (int i = 0; i < d; i++) sum += m[row + i] * qt[i];
                    output[tb * d + j] = sum * scale;
                }
            }
        }
    }
}
