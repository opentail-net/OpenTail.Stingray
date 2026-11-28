using System;

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// Mamba-1 selective scan with a per-(channel, state) decay: the element-wise branch of llama.cpp's <c>ggml_ssm_scan</c> (CPU,
/// <c>ggml/src/ggml-cpu/ops.cpp</c>, revision 36d818e16). Mamba-2 uses a scalar decay per head instead (see the Mamba-2 path).
/// <para>
/// Per token <c>t</c>, channel <c>i</c>, state element <c>k</c>: <c>dtp = softplus(dt[t,i])</c>;
/// <c>dA = exp(dtp * A[i,k])</c>; <c>s[i,k] = dA * s[i,k] + (x[t,i] * dtp) * B[t,k]</c>; <c>y[t,i] = sum_k s[i,k] * C[t,k]</c>.
/// The D skip and the gate are applied by the caller (<c>y + x * D</c>, then <c>silu(z) * y</c>).
/// </para>
/// <para>
/// Layouts: x, dt and y are token-major <c>[T, D]</c>; B and C are <c>[T, N]</c>; A is <c>[D, N]</c> (row i = channel);
/// the state is <c>[D, N]</c>, updated in place.
/// </para>
/// </summary>
public static class Mamba1Kernels
{
    /// <summary>softplus with the same threshold as ggml (<c>x &gt; 20</c> passes through).</summary>
    public static float Softplus(float x) => x > 20f ? x : MathF.Log(1f + MathF.Exp(x));

    /// <summary>Runs the scan over <paramref name="tokens"/> tokens, updating <paramref name="state"/> and writing <paramref name="y"/>.</summary>
    public static void SelectiveScan(
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> dt,
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        ReadOnlySpan<float> c,
        Span<float> state,
        Span<float> y,
        int tokens,
        int dInner,
        int dState)
    {
        if (tokens < 0 || dInner <= 0 || dState <= 0) throw new ArgumentOutOfRangeException(nameof(tokens));
        long td = (long)tokens * dInner;
        long tn = (long)tokens * dState;
        if (x.Length < td || dt.Length < td || y.Length < td) throw new ArgumentException("x, dt and y must hold tokens * dInner values.");
        if (b.Length < tn || c.Length < tn) throw new ArgumentException("B and C must hold tokens * dState values.");
        if (a.Length < (long)dInner * dState || state.Length < (long)dInner * dState)
            throw new ArgumentException("A and the state must hold dInner * dState values.");

        for (int t = 0; t < tokens; t++)
        {
            for (int i = 0; i < dInner; i++)
            {
                float dtp = Softplus(dt[t * dInner + i]);
                float xdt = x[t * dInner + i] * dtp;
                float acc = 0f;
                int row = i * dState;
                for (int k = 0; k < dState; k++)
                {
                    float dA = MathF.Exp(dtp * a[row + k]);
                    float s = dA * state[row + k] + xdt * b[t * dState + k];
                    state[row + k] = s;
                    acc += s * c[t * dState + k];
                }
                y[t * dInner + i] = acc;
            }
        }
    }
}
