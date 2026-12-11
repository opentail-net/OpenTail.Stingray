using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// <see cref="GdnKernels.GdnRecurrenceChunk"/> (heads in parallel, tokens in order per head) must give exactly what
/// <see cref="GdnKernels.GdnRecurrenceDecode"/> gives token by token: the outputs and the final state, bit for bit.
/// Qwen4's layer-major prefill relies on it.
/// </summary>
public sealed unsafe class GdnRecurrenceChunkTests
{
    [Theory]
    [InlineData(4, 16, 5, true)]
    [InlineData(32, 128, 7, true)]
    [InlineData(8, 32, 3, false)]
    public void Chunk_MatchesPerTokenDecode_BitForBit(int hv, int d, int tokens, bool sigmoidGate)
    {
        var rng = new Random(hv * 100 + d + tokens);
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }
        int tok = hv * d;
        float[] q = R(tokens * tok, 0.3f), k = R(tokens * tok, 0.3f), v = R(tokens * tok, 1f), z = R(tokens * tok, 1f);
        float[] alpha = R(tokens * hv, 1f), beta = R(tokens * hv, 1f);
        float[] ssmA = R(hv, 1f), dt = R(hv, 0.5f), norm = R(d, 1f);
        float[] state0 = R(hv * d * d, 0.1f);

        var stateRef = (float[])state0.Clone();
        var outRef = new float[tokens * tok];
        for (int t = 0; t < tokens; t++)
            GdnKernels.GdnRecurrenceDecode(q.AsSpan(t * tok, tok), k.AsSpan(t * tok, tok), v.AsSpan(t * tok, tok),
                alpha.AsSpan(t * hv, hv), beta.AsSpan(t * hv, hv), ssmA, dt, norm, z.AsSpan(t * tok, tok),
                stateRef, outRef.AsSpan(t * tok, tok), hv, d, 1e-6f, useSigmoidGate: sigmoidGate);

        var state = (float[])state0.Clone();
        var output = new float[tokens * tok];
        fixed (float* pq = q, pk = k, pv = v, pa = alpha, pb = beta, pz = z, po = output)
            GdnKernels.GdnRecurrenceChunk(tokens, pq, pk, pv, pa, pb, ssmA, dt, norm, pz, state, po, hv, d, 1e-6f, sigmoidGate);

        Assert.True(Array.Exists(outRef, x => x != 0f), "reference output is all zeros");
        for (int i = 0; i < output.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(outRef[i]) == BitConverter.SingleToInt32Bits(output[i]),
                $"output[{i}]: per-token {outRef[i]:R} vs chunk {output[i]:R}");
        for (int i = 0; i < state.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(stateRef[i]) == BitConverter.SingleToInt32Bits(state[i]),
                $"state[{i}]: per-token {stateRef[i]:R} vs chunk {state[i]:R}");
    }

    /// <summary>
    /// The fused, tiled head step (2026-12-11) against the TensorPrimitives step it replaced, kept here as the reference:
    /// outputs and final state bit for bit, including a head size that is not a multiple of 32 (scalar tail).
    /// </summary>
    [Theory]
    [InlineData(32, 128, 6, true)]
    [InlineData(4, 40, 3, false)]
    [InlineData(2, 16, 4, true)]
    public void Chunk_MatchesThePreviousTensorPrimitivesStep_BitForBit(int hv, int d, int tokens, bool sigmoidGate)
    {
        var rng = new Random(7 * hv + d + tokens);
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }
        int tok = hv * d;
        float[] q = R(tokens * tok, 0.3f), k = R(tokens * tok, 0.3f), v = R(tokens * tok, 1f), z = R(tokens * tok, 1f);
        float[] alpha = R(tokens * hv, 1f), beta = R(tokens * hv, 1f);
        float[] ssmA = R(hv, 1f), dt = R(hv, 0.5f), norm = R(d, 1f);
        float[] state0 = R(hv * d * d, 0.1f);

        var stateRef = (float[])state0.Clone();
        var outRef = new float[tokens * tok];
        for (int t = 0; t < tokens; t++)
            for (int h = 0; h < hv; h++)
                PreviousHeadStep(h, d, q.AsSpan(t * tok), k.AsSpan(t * tok), v.AsSpan(t * tok), alpha.AsSpan(t * hv), beta.AsSpan(t * hv),
                    ssmA, dt, norm, z.AsSpan(t * tok), stateRef, outRef.AsSpan(t * tok), 1e-6f, sigmoidGate);

        var state = (float[])state0.Clone();
        var output = new float[tokens * tok];
        fixed (float* pq = q, pk = k, pv = v, pa = alpha, pb = beta, pz = z, po = output)
            GdnKernels.GdnRecurrenceChunk(tokens, pq, pk, pv, pa, pb, ssmA, dt, norm, pz, state, po, hv, d, 1e-6f, sigmoidGate);

        for (int i = 0; i < output.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(outRef[i]) == BitConverter.SingleToInt32Bits(output[i]),
                $"output {i}: previous {outRef[i]} vs fused {output[i]}");
        for (int i = 0; i < state.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(stateRef[i]) == BitConverter.SingleToInt32Bits(state[i]),
                $"state {i}: previous {stateRef[i]} vs fused {state[i]}");
    }

    /// <summary>GdnKernels' head step as it was before 2026-12-11 (per-row TensorPrimitives calls).</summary>
    private static void PreviousHeadStep(int h, int d, ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> sa, ReadOnlySpan<float> dtb, ReadOnlySpan<float> nw,
        ReadOnlySpan<float> z, Span<float> state, Span<float> o, float normEps, bool useSigmoidGate)
    {
        int dd = d * d;
        float alphaX = a[h] + dtb[h];
        float dt = alphaX >= 20.0f ? alphaX : MathF.Log(1.0f + MathF.Exp(alphaX));
        float decay = MathF.Exp(dt * sa[h]);
        float bScalar = 1.0f / (1.0f + MathF.Exp(-b[h]));
        var S = state.Slice(h * dd, dd);
        var kh = k.Slice(h * d, d); var vh = v.Slice(h * d, d); var qh = q.Slice(h * d, d); var oh = o.Slice(h * d, d);
        Span<float> p = stackalloc float[d];
        Span<float> dvec = stackalloc float[d];
        p.Clear();
        for (int i = 0; i < d; i++)
        {
            var row = S.Slice(i * d, d);
            System.Numerics.Tensors.TensorPrimitives.Multiply(row, decay, row);
            System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(row, kh[i], p, p);
        }
        for (int j = 0; j < d; j++) dvec[j] = bScalar * (vh[j] - p[j]);
        oh.Clear();
        for (int i = 0; i < d; i++)
        {
            var row = S.Slice(i * d, d);
            System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(dvec, kh[i], row, row);
            System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(row, qh[i], oh, oh);
        }
        float readoutScale = 1.0f / MathF.Sqrt((float)d);
        double sumSq = 0.0;
        for (int j = 0; j < d; j++) { oh[j] *= readoutScale; sumSq += (double)oh[j] * oh[j]; }
        float scale = 1.0f / MathF.Sqrt((float)(sumSq / d) + normEps);
        var zh = z.Slice(h * d, d);
        for (int j = 0; j < d; j++)
        {
            float zv = zh[j];
            oh[j] = useSigmoidGate
                ? oh[j] * scale * nw[j] * (1.0f / (1.0f + MathF.Exp(-zv)))
                : oh[j] * scale * nw[j] * (zv / (1.0f + MathF.Exp(-zv)));
        }
    }
}
