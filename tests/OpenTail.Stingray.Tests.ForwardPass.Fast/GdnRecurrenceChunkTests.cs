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
}
