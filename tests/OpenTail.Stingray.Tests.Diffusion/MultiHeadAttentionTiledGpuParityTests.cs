using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// Correctness check for the new tiled ("flash-attention"-style) GPU MultiHeadAttentionTiled
/// shader against the existing, already-trusted CPU reference (DiffusionOps.MultiHeadAttention)
/// -- added 2026-09-11, before wiring into SpatialTransformer, following the same discipline as
/// MultiHeadAttentionGpuParityTests (the naive shader's sibling test). The tiled kernel reorders
/// floating-point accumulation (16-lane shuffle reduction for QK dot products, tile-wise online
/// softmax) versus the CPU's strictly sequential sum, so a looser tolerance than the naive
/// shader's 1e-3f is used here deliberately -- this was called out explicitly by the external
/// design review this kernel is based on. Shapes match this codebase's actual usage (self-
/// attention: qSeq==kvSeq; cross-attention: kvSeq=77, the fixed CLIP context length), plus a
/// qSeq=4096 case exercising multiple 32-row K/V tiles (SDXL's largest self-attention hw).
/// </summary>
public sealed class MultiHeadAttentionTiledGpuParityTests : HeavyTestBase
{
    private static float[] RandomTensor(int n, int seed)
    {
        var rng = new Random(seed);
        var arr = new float[n];
        for (int i = 0; i < n; i++) arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return arr;
    }

    [Theory]
    [InlineData(16, 16, 4, 64)]     // small self-attention, single tile
    [InlineData(64, 64, 5, 64)]     // SDXL c=320 self-attention shape (nHeads=320/64=5)
    [InlineData(64, 77, 5, 64)]     // SDXL cross-attention shape (kvSeq=77 fixed context length)
    [InlineData(1, 77, 10, 64)]     // single query token, larger nHeads
    [InlineData(4096, 77, 5, 64)]   // SDXL's largest cross-attention query count (64x64 latent)
    [InlineData(1024, 1024, 10, 64)] // large self-attention: multiple Br AND Bc tiles
    [InlineData(1280, 1280, 3, 128)] // FLUX.1 512x512 shape (fewer heads): FlashAttention128, whole 64-row/64-key tiles
    [InlineData(100, 77, 2, 128)]    // headDim=128 partial query AND key tiles
    [InlineData(1, 300, 2, 128)]     // headDim=128 single query, 5 key tiles with a partial last one
    public void GpuAttentionTiled_MatchesCpuReference(int qSeq, int kvSeq, int numHeads, int headDim)
    {
        int dim = numHeads * headDim;
        var q = RandomTensor(qSeq * dim, seed: 1);
        var k = RandomTensor(kvSeq * dim, seed: 2);
        var v = RandomTensor(kvSeq * dim, seed: 3);

        var cpuOut = new float[qSeq * dim];
        DiffusionOps.MultiHeadAttention(q, k, v, cpuOut.AsSpan(), qSeq, kvSeq, numHeads, headDim);

        using var backend = new VulkanBackend();
        var qGpu = backend.Upload(q, TensorShape.D1(q.Length));
        var kGpu = backend.Upload(k, TensorShape.D1(k.Length));
        var vGpu = backend.Upload(v, TensorShape.D1(v.Length));
        Tensor? outGpu = null;
        var gpuOut = new float[qSeq * dim];
        try
        {
            outGpu = backend.MultiHeadAttentionTiled(qGpu, kGpu, vGpu, qSeq, kvSeq, numHeads, headDim);
            backend.Download(outGpu, gpuOut);
        }
        finally
        {
            backend.Free(qGpu);
            backend.Free(kGpu);
            backend.Free(vGpu);
            if (outGpu is not null) backend.Free(outGpu);
        }

        float maxAbsDiff = 0f;
        int worstIdx = -1;
        for (int i = 0; i < cpuOut.Length; i++)
        {
            float diff = Math.Abs(cpuOut[i] - gpuOut[i]);
            if (diff > maxAbsDiff) { maxAbsDiff = diff; worstIdx = i; }
        }

        // Tiled reduction reorders float accumulation vs. the CPU's sequential sum -- looser than
        // the naive shader's 1e-3f, but still tight enough to catch a structurally wrong kernel
        // (a real algorithm bug shows up as O(1) error, not O(1e-4)).
        Assert.True(maxAbsDiff < 5e-3f,
            $"Max abs diff {maxAbsDiff} at index {worstIdx} exceeds tolerance (qSeq={qSeq}, kvSeq={kvSeq}, numHeads={numHeads}, headDim={headDim}); cpu={cpuOut[Math.Max(worstIdx,0)]}, gpu={gpuOut[Math.Max(worstIdx,0)]}");
    }

    /// <summary>
    /// The values may be of any size: Mage-Flow's reach 1e5, past the largest half-precision number (65,504), and two of them were added in half precision,
    /// so from 32,752 on the result could be infinite (2026-12-24).
    /// </summary>
    [Theory]
    [InlineData(64, 1e-2f)]
    [InlineData(64, 1e5f)]
    [InlineData(128, 1e-2f)]
    [InlineData(128, 1f)]
    [InlineData(128, 4e4f)]
    [InlineData(128, 1e5f)]
    [InlineData(128, 1e7f)]
    public void ValuesOfAnySize_MatchCpuReference(int headDim, float size)
    {
        const int rows = 200, heads = 2;
        int dim = heads * headDim;
        float[] q = RandomTensor(rows * dim, 1), k = RandomTensor(rows * dim, 2), v = [.. RandomTensor(rows * dim, 3).Select(x => MathF.CopySign(MathF.Sqrt(MathF.Abs(x)), x) * size)];
        // Every second query is close to one key, so that single values come through, not only means.
        for (int row = 0; row < rows; row += 2) for (int d = 0; d < dim; d++) q[row * dim + d] = 4f * k[(row + 7) % rows * dim + d];
        var expected = DiffusionOps.MultiHeadAttention(q, k, v, rows, rows, heads, headDim);

        using var backend = new VulkanBackend();
        Tensor Up(float[] x) => backend.Upload(x, TensorShape.D1(x.Length), exact: true);
        var actual = new float[expected.Length];
        backend.Download(backend.MultiHeadAttentionTiled(Up(q), Up(k), Up(v), rows, rows, heads, headDim), actual);
        double error = Math.Sqrt(expected.Zip(actual, (a, b) => (double)(a - b) * (a - b)).Sum() / expected.Sum(a => (double)a * a));
        TestContext.Current.TestOutputHelper?.WriteLine($"head {headDim}, values to {size}: relative error {error:E2}");
        Assert.True(error < 1e-3, $"relative error {error:E2}");
    }
}
