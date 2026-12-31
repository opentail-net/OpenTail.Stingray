using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// Attention for heads of 40, 80, 160 (SD 1.5), 64 (SDXL, SD 3.5 Medium), 128 and 256 values on the graphics device, as the picture models use it, against the same formula on the processor.
/// Tiles are 64 queries by 64 keys, or 32 by 64 for the wide heads: whole ones, partial ones, one row, and more keys than queries. "Peak" is roughly the largest score: with 60 nearly all
/// the weight goes to a few keys, which is where half precision would show first. "Huge": the first head's scores are about 3,400 and only a little apart for the
/// first 64 queries, as in Krea-2's first layer; half precision cannot tell those apart, so such tiles must take the fp32 kernel and the others must not suffer.
/// </summary>
public sealed class VulkanAttention128Tests
{
    [Theory]
    [InlineData(128, 128, 3, 2f)]
    [InlineData(130, 67, 2, 2f)]
    [InlineData(1, 300, 2, 2f)]
    [InlineData(65, 1, 2, 2f)]
    [InlineData(200, 449, 5, 60f)]
    [InlineData(200, 449, 5, 2f, true)]
    [InlineData(64, 70, 1, 2f, true)]
    [InlineData(128, 128, 3, 2f, false, 256)]
    [InlineData(130, 67, 2, 2f, false, 256)]
    [InlineData(1, 300, 2, 2f, false, 256)]
    [InlineData(33, 1, 2, 2f, false, 256)]
    [InlineData(200, 449, 5, 60f, false, 256)]
    [InlineData(200, 449, 5, 2f, true, 256)]
    [InlineData(271, 271, 18, 2f, true, 256)]
    [InlineData(128, 128, 3, 2f, false, 64)]
    [InlineData(130, 67, 2, 2f, false, 64)]
    [InlineData(1, 300, 2, 2f, false, 64)]
    [InlineData(65, 1, 2, 2f, false, 64)]
    [InlineData(1024, 77, 20, 2f, false, 64)]
    [InlineData(200, 449, 5, 60f, false, 64)]
    [InlineData(200, 449, 5, 2f, true, 64)]
    [InlineData(64, 70, 1, 2f, true, 64)]
    [InlineData(1024, 77, 8, 2f, false, 40)]
    [InlineData(130, 67, 2, 2f, false, 40)]
    [InlineData(200, 449, 8, 60f, false, 40)]
    [InlineData(200, 449, 8, 2f, true, 40)]
    [InlineData(130, 67, 8, 2f, false, 80)]
    [InlineData(200, 449, 8, 60f, false, 80)]
    [InlineData(64, 64, 8, 2f, false, 160)]
    [InlineData(200, 449, 8, 60f, false, 160)]
    [InlineData(1, 1, 8, 2f, false, 160)]
    public void Attention_MatchesTheProcessor(int queries, int keys, int heads, float peak, bool huge = false, int headDim = 128)
    {
        VulkanBackend vk;
        try { vk = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
        using var _ = vk;

        int dim = heads * headDim;
        var random = new Random(queries + keys);
        float[] Values(int rows, float size) => [.. Enumerable.Range(0, rows * dim).Select(_ => (random.NextSingle() * 2 - 1) * size)];
        float[] q = Values(queries, 1f), k = Values(keys, 1f), v = Values(keys, 3f);
        // Every query looks like one of the keys: that key's score is about "peak".
        float like = peak * MathF.Sqrt(headDim) / (headDim / 3f);
        for (int row = 0; row < queries; row++)
            for (int i = 0; i < dim; i++) q[row * dim + i] = q[row * dim + i] * 0.2f + k[row * 7 % keys * dim + i] * like;
        if (huge)
        {
            float[] shared = [.. Enumerable.Range(0, headDim).Select(_ => random.NextSingle() * 2 - 1)];
            void Set(float[] x, int row, float size) { for (int i = 0; i < headDim; i++) x[row * dim + i] = shared[i] * size + (random.NextSingle() * 2 - 1) * 0.2f; }
            for (int row = 0; row < keys; row++) Set(k, row, 30f);
            for (int row = 0; row < queries; row++) Set(q, row, row < 64 ? 30f : 0.01f);
        }

        var want = new float[queries * dim];
        DiffusionOps.MultiHeadAttention(q, k, v, want.AsSpan(), queries, keys, heads, headDim);

        using Tensor gq = vk.Upload(q, TensorShape.D2(queries, dim), exact: true), gk = vk.Upload(k, TensorShape.D2(keys, dim), exact: true),
            gv = vk.Upload(v, TensorShape.D2(keys, dim), exact: true), output = vk.Allocate(TensorShape.D2(queries, dim));
        var got = new float[want.Length];
        foreach (bool batched in new[] { false, true })
        {
            if (batched) vk.BeginBatch();
            vk.MultiHeadAttentionTiled(output, gq, gk, gv, queries, keys, heads, headDim);
            if (batched) vk.EndBatch();
            vk.Download(output, got);
            double squares = 0, errors = 0;
            float largest = 0;
            for (int i = 0; i < want.Length; i++)
            {
                float error = MathF.Abs(got[i] - want[i]);
                largest = MathF.Max(largest, error);
                errors += (double)error * error;
                squares += (double)want[i] * want[i];
            }
            double relative = Math.Sqrt(errors / squares);
            // Heads of 40, 80 and 160 (SD 1.5) are fp32 all the way.
            bool exact = headDim is 40 or 80 or 160;
            Assert.True(relative < (exact ? huge ? 1e-3 : 2e-5 : 2e-3) && largest < 0.02f, $"batched {batched}: relative error {relative:E2}, largest {largest}");
        }
    }
}
