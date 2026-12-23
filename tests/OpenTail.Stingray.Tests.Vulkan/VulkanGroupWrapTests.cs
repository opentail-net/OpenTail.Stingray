using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

/// <summary>
/// Steps with a group per 256 numbers or per attention head need more groups for a large picture than Vulkan guarantees on one axis
/// (65,535), so they continue on the y axis. AMD allows four billion on x and never gets there, hence the forced limit: the results must not change by a bit.
/// </summary>
public sealed class VulkanGroupWrapTests : HeavyTestBase
{
    private const int Rows = 67, Dim = 384, Heads = 6, HeadDim = 64;

    [Fact]
    public void ADispatchThatWraps_GivesTheSameBits()
    {
        VulkanBackend vk;
        try { vk = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
        using var _ = vk;

        uint limit = vk.MaxComputeGroupsX;
        var expected = Run(vk);
        foreach (uint forced in new uint[] { 1, 7, 64 })
        {
            vk.MaxComputeGroupsX = forced;
            var got = Run(vk);
            vk.MaxComputeGroupsX = limit;
            foreach (var (name, values) in expected)
                Assert.True(values.AsSpan().SequenceEqual(got[name]), $"{name} differs with at most {forced} groups on x");
        }
    }

    private static Dictionary<string, float[]> Run(VulkanBackend vk)
    {
        var results = new Dictionary<string, float[]>();
        Tensor Up(int seed, int rows, int cols)
        {
            var rng = new Random(seed);
            var v = new float[rows * cols];
            for (int i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);
            return vk.Upload(v, TensorShape.D2(rows, cols), exact: true);
        }
        void Keep(string name, Tensor t)
        {
            var v = new float[t.ElementCount];
            vk.Download(t, v);
            results.Add(name, v);
        }

        using var a = Up(1, Rows, Dim);
        using var b = Up(2, Rows, Dim);
        using var row = Up(3, 1, Dim);
        using var headRow = Up(4, 1, HeadDim);
        using var qkv = Up(5, Rows, 3 * Dim);
        using var q = Up(6, Rows, Dim);
        using var k = Up(7, Rows, Dim);
        using var v3 = Up(8, Rows, Dim);
        using var angle = Up(9, Rows, HeadDim / 2);

        vk.AddInPlace(a, b); Keep("AddInPlace", a);
        vk.ScaleInPlace(a, 0.7f); Keep("ScaleInPlace", a);
        vk.SiLuMul(a, b); Keep("SiLuMul", a);
        vk.VisionGeluInPlace(a); Keep("VisionGelu", a);
        vk.AddRowBroadcastInPlace(a, row, Rows, Dim); Keep("AddRowBroadcast", a);
        vk.FluxUnpackQkv(qkv, q, k, v3, Rows, Dim, dstTokenOffset: 0); Keep("FluxUnpackQkv q", q); Keep("FluxUnpackQkv v", v3);
        vk.RmsNormBatched(q, q, headRow, HeadDim, Rows * Heads); Keep("RmsNormBatched", q);
        vk.QKNorm(q, k, headRow, headRow, Rows, Heads, HeadDim); Keep("QKNorm", k);
        vk.Flux2DRoPE(q, k, angle, angle, startToken: 0, tokenCount: Rows, numHeads: Heads, headDim: HeadDim); Keep("Flux2DRoPE", q);
        vk.SigmoidMulInPlace(k, v3); Keep("SigmoidMul", k);
        using var repeated = vk.Allocate(TensorShape.D2(Rows, 2 * Dim));
        vk.RepeatInterleaveHeads(repeated, k, Rows, Heads, groups: 2, HeadDim); Keep("RepeatInterleaveHeads", repeated);

        // One group for each token and head, heads of 128.
        using var wideAngle = Up(10, Rows, 64);
        using var wideRow = Up(11, 1, 128);
        vk.Flux2QkvNormRope(qkv, q, k, v3, wideAngle, wideAngle, wideRow, wideRow, Rows, numHeads: 3, headDim: 128, dstTokenOffset: 0);
        Keep("Flux2QkvNormRope q", q); Keep("Flux2QkvNormRope k", k);
        vk.Flux2SingleUnpackNormRope(qkv, q, k, v3, wideAngle, wideAngle, wideRow, wideRow, Rows, numHeads: 3, headDim: 128, rowStride: 3 * Dim);
        Keep("Flux2SingleUnpackNormRope q", q); Keep("Flux2SingleUnpackNormRope k", k);
        using var hwc = vk.PermuteChwToHwc(a, Rows, Dim); Keep("PermuteChwToHwc", hwc);
        using var glu = vk.GeGlu(a, Rows, Dim / 2); Keep("GeGlu", glu);
        return results;
    }
}
