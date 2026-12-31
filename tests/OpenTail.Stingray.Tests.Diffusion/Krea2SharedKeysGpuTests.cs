using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Krea-2's attention, in which four query heads share a head of keys and values: the same numbers as with every key and value copied four times.</summary>
public sealed class Krea2SharedKeysGpuTests : HeavyTestBase
{
    /// <param name="size">Of the norms' scales. With 1 the half-precision kernel does all tiles; with 9 the scores are too large for it, and the exact kernel takes over.</param>
    [Theory]
    [InlineData(7, 4, 2, 1f)]
    [InlineData(65, 4, 1, 1f)]
    [InlineData(65, 4, 1, 9f)]
    [InlineData(1052, 48, 12, 1f)]
    [InlineData(1052, 48, 12, 9f)]
    public void SharedKeys_GiveTheSameNumbersAsCopies(int rows, int heads, int kvHeads, float size)
    {
        VulkanBackend vk;
        try { vk = new VulkanBackend(); } catch { Assert.Skip("No Vulkan device."); return; }
        using var _ = vk;
        const int dim = 128;
        if (!vk.SupportsJointGqa(heads, kvHeads, dim)) Assert.Skip("Needs subgroups of 16.");
        var rng = new Random(42);
        float[] Values(int count) { var a = new float[count]; for (int i = 0; i < count; i++) a[i] = rng.NextSingle() * 2 - 1; return a; }
        Tensor Up(float[] a) => vk.Upload(a, TensorShape.D1(a.Length), exact: true);
        Tensor Empty(int width) => vk.Allocate(TensorShape.D2(rows, width));
        float[] Down(Tensor x) { var a = new float[x.ElementCount]; vk.Download(x, a); return a; }

        var turns = Array.ConvertAll(Values(rows * dim / 2), v => v * MathF.PI);
        var scale = new float[dim];
        Array.Fill(scale, size);
        using var cos = Up(Array.ConvertAll(turns, MathF.Cos)); using var sin = Up(Array.ConvertAll(turns, MathF.Sin));
        using var qs = Up(scale); using var ks = Up(scale);
        var queries = Values(rows * heads * dim);
        using var q = Up(queries); using var q1 = Up(queries);
        using var k = Up(Values(rows * kvHeads * dim)); using var v = Up(Values(rows * kvHeads * dim));
        using var kAll = Empty(heads * dim); using var vAll = Empty(heads * dim); using var want = Empty(heads * dim); using var got = Empty(heads * dim);

        vk.RepeatInterleaveHeads(kAll, k, rows, kvHeads, heads / kvHeads, dim);
        vk.RepeatInterleaveHeads(vAll, v, rows, kvHeads, heads / kvHeads, dim);
        vk.HeadNormRope(q, qs, cos, sin, rows, heads, dim, 1e-5f);
        vk.HeadNormRope(kAll, ks, cos, sin, rows, heads, dim, 1e-5f);
        vk.MultiHeadAttentionTiled(want, q, kAll, vAll, rows, rows, heads, dim);

        vk.HeadNormRope(q1, qs, cos, sin, rows, heads, dim, 1e-5f);
        vk.HeadNormRope(k, ks, cos, sin, rows, kvHeads, dim, 1e-5f);
        vk.JointGqa(got, q1, k, v, rows, heads, kvHeads, dim);
        Assert.Equal(Down(want), Down(got));
        Assert.Contains(Down(got), x => x != 0f);
    }

    /// <summary>The fused norm and rotation, which goes with shared keys, against the two steps.</summary>
    [Fact]
    public void FusedNormAndRotation_MatchTheTwoSteps()
    {
        VulkanBackend vk;
        try { vk = new VulkanBackend(); } catch { Assert.Skip("No Vulkan device."); return; }
        using var _ = vk;
        const int rows = 65, heads = 4, dim = 128;
        var rng = new Random(42);
        float[] Values(int count) { var a = new float[count]; for (int i = 0; i < count; i++) a[i] = rng.NextSingle() * 2 - 1; return a; }
        Tensor Up(float[] a) => vk.Upload(a, TensorShape.D1(a.Length), exact: true);
        float[] Down(Tensor x) { var a = new float[x.ElementCount]; vk.Download(x, a); return a; }
        var (first, second, turns) = (Values(rows * heads * dim), Values(rows * heads * dim), Array.ConvertAll(Values(rows * dim / 2), v => v * MathF.PI));
        using var cos = Up(Array.ConvertAll(turns, MathF.Cos)); using var sin = Up(Array.ConvertAll(turns, MathF.Sin));
        using var qs = Up(Values(dim)); using var ks = Up(Values(dim));
        using var q = Up(first); using var k = Up(second); using var q1 = Up(first); using var k1 = Up(second);
        vk.QKNorm(q, k, qs, ks, rows, heads, dim);
        vk.Flux2DRoPE(q, k, cos, sin, 0, rows, heads, dim);
        vk.HeadNormRope(q1, qs, cos, sin, rows, heads, dim, 1e-5f);
        vk.HeadNormRope(k1, ks, cos, sin, rows, heads, dim, 1e-5f);
        foreach (var (want, got) in new[] { (Down(q), Down(q1)), (Down(k), Down(k1)) })
            for (int i = 0; i < want.Length; i++) Assert.True(MathF.Abs(want[i] - got[i]) < 2e-6f, $"{i}: {want[i]} in two steps, {got[i]} in one");
    }
}
