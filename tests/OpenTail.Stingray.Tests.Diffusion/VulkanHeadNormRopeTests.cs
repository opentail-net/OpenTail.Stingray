using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// The per-head norm and the position rotation of queries and keys on the graphics device, against the same steps in plain C#. Head sizes above, at and
/// below the 64 threads of a group and not a multiple of it, and a run of tokens in the middle: the tokens around it must stay as they are.
/// </summary>
public sealed class VulkanHeadNormRopeTests
{
    [Theory]
    [InlineData(3, 128)]
    [InlineData(5, 64)]
    [InlineData(4, 40)]
    [InlineData(2, 80)]
    [InlineData(1, 2048)]
    public void NormAndRotation_MatchTheProcessor(int heads, int headDim)
    {
        VulkanBackend vk;
        try { vk = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
        using var _ = vk;

        const int before = 3, tokens = 67, after = 2;
        const float eps = 1e-5f;
        int all = before + tokens + after, dim = heads * headDim, pairs = headDim / 2;
        var random = new Random(headDim);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 4 - 2)];
        float[] q = Values(all * dim), k = Values(all * dim), qScale = Values(headDim), kScale = Values(headDim), angle = Values(tokens * pairs);
        float[] cos = Array.ConvertAll(angle, MathF.Cos), sin = Array.ConvertAll(angle, MathF.Sin);

        float[] wantQ = [.. q], wantK = [.. k];
        DiffusionOps.QKNorm(wantQ.AsSpan(before * dim, tokens * dim), wantK.AsSpan(before * dim, tokens * dim), qScale, kScale, tokens, heads, headDim, eps);
        float[] normQ = [.. wantQ], normK = [.. wantK];
        foreach (var x in new[] { wantQ, wantK })
            for (int t = 0; t < tokens; t++)
                for (int h = 0; h < heads; h++)
                    for (int i = 0; i < pairs; i++)
                    {
                        int at = ((before + t) * heads + h) * headDim + 2 * i;
                        float a = x[at], b = x[at + 1], c = cos[t * pairs + i], s = sin[t * pairs + i];
                        (x[at], x[at + 1]) = (a * c - b * s, a * s + b * c);
                    }

        using Tensor gq = vk.Upload(q, TensorShape.D2(all, dim), exact: true), gk = vk.Upload(k, TensorShape.D2(all, dim), exact: true),
            gqScale = vk.Upload(qScale, TensorShape.D1(headDim), exact: true), gkScale = vk.Upload(kScale, TensorShape.D1(headDim), exact: true),
            gCos = vk.Upload(cos, TensorShape.D2(tokens, pairs), exact: true), gSin = vk.Upload(sin, TensorShape.D2(tokens, pairs), exact: true);
        void Same(float[] want, Tensor got, string what)
        {
            var values = new float[want.Length];
            vk.Download(got, values);
            for (int i = 0; i < want.Length; i++)
                Assert.True(MathF.Abs(want[i] - values[i]) <= 2e-5f, $"{what}: value {i} is {values[i]}, expected {want[i]}");
        }

        vk.QKNorm(gq, gk, gqScale, gkScale, tokens, heads, headDim, eps, startToken: before);
        Same(normQ, gq, "norm q");
        Same(normK, gk, "norm k");
        vk.Flux2DRoPE(gq, gk, gCos, gSin, startToken: before, tokenCount: tokens, heads, headDim);
        Same(wantQ, gq, "rotation q");
        Same(wantK, gk, "rotation k");
    }

    /// <summary>
    /// The modulated norm and the gated add with a first row: rows from that row change, as on the plain form of just those rows, and the rows
    /// before and after keep their values. Each kind of rows in a joined tensor is modulated on its own rows this way.
    /// </summary>
    [Fact]
    public void AdaLNAndGateAdd_WithAFirstRow_ChangeOnlyTheirRows()
    {
        VulkanBackend vk;
        try { vk = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
        using var _ = vk;

        const int total = 10, first = 4, count = 3, dim = 16;
        const float eps = 1e-6f, sentinel = 7f;
        var random = new Random(16);
        float[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => random.NextSingle() * 4 - 2)];
        float[] input = Values(total * dim), proj = Values(total * dim), x0 = Values(total * dim);
        float[] shift = Values(dim), scale = Values(dim), gate = Values(dim);
        float[] mod = [.. shift, .. scale, .. gate];

        // The plain form on just those rows, and the gated add on them.
        float[] wantNorm = new float[count * dim];
        DiffusionOps.AdaLNModulate(wantNorm, input.AsSpan(first * dim, count * dim), shift, scale, count, dim, isRmsNorm: false, eps: eps);
        float[] wantX = [.. x0];
        for (int t = 0; t < count; t++)
            for (int i = 0; i < dim; i++)
                wantX[(first + t) * dim + i] += proj[(first + t) * dim + i] * gate[i];

        void Same(float[] want, Tensor got, float[] untouched, string what)
        {
            var values = new float[total * dim];
            vk.Download(got, values);
            for (int r = 0; r < total; r++)
                for (int i = 0; i < dim; i++)
                {
                    bool inside = r >= first && r < first + count;
                    float expected = inside ? want[(r - first) * dim + i] : untouched[r * dim + i];
                    Assert.True(MathF.Abs(values[r * dim + i] - expected) <= 2e-5f, $"{what}: row {r} value {i} is {values[r * dim + i]}, expected {expected}");
                }
        }

        using Tensor gInput = vk.Upload(input, TensorShape.D2(total, dim), exact: true), gOut = vk.Upload(Enumerable.Repeat(sentinel, total * dim).ToArray(), TensorShape.D2(total, dim), exact: true),
            gMod = vk.Upload(mod, TensorShape.D1(3 * dim), exact: true), gX = vk.Upload(x0, TensorShape.D2(total, dim), exact: true),
            gProj = vk.Upload(proj, TensorShape.D2(total, dim), exact: true);
        vk.AdaLNModulate(gOut, gInput, gMod, count, dim, shiftOffset: 0, scaleOffset: dim, isRmsNorm: false, eps: eps, startToken: first);
        Same(wantNorm, gOut, Enumerable.Repeat(sentinel, total * dim).ToArray(), "norm");

        vk.ScaleGateAdd(gX, gProj, gMod, count, dim, gateOffset: 2 * dim, startToken: first);
        Same(wantX.AsSpan(first * dim, count * dim).ToArray(), gX, x0, "gate");
    }
}
