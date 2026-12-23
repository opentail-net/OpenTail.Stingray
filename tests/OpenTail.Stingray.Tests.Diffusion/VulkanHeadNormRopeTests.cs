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
}
