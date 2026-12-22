using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// The picture models attend to every block of a long prompt. Attention over the same 77 rows twice gives what one copy gives (each row's share is
/// halved and counted twice), so a repeated block must change nothing and a different second block must change the result.
/// </summary>
public sealed class LongPromptContextTests
{
    private const int C = 64, Side = 4;

    [Theory]
    [InlineData("sdxl", 2048)]
    [InlineData("sd15", 768)]
    public void EveryBlockOfThePrompt_IsAttendedTo(string model, int contextDim)
    {
        float[] x = Values("x", C * Side * Side, 1f);
        float[] first = Values("first", 77 * contextDim, 1f), second = Values("second", 77 * contextDim, 1f);
        var weights = new SmallWeights(contextDim);
        float[] Run(float[] context) => model == "sdxl"
            ? new SdxlUNet2DConditionModel(weights, prefix: "").SpatialTransformer("t", x, context, C, 1, Side, Side)
            : new UNet2DConditionModel(weights, prefix: "").SpatialTransformer("t", x, context, C, Side, Side);

        float[] one = Run(first), twice = Run([.. first, .. first]), longer = Run([.. first, .. second]);

        Assert.True(one.Max(MathF.Abs) > 0.01f);
        Assert.True(Difference(one, twice) < 1e-3f, $"a repeated block changed the result by {Difference(one, twice)}");
        Assert.True(Difference(one, longer) > 1e-2f, $"the second block hardly changed the result: {Difference(one, longer)}");
    }

    private static float Difference(float[] a, float[] b) => a.Zip(b, (p, q) => MathF.Abs(p - q)).Max();

    private static float[] Values(string name, int count, float scale)
    {
        int seed = 17;
        foreach (char ch in name) seed = unchecked(seed * 31 + ch);
        var random = new Random(seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (random.NextSingle() * 2f - 1f) * scale;
        return values;
    }

    private sealed class SmallWeights(int contextDim) : IWeightLoader
    {
        public bool Contains(string name) => !(name.Contains(".to_") && !name.Contains("to_out") && name.EndsWith(".bias", StringComparison.Ordinal));

        public float[] ReadF32(string name)
        {
            bool bias = name.EndsWith(".bias", StringComparison.Ordinal);
            if (name.Contains("norm")) return bias ? new float[C] : [.. Enumerable.Repeat(1f, C)];
            int outDim = name.Contains("ff.net.0") ? 8 * C : C;
            if (bias) return new float[outDim];
            int inDim = name.Contains("ff.net.2") ? 4 * C : name.Contains("attn2.to_k") || name.Contains("attn2.to_v") ? contextDim : C;
            return Values(name, outDim * inDim, 1f / MathF.Sqrt(inDim));
        }

        public unsafe bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return false;
        }

        public void Dispose() { }
    }
}
