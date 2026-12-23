using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>FLUX.2 Klein's transformer wholly on the graphics chip, against the processor, with the real weights and random tokens.</summary>
public sealed class Flux2KleinGpuParityTests(ITestOutputHelper output) : HeavyTestBase
{
    private const int TextTokens = 24;

    [Fact]
    public void WhollyOnTheDevice_MatchesTheProcessor_ForEveryShape_AndLeavesNothingBehind()
    {
        string? path = ModelLocator.FindDeep("flux-2-klein-4b.safetensors");
        Assert.SkipUnless(path is not null, "FLUX.2 Klein checkpoint not found in any _models folder");
        using var backend = Create();

        var p = Flux2Params.Klein4B;
        using var weights = SafetensorsLoader.Open(path!);
        using var onDevice = new Flux2DiT(weights, p);
        using var onProcessor = new Flux2DiT(weights, p);
        Assert.SkipUnless(onDevice.RunsWhollyOn(backend), "the device has too little memory for Klein");

        var rng = new Random(7);
        float[] text = Values(rng, TextTokens * p.ContextInDim);
        float[] latent = Values(rng, 64 * p.InChannels);
        int live = 0;
        // Landscape, portrait and square with equally many tokens: only the positions differ. The last one repeats the first.
        foreach (var (h, w) in new[] { (4, 16), (16, 4), (8, 8), (4, 16) })
        {
            int[] positions = Grid(h, w, time: 0);
            float[] expected = onProcessor.Forward(latent, positions, null, null, text, TextPositions(), [], 700f);

            var velocity = new float[expected.Length];
            using (var latentGpu = backend.Upload(latent, TensorShape.D2(64, p.InChannels)))
                backend.Download(onDevice.ForwardGpu(latentGpu, positions, text, TextPositions(), 700f, 3.5f, backend), velocity);
            AssertClose(expected, velocity, $"{h}x{w}");

            if (live != 0) Assert.Equal(live, backend.LiveBufferCount); // neither a pass nor a change of shape leaves tensors behind
            live = backend.LiveBufferCount;
        }

        // With a reference picture, as an edit does it.
        int[] target = Grid(4, 8, time: 0), reference = Grid(4, 8, time: 10);
        float[] half = latent[..(32 * p.InChannels)], other = latent[(32 * p.InChannels)..];
        AssertClose(
            onProcessor.Forward(half, target, [other], [reference], text, TextPositions(), [], 300f),
            onDevice.Forward(half, target, [other], [reference], text, TextPositions(), [], 300f, gpuBackend: backend), "edit");
        Assert.Equal(live, backend.LiveBufferCount);
    }

    private void AssertClose(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double difference = 0, size = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            difference += Math.Pow(expected[i] - actual[i], 2);
            size += Math.Pow(expected[i], 2);
        }
        double relative = Math.Sqrt(difference / size);
        output.WriteLine($"{what}: relative difference {relative:E2}");
        Assert.InRange(relative, 0, 0.02);
    }

    private static float[] Values(Random rng, int n)
    {
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);
        return v;
    }

    private static int[] TextPositions()
    {
        var positions = new int[TextTokens * 4];
        for (int i = 0; i < TextTokens; i++) positions[i * 4 + 3] = i;
        return positions;
    }

    private static int[] Grid(int h, int w, int time)
    {
        var positions = new int[h * w * 4];
        for (int i = 0; i < h * w; i++)
        {
            positions[i * 4] = time;
            positions[i * 4 + 1] = i / w;
            positions[i * 4 + 2] = i % w;
        }
        return positions;
    }

    private static VulkanBackend Create()
    {
        try { return new VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); throw; }
    }
}
