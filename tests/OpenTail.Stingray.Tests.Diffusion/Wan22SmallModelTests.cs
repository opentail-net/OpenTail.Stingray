using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Wan;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>What Wan 2.2's 5B does differently from the other Wan models: 48 channels, and sizes that only the file tells. Made-up weights.</summary>
public sealed class Wan22SmallModelTests
{
    private const int Channels = 48;

    private sealed class MadeUp : IWeightLoader
    {
        private readonly Dictionary<string, float[]> _tensors = new(StringComparer.Ordinal);
        private readonly Random _random = new(42);
        public MadeUp Add(string name, int length, float size = 0.01f)
        {
            var values = new float[length];
            for (int i = 0; i < length; i++) values[i] = (_random.NextSingle() * 2f - 1f) * size;
            _tensors[name] = values;
            return this;
        }
        public bool Contains(string name) => _tensors.ContainsKey(name);
        public float[] ReadF32(string name) => _tensors[name];
        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return false;
        }
        public void Dispose() { }
    }

    [Theory]
    [InlineData(3072, 48, 14336, 30, 24)]   // 2.2 5B
    [InlineData(1536, 16, 8960, 30, 12)]    // 2.1 1.3B
    [InlineData(5120, 16, 13824, 40, 40)]   // 14B
    public void SizesComeFromTheFile(int dim, int channels, int feedForward, int layers, int heads)
    {
        var file = new MadeUp().Add("patch_embedding.weight", dim * channels * 4).Add("patch_embedding.bias", dim).Add("blocks.0.ffn.0.bias", feedForward);
        for (int i = 0; i < layers; i++) file.Add($"blocks.{i}.self_attn.q.weight", 1);
        using var model = new WanModel(file);
        Assert.Equal((dim, channels, channels * 4, feedForward, layers, heads, 128), (model.Dim, model.Channels, model.PatchValues, model.FfnDim, model.NumLayers, model.NumHeads, model.HeadDim));
    }

    [Fact]
    public void A14BI2VInputChannelsAreNotMistakenForOutputLatents()
    {
        var file = new MadeUp().Add("patch_embedding.weight", 128 * 36 * 4).Add("patch_embedding.bias", 128);
        using var model = new WanModel(file);
        Assert.Equal(36, model.InputChannels);
        Assert.Equal(16, model.Channels);
        Assert.Equal(64, model.PatchValues);
        Assert.True(model.RequiresImageConditioning);
        var error = Assert.Throws<ArgumentException>(() => model.Forward([], 500f, [], 1, 2, 2));
        Assert.Contains("conditioning", error.Message);
    }

    /// <summary>A patch goes in with its channels outside and comes out with them inside, as the reference has it.</summary>
    [Fact]
    public void PatchesHoldAllChannels()
    {
        const int frames = 2, h = 4, w = 6, tokens = frames * 2 * 3;
        var latent = new float[Channels * frames * h * w];
        for (int i = 0; i < latent.Length; i++) latent[i] = i;
        var packed = WanModel.PackLatents(latent, frames, h, w, Channels);
        Assert.Equal(tokens * Channels * 4, packed.Length);
        int At(int c, int f, int y, int x) => ((c * frames + f) * h + y) * w + x;
        int token = (1 * 2 + 1) * 3 + 2;
        Assert.Equal(At(37, 1, 3, 4), packed[token * Channels * 4 + 37 * 4 + 1 * 2 + 0]);

        var result = new float[packed.Length];
        result[token * Channels * 4 + (1 * 2 + 0) * Channels + 37] = 1f;
        var unpacked = WanModel.UnpackLatents(result, frames, h, w, Channels);
        Assert.Equal(At(37, 1, 3, 4), Array.IndexOf(unpacked, 1f));
        Assert.Equal(1f, unpacked.Sum());
    }

    /// <summary>With a clean first frame its rows take the values for time zero, so the result must also differ from the one without.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ChipAndProcessorAgree(bool cleanFirstFrame)
    {
        VulkanBackend? found = null;
        try { found = new VulkanBackend(); } catch (Exception) { }
        Assert.SkipWhen(found is null, "no Vulkan device");
        using var device = found!;
        const int dim = 256, heads = 2, feedForward = 512, frames = 2, h = 8, w = 8, tokens = frames * 4 * 4, words = 6;
        var file = new MadeUp().Add("patch_embedding.weight", dim * Channels * 4).Add("patch_embedding.bias", dim).Add("time_embedding.0.weight", dim * 256, 0.1f).Add("time_embedding.2.weight", dim * dim, 0.1f)
            .Add("time_projection.1.weight", dim * 6 * dim, 0.1f).Add("text_embedding.0.weight", dim * WanModel.TextDim).Add("text_embedding.2.weight", dim * dim)
            .Add("head.modulation", dim * 2).Add("head.head.weight", Channels * 4 * dim, 0.1f).Add("head.head.bias", Channels * 4);
        const string b = "blocks.0.";
        file.Add(b + "modulation", dim * 6, 0.5f).Add(b + "norm3.weight", dim).Add(b + "norm3.bias", dim).Add(b + "ffn.0.weight", feedForward * dim).Add(b + "ffn.0.bias", feedForward).Add(b + "ffn.2.weight", dim * feedForward).Add(b + "ffn.2.bias", dim);
        foreach (string attention in new[] { "self_attn.", "cross_attn." })
        {
            foreach (string part in new[] { "q", "k", "v", "o" }) file.Add(b + attention + part + ".weight", dim * dim, 0.1f).Add(b + attention + part + ".bias", dim);
            file.Add(b + attention + "norm_q.weight", dim, 1f).Add(b + attention + "norm_k.weight", dim, 1f);
        }
        using var model = new WanModel(file, numHeads: heads, backend: device);
        Assert.Equal((Channels, dim / heads, feedForward, 1), (model.Channels, model.HeadDim, model.FfnDim, model.NumLayers));

        var latent = new MadeUp().Add("x", Channels * frames * h * w, 2f).ReadF32("x");
        var text = new MadeUp().Add("x", words * WanModel.TextDim, 1f).ReadF32("x");
        var processor = model.Forward(latent, 500f, text, frames, h, w, cleanFirstFrame: cleanFirstFrame);
        if (cleanFirstFrame) Assert.True(Off(model.Forward(latent, 500f, text, frames, h, w), processor) > 0.01);
        var weights = model.GetOrCreateGpuWeights();
        var (cos, sin) = WanRoPE.Compute3DRoPECompact(frames, h / 2, w / 2, headDim: model.HeadDim);
        using var space = new WanGpuWorkspace(device, tokens, dim, feedForward, 1, words, cos, sin, headDim: model.HeadDim, patchValues: model.PatchValues, cleanTokens: cleanFirstFrame ? tokens / frames : 0);
        model.PrecomputeCrossKvCacheGpu(text, space, weights, device);
        var chip = model.ForwardGpu(latent, 500f, text, frames, h, w, space, weights, device);

        Assert.Equal(latent.Length, processor.Length);
        Assert.True(Off(chip, processor) < 0.002, $"relative L2 {Off(chip, processor):F5}");
    }

    private static double Off(float[] got, float[] want)
    {
        double off = 0, all = 0;
        for (int i = 0; i < want.Length; i++) (off, all) = (off + Math.Pow(got[i] - want[i], 2), all + Math.Pow(want[i], 2));
        return Math.Sqrt(off / all); // not a number for an empty result, which fails every comparison
    }
}
