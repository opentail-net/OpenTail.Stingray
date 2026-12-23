using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.QwenImage21;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Qwen-Image 2.1 with small made-up weights: layout, attention, caching, decoder sizes and the refusals.</summary>
public sealed class QwenImage21FastTests
{
    private sealed class FakeWeights : IWeightLoader
    {
        public readonly Dictionary<string, float[]> Tensors = new(StringComparer.Ordinal);
        private readonly Random _random = new(7);

        public void Add(string name, int length, float spread = 0.3f) =>
            Tensors[name] = [.. Enumerable.Range(0, length).Select(_ => (float)(_random.NextDouble() * 2 - 1) * spread)];

        public float[] Floats(int length) => [.. Enumerable.Range(0, length).Select(_ => (float)(_random.NextDouble() * 2 - 1))];

        public bool Contains(string name) => Tensors.ContainsKey(name);
        public float[] ReadF32(string name) => (float[])Tensors[name].Clone();

        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return false;
        }

        public void Dispose() { }
    }

    private static readonly QwenImage21Params Tiny = new()
    {
        LatentChannels = 3, HiddenSize = 16, NumHeads = 2, NumLayers = 2, MlpHidden = 12, TextDim = 10, TimeSinusoidDim = 8, AxesDim = [2, 2, 4],
    };

    private static FakeWeights TinyWeights() => WeightsFor(Tiny, 0.3f);

    private static FakeWeights WeightsFor(QwenImage21Params p, float spread)
    {
        int d = p.HiddenSize;
        var w = new FakeWeights();
        void Matrix(string name, int outDim, int inDim) => w.Add(name + ".weight", outDim * inDim, spread);
        Matrix("img_in", d, p.LatentChannels);
        w.Add("txt_in.text_norm.weight", p.TextDim, spread);
        Matrix("txt_in.in_layer", d, p.TextDim);
        Matrix("txt_in.out_layer", d, d);
        Matrix("time_text_embed.timestep_embedder.linear_1", d, p.TimeSinusoidDim);
        Matrix("time_text_embed.timestep_embedder.linear_2", d, d);
        Matrix("modulation.1", 4 * d, d);
        Matrix("norm_out.linear", d, d);
        Matrix("proj_out", p.LatentChannels, d);
        for (int layer = 0; layer < p.NumLayers; layer++)
        {
            string b = $"transformer_blocks.{layer}.";
            foreach (var name in new[] { "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0" }) Matrix(b + name, d, d);
            w.Add(b + "attn.norm_q.weight", p.HeadDim, 1f);
            w.Add(b + "attn.norm_k.weight", p.HeadDim, 1f);
            Matrix(b + "img_mlp.gate_up", 2 * p.MlpHidden, d);
            Matrix(b + "img_mlp.out", d, p.MlpHidden);
        }
        return w;
    }

    private static void Close(float[] expected, float[] actual, float tolerance = 1e-5f)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i] - expected[i], -tolerance, tolerance);
    }

    private static float Difference(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();

    [Fact]
    public void Positions_OfTwoTextTokensAndATwoByThreePicture()
    {
        Assert.Equal([0, 0, 0, 1, 1, 1], QwenImage21RoPE.TextPositions(2));
        Assert.Equal([2, -1, -2, 2, -1, -1, 2, -1, 0, 2, 0, -2, 2, 0, -1, 2, 0, 0], QwenImage21RoPE.ImagePositions(2, 2, 3));

        var (cos, sin) = QwenImage21RoPE.Build([2, -1, 3], [2, 2, 4], 10000f);
        Close([MathF.Cos(2), MathF.Cos(-1), MathF.Cos(3), MathF.Cos(0.03f)], cos);
        Close([MathF.Sin(2), MathF.Sin(-1), MathF.Sin(3), MathF.Sin(0.03f)], sin);
    }

    [Fact]
    public void ALaterTextToken_DoesNotChangeAnEarlierOne()
    {
        var weights = TinyWeights();
        using var model = new QwenImage21Model(weights, Tiny);
        var latent = weights.Floats(3 * 4);
        var text = weights.Floats(4 * 10);
        var changed = (float[])text.Clone();
        for (int i = 3 * 10; i < changed.Length; i++) changed[i] = -changed[i];

        var before = model.ReadPrompt(text);
        var after = model.ReadPrompt(changed);

        for (int layer = 0; layer < 2; layer++)
        {
            Close(before.Keys[layer][..(3 * 16)], after.Keys[layer][..(3 * 16)]);
            Close(before.Values[layer][..(3 * 16)], after.Values[layer][..(3 * 16)]);
        }
        Assert.True(Difference(model.Forward(latent, 2, 2, 0.7f, before), model.Forward(latent, 2, 2, 0.7f, after)) > 1e-4f,
            "the picture should see the last text token");
    }

    /// <summary>The chip against the processor, with sizes its shaders take: heads of 128 and rows of 256.</summary>
    [Fact]
    public void BlocksOnTheDevice_GiveTheProcessorsVelocity()
    {
        OpenTail.Stingray.Vulkan.VulkanBackend device;
        try { device = new OpenTail.Stingray.Vulkan.VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var _ = device;
        var p = new QwenImage21Params { LatentChannels = 4, HiddenSize = 256, NumHeads = 2, NumLayers = 2, MlpHidden = 512, TextDim = 10, TimeSinusoidDim = 8, AxesDim = [16, 56, 56] };
        var weights = WeightsFor(p, 0.05f);
        using var here = new QwenImage21Model(weights, p);
        using var there = new QwenImage21Model(weights, p, device);
        Assert.True(there.RunsOnDevice);
        var prompts = new[] { 5, 3 }.Select(tokens => weights.Floats(tokens * 10)).ToArray();

        // Two prompts and two sizes, so that the working buffers are made anew while the weights stay.
        foreach (var (text, h, w, sigma) in new[] { (prompts[0], 4, 6, 1f), (prompts[0], 4, 6, 0.5f), (prompts[1], 6, 6, 0.7f) })
        {
            var latent = weights.Floats(4 * h * w);
            var expected = here.Forward(latent, h, w, sigma, here.ReadPrompt(text));
            var actual = there.Forward(latent, h, w, sigma, there.ReadPrompt(text));
            float size = expected.Max(MathF.Abs);
            Assert.True(Difference(expected, actual) < 2e-3f * size, $"difference {Difference(expected, actual)} at size {size}");
        }
    }

    [Fact]
    public void TextNormWeight_IsScaleMinusOne()
    {
        var weights = TinyWeights();
        using var model = new QwenImage21Model(weights, Tiny);
        var text = weights.Floats(2 * 10);

        weights.Tensors["txt_in.text_norm.weight"] = new float[10];
        Assert.Contains(model.ProjectText(text, 2), v => MathF.Abs(v) > 1e-3f);

        // The reader keeps what it read, so the other value needs its own model.
        weights.Tensors["txt_in.text_norm.weight"] = [.. Enumerable.Repeat(-1f, 10)];
        using var zeroed = new QwenImage21Model(weights, Tiny);
        Assert.All(zeroed.ProjectText(text, 2), v => Assert.Equal(0f, v));
    }

    [Fact]
    public void Shortcut_DealsInputChannelsOutOverThePlaces()
    {
        float[] x = [1, 2];
        // Two channels, one output channel, no time doubling: the first channel fills the upper row, the second the lower.
        Assert.Equal([1f, 1f, 2f, 2f], QwenImage21VaeDecoder.Shortcut(x, 2, 1, 1, 1, 1));
        // With time doubling a single frame keeps the second frame's places, all from the second channel.
        Assert.Equal([2f, 2f, 2f, 2f], QwenImage21VaeDecoder.Shortcut(x, 2, 1, 2, 1, 1));
    }

    [Fact]
    public void Decoder_GrowsByTwoPerUpStageButTheLast()
    {
        var p = new QwenImage21VaeParams { LatentChannels = 4, Dims = [8, 8, 8, 4], TemporalUpsample = [true, false, false], ResBlocks = 1 };
        var w = new FakeWeights();
        void Conv(string name, int inCh, int outCh, int k)
        {
            w.Add(name + ".weight", outCh * inCh * k * k);
            w.Add(name + ".bias", outCh);
        }
        void Block(string name, int inCh, int outCh)
        {
            w.Add(name + ".residual.0.gamma", inCh);
            Conv(name + ".residual.2", inCh, outCh, 3);
            w.Add(name + ".residual.3.gamma", outCh);
            Conv(name + ".residual.6", outCh, outCh, 3);
            if (inCh != outCh) Conv(name + ".shortcut", inCh, outCh, 1);
        }
        Conv("conv2", 4, 4, 1);
        Conv("decoder.conv1", 4, 8, 3);
        Block("decoder.middle.0", 8, 8);
        w.Add("decoder.middle.1.norm.gamma", 8);
        Conv("decoder.middle.1.to_qkv", 8, 24, 1);
        Conv("decoder.middle.1.proj", 8, 8, 1);
        Block("decoder.middle.2", 8, 8);
        Block("decoder.upsamples.0.upsamples.0", 8, 8);
        Conv("decoder.upsamples.0.upsamples.1.resample.1", 8, 8, 3);
        Block("decoder.upsamples.1.upsamples.0", 8, 8);
        Conv("decoder.upsamples.1.upsamples.1.resample.1", 8, 8, 3);
        Block("decoder.upsamples.2.upsamples.0", 8, 4);
        w.Add("decoder.head.0.gamma", 4);
        Conv("decoder.head.2", 4, 4, 3);

        var pixels = new QwenImage21VaeDecoder(w, p).DecodeRaw(w.Floats(4 * 2 * 3), 2, 3);

        Assert.Equal(4 * 8 * 12, pixels.Length);
        Assert.All(pixels, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void Transparency_IsLaidOverWhite()
    {
        // Two pixels: opaque, and fully transparent.
        float[] rgba = [0.2f, 0.2f, 0.4f, 0.4f, 0.6f, 0.6f, 1f, 0f];
        Close([0.2f, 1f, 0.4f, 1f, 0.6f, 1f], QwenImage21Pipeline.OverWhite(rgba));
    }

    [Theory]
    [InlineData(512, 512, true)]
    [InlineData(1024, 576, true)]
    [InlineData(528, 512, false)]
    [InlineData(512, 16, false)]
    [InlineData(0, 512, false)]
    public void Sizes_MustDivideByThirtyTwo(int width, int height, bool accepted) =>
        Assert.Equal(accepted, QwenImage21Pipeline.SizeError(width, height) is null);

    [Fact]
    public void Template_DropsTheSystemTurnsTokens()
    {
        // A made-up tokenizer: one token per line.
        static int[] Encode(string text) => [.. text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(line => line.GetHashCode())];

        var (tokens, dropped) = QwenImage21TextConditioning.Tokenize(Encode, "a cat");

        Assert.Equal(Encode(QwenImage21TextConditioning.SystemTurn).Length, dropped);
        Assert.Equal(Encode("<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n"), tokens[dropped..]);
        Assert.EndsWith("<|im_start|>user\n <|im_end|>\n<|im_start|>assistant\n", QwenImage21TextConditioning.Render(""));
    }

    [Fact]
    public void TurboSchedule_HasEightStepsEndingAtZero()
    {
        var sigmas = QwenImage21Pipeline.TurboSigmas.ToArray();
        Assert.Equal(QwenImage21Pipeline.TurboSteps + 1, sigmas.Length);
        Assert.Equal(1f, sigmas[0]);
        Assert.Equal(0f, sigmas[^1]);
        Assert.Equal(sigmas.OrderByDescending(s => s), sigmas);
    }

    /// <summary>First four, middle and last four levels from diffusers 0.40.0's FlowMatchEulerDiscreteScheduler with the full model's scheduler_config.json.</summary>
    [Theory]
    [InlineData(1024, 40, new[] { 1f, 0.984919f, 0.969517f, 0.953784f, 0.623013f, 0.101753f, 0.061581f, 0.02f, 0f })]
    [InlineData(1024, 20, new[] { 1f, 0.968167f, 0.93495f, 0.900257f, 0.606309f, 0.179693f, 0.102506f, 0.02f, 0f })]
    [InlineData(16384, 40, new[] { 1f, 0.992646f, 0.985013f, 0.977085f, 0.772438f, 0.175179f, 0.10223f, 0.02f, 0f })]
    public void FullSchedule_MatchesDiffusers(int pictureTokens, int steps, float[] expected)
    {
        var sigmas = QwenImage21Pipeline.Sigmas(steps, pictureTokens);
        Assert.Equal(steps + 1, sigmas.Length);
        Close(expected, [.. sigmas[..4], sigmas[steps / 2], .. sigmas[^4..]], 2e-6f);
    }
}
