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

    private static FakeWeights TinyWeights()
    {
        const int d = 16, mlp = 12;
        var w = new FakeWeights();
        w.Add("img_in.weight", 3 * d);
        w.Add("txt_in.text_norm.weight", 10);
        w.Add("txt_in.in_layer.weight", 10 * d);
        w.Add("txt_in.out_layer.weight", d * d);
        w.Add("time_text_embed.timestep_embedder.linear_1.weight", 8 * d);
        w.Add("time_text_embed.timestep_embedder.linear_2.weight", d * d);
        w.Add("modulation.1.weight", d * 4 * d);
        w.Add("norm_out.linear.weight", d * d);
        w.Add("proj_out.weight", d * 3);
        for (int layer = 0; layer < 2; layer++)
        {
            string b = $"transformer_blocks.{layer}.";
            foreach (var name in new[] { "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0" }) w.Add(b + name + ".weight", d * d);
            w.Add(b + "attn.norm_q.weight", 8, 1f);
            w.Add(b + "attn.norm_k.weight", 8, 1f);
            w.Add(b + "img_mlp.gate_up.weight", d * 2 * mlp);
            w.Add(b + "img_mlp.out.weight", mlp * d);
        }
        return w;
    }

    private static void Close(float[] expected, float[] actual, float tolerance = 1e-5f)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i] - expected[i], -tolerance, tolerance);
    }

    private static float Difference(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();

    /// <summary>The joint hidden states after the last block.</summary>
    private static float[] Hidden(QwenImage21Model model, float[] latent, int h, int w, float sigma, float[] text)
    {
        float[] last = [];
        model.BlockOutput = (_, x) => last = (float[])x.Clone();
        model.Forward(latent, h, w, sigma, text);
        return last;
    }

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
    public void TextRows_DoNotChangeWithTheTime()
    {
        var weights = TinyWeights();
        using var model = new QwenImage21Model(weights, Tiny);
        var latent = weights.Floats(3 * 6);
        var text = weights.Floats(4 * 10);

        var early = Hidden(model, latent, 2, 3, 1f, text);
        var late = Hidden(model, latent, 2, 3, 0.4f, text);

        Close(early[..(4 * 16)], late[..(4 * 16)]);
        Assert.True(Difference(early[(4 * 16)..], late[(4 * 16)..]) > 1e-4f, "the picture rows should follow the time");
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

        var before = Hidden(model, latent, 2, 2, 0.7f, text);
        var after = Hidden(model, latent, 2, 2, 0.7f, changed);

        Close(before[..(3 * 16)], after[..(3 * 16)]);
        Assert.True(Difference(before[(4 * 16)..], after[(4 * 16)..]) > 1e-4f, "the picture should see the last text token");
    }

    [Fact]
    public void CachedSteps_EqualUncachedOnes()
    {
        var weights = TinyWeights();
        using var model = new QwenImage21Model(weights, Tiny);
        var text = weights.Floats(5 * 10);
        var cache = new QwenImage21PrefixCache();
        var first = weights.Floats(3 * 20);
        var second = weights.Floats(3 * 20);

        Close(model.Forward(first, 4, 5, 1f, text), model.Forward(first, 4, 5, 1f, text, cache));
        Assert.True(cache.Filled);
        Close(model.Forward(second, 4, 5, 0.5f, text), model.Forward(second, 4, 5, 0.5f, text, cache));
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
    public void Schedule_HasEightStepsEndingAtZero()
    {
        var sigmas = QwenImage21Pipeline.Sigmas.ToArray();
        Assert.Equal(QwenImage21Pipeline.Steps + 1, sigmas.Length);
        Assert.Equal(1f, sigmas[0]);
        Assert.Equal(0f, sigmas[^1]);
        Assert.Equal(sigmas.OrderByDescending(s => s), sigmas);
    }
}
