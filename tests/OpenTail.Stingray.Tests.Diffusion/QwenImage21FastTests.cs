using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.QwenImage21;
using System.Runtime.InteropServices;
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
    public void SafetensorsTransformer_IsRecognizedByItsTensorNames()
    {
        string path = Flux3TurboTests.WriteSafetensors(null,
        [
            ("txt_in.text_norm.weight", [1], new byte[4]),
            ("modulation.1.weight", [1], new byte[4]),
            ("transformer_blocks.0.img_mlp.gate_up.weight", [1], new byte[4])
        ]);
        try { Assert.True(QwenImage21Pipeline.IsQwenImage21File(path)); }
        finally { File.Delete(path); }
    }

    [Theory]
    [InlineData("qwen-image-2.1-turbo.gguf", "adapter.safetensors", true)]
    [InlineData("qwen-image-2.1.gguf", "chatrlabs-omni-turbo-v0.2-8step-fp32.safetensors", true)]
    [InlineData("qwen-image-2.1.gguf", "style-adapter.safetensors", false)]
    public void TurboSchedule_IsSelectedForTurboTransformerOrEightStepAdapter(string model, string adapter, bool expected)
    {
        Assert.Equal(expected, QwenImage21Pipeline.UsesTurboSchedule(model, [new(adapter)]));
    }

    [Fact]
    public void SeparateMlpProjections_MatchTheFusedLayout()
    {
        var fused = TinyWeights();
        var split = TinyWeights();
        for (int layer = 0; layer < Tiny.NumLayers; layer++)
        {
            string prefix = $"transformer_blocks.{layer}.img_mlp.";
            float[] gateUp = split.Tensors[prefix + "gate_up.weight"];
            int half = Tiny.MlpHidden * Tiny.HiddenSize;
            split.Tensors.Remove(prefix + "gate_up.weight");
            split.Tensors[prefix + "gate_layer.weight"] = gateUp[..half];
            split.Tensors[prefix + "proj.weight"] = gateUp[half..];
        }
        Assert.True(QwenImage21Model.UsesSplitMlp(split));
        Assert.False(QwenImage21Model.UsesSplitMlp(fused));
        using var a = new QwenImage21Model(fused, Tiny);
        using var b = new QwenImage21Model(split, Tiny);
        float[] text = fused.Floats(30), latent = fused.Floats(12);
        Close(a.Forward(latent, 2, 2, 0.7f, a.ReadPrompt(text)),
            b.Forward(latent, 2, 2, 0.7f, b.ReadPrompt(text)), 2e-5f);
        Assert.Contains(QwenImage21Model.LoraLayers(Tiny, true), l => l.Name.EndsWith("img_mlp.gate_layer", StringComparison.Ordinal));
        Assert.Contains(QwenImage21Model.LoraLayers(Tiny, true), l => l.Name.EndsWith("img_mlp.proj", StringComparison.Ordinal));
    }

    [Fact]
    public void Adapter_MatchesWeightsWithTheSameChangesApplied()
    {
        var plain = TinyWeights();
        var merged = TinyWeights();
        var tensors = new List<(string Name, int[] Shape, byte[] Bytes)>();
        var random = new Random(43);
        const int rank = 2;
        foreach (var layer in QwenImage21Model.LoraLayers(Tiny).Where(l => l.Name.StartsWith("transformer_blocks.0.", StringComparison.Ordinal)))
        {
            float[] down = [.. Enumerable.Range(0, rank * layer.Columns).Select(_ => random.NextSingle() * 0.1f)];
            float[] up = [.. Enumerable.Range(0, layer.Rows * rank).Select(_ => random.NextSingle() * 0.1f)];
            tensors.Add(($"diffusion_model.{layer.Name}.lora_A.weight", [rank, layer.Columns], MemoryMarshal.AsBytes<float>(down).ToArray()));
            tensors.Add(($"diffusion_model.{layer.Name}.lora_B.weight", [layer.Rows, rank], MemoryMarshal.AsBytes<float>(up).ToArray()));
            var matrix = merged.Tensors[layer.Name + ".weight"];
            for (int row = 0; row < layer.Rows; row++)
                for (int col = 0; col < layer.Columns; col++)
                    for (int r = 0; r < rank; r++)
                        matrix[row * layer.Columns + col] += 0.5f * up[row * rank + r] * down[r * layer.Columns + col];
        }
        string path = Flux3TurboTests.WriteSafetensors(null, tensors);
        try
        {
            using var with = new QwenImage21Model(plain, Tiny, loras: [new(path, 0.5f)]);
            using var expected = new QwenImage21Model(merged, Tiny);
            float[] text = plain.Floats(30), latent = plain.Floats(12);
            Close(expected.Forward(latent, 2, 2, 0.7f, expected.ReadPrompt(text)),
                with.Forward(latent, 2, 2, 0.7f, with.ReadPrompt(text)), 2e-5f);
            using var original = new QwenImage21Model(plain, Tiny);
            Assert.True(Difference(original.Forward(latent, 2, 2, 0.7f, original.ReadPrompt(text)),
                with.Forward(latent, 2, 2, 0.7f, with.ReadPrompt(text))) > 1e-5f);
        }
        finally { File.Delete(path); }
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
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DeviceAddOns_MatchProcessorForFusedAndSplitMlp(bool split)
    {
        OpenTail.Stingray.Vulkan.VulkanBackend device;
        try { device = new OpenTail.Stingray.Vulkan.VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var _ = device;
        var p = new QwenImage21Params { LatentChannels = 4, HiddenSize = 256, NumHeads = 2, NumLayers = 2, MlpHidden = 512, TextDim = 10, TimeSinusoidDim = 8, AxesDim = [16, 56, 56] };
        var weights = WeightsFor(p, 0.05f);
        if (split)
            for (int layer = 0; layer < p.NumLayers; layer++)
            {
                string prefix = $"transformer_blocks.{layer}.img_mlp.";
                float[] fused = weights.Tensors[prefix + "gate_up.weight"];
                int half = p.MlpHidden * p.HiddenSize;
                weights.Tensors.Remove(prefix + "gate_up.weight");
                weights.Tensors[prefix + "gate_layer.weight"] = fused[..half];
                weights.Tensors[prefix + "proj.weight"] = fused[half..];
            }
        var tensors = new List<(string Name, int[] Shape, byte[] Bytes)>();
        const int rank = 2;
        foreach (var layer in QwenImage21Model.LoraLayers(p, split))
        {
            float[] down = [.. weights.Floats(rank * layer.Columns).Select(x => x * 0.03f)];
            float[] up = [.. weights.Floats(layer.Rows * rank).Select(x => x * 0.03f)];
            tensors.Add(($"diffusion_model.{layer.Name}.lora_A.weight", [rank, layer.Columns], MemoryMarshal.AsBytes<float>(down).ToArray()));
            tensors.Add(($"diffusion_model.{layer.Name}.lora_B.weight", [layer.Rows, rank], MemoryMarshal.AsBytes<float>(up).ToArray()));
        }
        string path = Flux3TurboTests.WriteSafetensors(null, tensors);
        try
        {
            using var cpu = new QwenImage21Model(weights, p, loras: [new(path, 0.5f)]);
            using var gpu = new QwenImage21Model(weights, p, device, [new(path, 0.5f)]);
            Assert.True(gpu.RunsOnDevice);
            var (text, pictures) = TwoPictures(weights, p);
            var latent = weights.Floats(4 * 4 * 6);
            var expected = cpu.Forward(latent, 4, 6, 0.8f, cpu.ReadPrompt(text, pictures));
            var actual = gpu.Forward(latent, 4, 6, 0.8f, gpu.ReadPrompt(text, pictures));
            Assert.True(Difference(expected, actual) < 2e-3f * expected.Max(MathF.Abs), $"difference {Difference(expected, actual)}");
        }
        finally { File.Delete(path); }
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

        // With given pictures, whose keys and values the chip works out too.
        var (words, pictures) = TwoPictures(weights, p);
        var noise = weights.Floats(4 * 4 * 6);
        var changed = here.Forward(noise, 4, 6, 0.8f, here.ReadPrompt(words, pictures));
        var onDevice = there.Forward(noise, 4, 6, 0.8f, there.ReadPrompt(words, pictures));
        Assert.True(Difference(changed, onDevice) < 2e-3f * changed.Max(MathF.Abs), $"with pictures: difference {Difference(changed, onDevice)}");
    }

    /// <summary>Two words, a 4x2 picture (two states), two words, a 2x2 picture (one state) and a last word.</summary>
    private static (float[] Text, QwenImage21Picture[] Pictures) TwoPictures(FakeWeights weights, QwenImage21Params p) =>
        (weights.Floats(8 * p.TextDim), [new(2, weights.Floats(p.LatentChannels * 8), 4, 2), new(6, weights.Floats(p.LatentChannels * 4), 2, 2)]);

    [Fact]
    public void GivenPictures_TakeTheirPlacesInThePrompt()
    {
        var weights = TinyWeights();
        using var model = new QwenImage21Model(weights, Tiny);
        var (text, pictures) = TwoPictures(weights, Tiny);
        int d = Tiny.HiddenSize;

        var prompt = model.ReadPrompt(text, pictures);
        Assert.Equal(2 + 8 + 2 + 4 + 1, prompt.Tokens);
        Assert.Equal(2 + 4 + 2 + 2 + 1, prompt.Position); // a picture takes its longer side

        // The states that stand for a picture are not read.
        var other = (float[])text.Clone();
        other.AsSpan(2 * Tiny.TextDim, 2 * Tiny.TextDim).Fill(9f);
        Close(prompt.Keys[1], model.ReadPrompt(other, pictures).Keys[1]);

        // A picture sees all of itself and nothing after it: its last token changes its first one, and not the words before.
        var changed = pictures[0] with { Latent = [.. pictures[0].Latent[..^1], pictures[0].Latent[^1] + 1f] };
        var after = model.ReadPrompt(text, [changed, pictures[1]]);
        Close(prompt.Keys[1][..(2 * d)], after.Keys[1][..(2 * d)]);
        Assert.True(Difference(prompt.Keys[1][(2 * d)..(3 * d)], after.Keys[1][(2 * d)..(3 * d)]) > 1e-5f, "a picture should see all of itself");
        Assert.True(Difference(prompt.Keys[1][^d..], after.Keys[1][^d..]) > 1e-6f, "the last word should see the picture");

        // The second picture is not seen by what is before it.
        var second = model.ReadPrompt(text, [pictures[0], pictures[1] with { Latent = weights.Floats(3 * 4) }]);
        Close(prompt.Keys[1][..(12 * d)], second.Keys[1][..(12 * d)]);

        Assert.Throws<ArgumentException>(() => model.ReadPrompt(text, [pictures[1], pictures[0]]));
        Assert.Throws<ArgumentException>(() => model.ReadPrompt(text, [pictures[0] with { At = 7 }]));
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
    public void DownShortcut_AveragesThePlacesOfASquare()
    {
        // One channel of 2x2 into one, and two channels into two with an empty first frame: a group is half empty.
        Close([2.5f], QwenImage21VaeEncoder.Shortcut([1, 2, 3, 4], 1, 1, 1, 2, 2));
        Close([1.25f, 3.25f], QwenImage21VaeEncoder.Shortcut([1, 2, 3, 4, 5, 6, 7, 8], 2, 2, 2, 2, 2));
        // Two channels into four: each gets one row of a square.
        Close([1.5f, 3.5f, 5.5f, 7.5f], QwenImage21VaeEncoder.Shortcut([1, 2, 3, 4, 5, 6, 7, 8], 2, 4, 1, 2, 2));
    }

    [Fact]
    public void Encoder_HalvesPerDownStageButTheLast()
    {
        var p = new QwenImage21VaeEncoderParams { LatentChannels = 3, Dims = [4, 4, 8, 8], TemporalDownsample = [false, true], ResBlocks = 1 };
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
        Conv("encoder.conv1", 4, 4, 3);
        Block("encoder.downsamples.0.downsamples.0", 4, 4);
        Conv("encoder.downsamples.0.downsamples.1.resample.1", 4, 4, 3);
        Block("encoder.downsamples.1.downsamples.0", 4, 8);
        Conv("encoder.downsamples.1.downsamples.1.resample.1", 8, 8, 3);
        Block("encoder.downsamples.2.downsamples.0", 8, 8);
        Block("encoder.middle.0", 8, 8);
        w.Add("encoder.middle.1.norm.gamma", 8);
        Conv("encoder.middle.1.to_qkv", 8, 24, 1);
        Conv("encoder.middle.1.proj", 8, 8, 1);
        Block("encoder.middle.2", 8, 8);
        w.Add("encoder.head.0.gamma", 8);
        Conv("encoder.head.2", 8, 6, 3);
        Conv("conv1", 6, 6, 1);
        var encoder = new QwenImage21VaeEncoder(w, p);

        var latent = encoder.EncodeRaw(w.Floats(4 * 8 * 12), 8, 12);

        Assert.Equal(3 * 2 * 3, latent.Length);
        Assert.All(latent, v => Assert.True(float.IsFinite(v)));
        Assert.Throws<ArgumentException>(() => encoder.EncodeRaw(new float[4 * 6 * 12], 6, 12));
    }

    [Fact]
    public void Normalizing_IsTheWayBack()
    {
        float[] latent = [.. Enumerable.Range(0, 128).Select(i => i / 50f - 1f)];
        Close(latent, QwenImage21VaeDecoder.Normalize(QwenImage21VaeDecoder.Denormalize(latent)));
    }

    [Fact]
    public void AnEditsNoise_DependsOnThePicture()
    {
        float[] picture = [0.1f, 0.2f, 0.3f], other = [0.1f, 0.2f, 0.4f];
        Assert.Equal(42, QwenImage21Pipeline.NoiseSeed(42, []));
        Assert.NotEqual(42, QwenImage21Pipeline.NoiseSeed(42, [picture]));
        Assert.Equal(QwenImage21Pipeline.NoiseSeed(42, [picture]), QwenImage21Pipeline.NoiseSeed(42, [(float[])picture.Clone()]));
        Assert.NotEqual(QwenImage21Pipeline.NoiseSeed(42, [picture]), QwenImage21Pipeline.NoiseSeed(42, [other]));
        Assert.NotEqual(QwenImage21Pipeline.NoiseSeed(42, [picture]), QwenImage21Pipeline.NoiseSeed(43, [picture]));
    }

    [Fact]
    public void AnEditsNoise_IsRandomOnlyWhenAskedFor()
    {
        // The noise is random below 0. Until 2026-12-25 about half of all pictures turned a given seed into such a number, so their edits never came out the same twice.
        for (int n = 0; n < 32; n++)
        {
            float[] picture = [n / 32f, 0.5f, 1f - n / 32f];
            Assert.InRange(QwenImage21Pipeline.NoiseSeed(42, [picture]), 0, int.MaxValue);
            Assert.Equal(-1, QwenImage21Pipeline.NoiseSeed(-1, [picture]));
        }
    }

    [Fact]
    public void Template_HoldsAPlaceForEach32Pixels()
    {
        Assert.Equal(QwenImage21TextConditioning.SystemTurn + "<|im_start|>user\n<image1><|vision_start|><|image_pad|><|image_pad|><|vision_end|>"
            + " <image2><|vision_start|><|image_pad|><|vision_end|>make it red<|im_end|>\n<|im_start|>assistant\n", QwenImage21TextConditioning.Render("make it red", 2, 1));
        Assert.Equal([1, 5], QwenImage21TextConditioning.PictureStarts([8, 7, 7, 9, 8, 7, 9], 7, [2, 1]));
        Assert.Throws<InvalidOperationException>(() => QwenImage21TextConditioning.PictureStarts([8, 7, 9], 7, [2]));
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
