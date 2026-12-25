using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.AceStep.Vae;
using OpenTail.Stingray.Diffusion.GatedBlocks;
using OpenTail.Stingray.Diffusion.TextEncoders;
using OpenTail.Stingray.Diffusion.Songs;
using OpenTail.Stingray.Diffusion.YuE2;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>YuE2's parts on small made-up models: the choice of words, layers with merged matrices and kept rows, the converter's sizes from its file.</summary>
public sealed class YuE2Tests
{
    [Fact]
    public void Prompt_IsTheTaskThenStyleAndLyrics() =>
        Assert.Equal("Generate music with codec tokens from the given conditions.\n[Tags]\nslow blues\n[Lyrics]\n[verse]\nRain\n",
            YuE2Tokens.Render("slow blues", "[verse]\nRain", SongScore.None));

    [Fact]
    public void Stretches_CoverTheMusic_AndFitTheContext()
    {
        Assert.Equal([(0, 1500)], YuE2Tokens.Stretches(1500, 900));
        // (100 - 17 - 3) / 2 = 40 frames: their words, an end mark, their sound and its two edge rows make 100 with the 17.
        Assert.Equal([(0, 40), (40, 80), (80, 85)], YuE2Tokens.Stretches(85, 17, context: 100));
        Assert.Throws<ArgumentException>(() => YuE2Tokens.Stretches(10, 98, context: 100));
    }

    [Fact]
    public void Levels_StartAtNoise_AndEndAtZero()
    {
        float[] levels = YuE2Pipeline.Levels(4);
        float[] expected = [1f, 0.75025f, 0.5005f, 0.25075f, 0f];
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], levels[i], 1e-6f);
    }

    [Fact]
    public void Choice_TheEndWaits_AndRepeatsAreHeldBackByTheirNumber()
    {
        // Always the best word: 0 has 4, 1 has 3.5, the end more than both but not among the first five.
        var choice = new WordChoice(new WordSampling(0, 1, 100, 1.1f, 4, AtLeast: 5), words: 3, seed: 1);
        List<int> words = [];
        while (words.Count < 20 && choice.Next([4f, 3.5f, -1f], [9f, 10f]) is var word && word != 4) words.Add(word);
        // 4, then 4/1.1 = 3.64, then 3.31 against 3.5, then 3.31 against 3.18, then 3.01 (three times) against 3.18.
        Assert.Equal([0, 0, 1, 0, 1], words);
    }

    [Fact]
    public void Choice_KeepsTheLikeliestWords_AndDrawsThemByTheirShare()
    {
        // Shares 0.5, 0.3, 0.15, 0.05.
        float[] shares = [0.5f, 0.3f, 0.15f, 0.05f];
        int[] Count(WordSampling how)
        {
            var times = new int[5];
            var choice = new WordChoice(how, 4, seed: 5);
            for (int i = 0; i < 4000; i++) times[choice.Next(Array.ConvertAll(shares, MathF.Log), [float.NegativeInfinity])]++;
            return times;
        }
        var plain = new WordSampling(1f, 1f, 100, 1f, 50);
        int[] all = Count(plain), three = Count(plain with { TopK = 3 }), most = Count(plain with { TopP = 0.7f }), kept = Count(plain with { TopP = 0.1f, AlwaysKept = 3 });
        for (int i = 0; i < 4; i++) Assert.InRange(all[i] / 4000f, shares[i] - 0.04f, shares[i] + 0.04f);
        Assert.Equal((true, 0), (three[2] > 0, three[3]));
        Assert.Equal((true, 0, 0), (most[1] > 0, most[2], most[3]));
        Assert.Equal((true, 0), (kept[2] > 0, kept[3]));

        // Of the two likeliest, the first alone has 0.625, but only half of everything.
        int[] ofTwo = Count(plain with { TopK = 2, TopP = 0.6f }), ofAll = Count(plain with { TopK = 2, TopP = 0.6f, ShareOfAll = true });
        Assert.Equal((0, true), (ofTwo[1], ofAll[1] > 0));
    }

    [Fact]
    public void Steps_AreTheReferences()
    {
        // The direction is x itself. The numbers are k-diffusion's and ComfyUI's rules worked out apart from this code; the true curve ends at 0.36740.
        static float[] Slope(float[] x, float level) => (float[])x.Clone();
        var levels = EulerFlowScheduler.FromLevels([1f, 0.7f, 0.45f, 0.2f, 0.05f, 0f]);
        Assert.Equal(0.3179531f, levels.Denoise([1f], Slope)[0], 1e-6f);
        Assert.Equal(0.3803384f, levels.Denoise([1f], Slope, steps: FlowSteps.Midpoint)[0], 1e-6f);
        Assert.Equal(0.3717939f, levels.Denoise([1f], Slope, steps: FlowSteps.Adams)[0], 1e-6f);
    }

    private const int Hidden = 256, Head = 64, KeyHeads = 2, Inner = 512;

    /// <summary>Two layers in a file twice: as "a." with a matrix for each product, as "b." with the merged ones of YuE2.</summary>
    private static string TwoLayers()
    {
        List<(string, int[], byte[])> tensors = [];
        for (int l = 0; l < 2; l++)
        {
            var random = new Random(4 + l);
            float[] Values(int count, float from, float reach) => [.. Enumerable.Range(0, count).Select(_ => from + random.NextSingle() * reach)];
            float[] Matrix(int rows) => Values(rows * Hidden, -0.05f, 0.1f);
            void Add(string name, float[] values, params int[] shape) => tensors.Add((name, shape, MemoryMarshal.AsBytes<float>(values).ToArray()));
            string a = $"a.model.layers.{l}.", b = $"b.model.layers.{l}.";
            foreach (var (name, values, shape) in new (string, float[], int[])[]
            {
                ("input_layernorm", Values(Hidden, 0.5f, 1), [Hidden]), ("post_attention_layernorm", Values(Hidden, 0.5f, 1), [Hidden]),
                ("self_attn.q_norm", Values(Head, 0.5f, 1), [Head]), ("self_attn.k_norm", Values(Head, 0.5f, 1), [Head]),
                ("self_attn.o_proj", Matrix(Hidden), [Hidden, Hidden]), ("mlp.down_proj", Matrix(Inner), [Hidden, Inner]),
            })
                foreach (string p in new[] { a, b }) Add(p + name + ".weight", values, shape);
            float[] q = Matrix(Hidden), k = Matrix(KeyHeads * Head), v = Matrix(KeyHeads * Head), gate = Matrix(Inner), up = Matrix(Inner);
            Add(a + "self_attn.q_proj.weight", q, Hidden, Hidden);
            Add(a + "self_attn.k_proj.weight", k, KeyHeads * Head, Hidden);
            Add(a + "self_attn.v_proj.weight", v, KeyHeads * Head, Hidden);
            Add(a + "mlp.gate_proj.weight", gate, Inner, Hidden);
            Add(a + "mlp.up_proj.weight", up, Inner, Hidden);
            Add(b + "self_attn.qkv_proj.weight", [.. q, .. k, .. v], Hidden + 2 * KeyHeads * Head, Hidden);
            Add(b + "mlp.gate_up_proj.weight", [.. gate, .. up], 2 * Inner, Hidden);
        }
        return Flux3TurboTests.WriteSafetensors(null, tensors);
    }

    private static float[] SomeRows(int rows)
    {
        var random = new Random(9);
        return [.. Enumerable.Range(0, rows * Hidden).Select(_ => random.NextSingle() * 2 - 1)];
    }

    [Fact]
    public void MergedMatrices_AndKeptRows_GiveWhatOnePassWithSeparateOnesGives()
    {
        const int rows = 20, before = 13;
        string path = TwoLayers();
        try
        {
            using var file = SafetensorsLoader.Open(path);
            using var separate = new Qwen3HiddenStates(file, 10_000f, "a.");
            using var merged = new Qwen3HiddenStates(file, 10_000f, "b.");
            Assert.Equal((4, KeyHeads, Head, Inner, 2, 0), (merged.QueryHeads, merged.KvHeads, merged.HeadDim, merged.Intermediate, merged.Layers, merged.Vocab));

            var given = SomeRows(rows);
            var whole = (float[])given.Clone();
            separate.RunRows(whole, rows, separate.NewMemory(rows), causal: true, keep: true);

            // The same rows in two parts, the second after what the first one left.
            var memory = merged.NewMemory(rows);
            float[] first = given[..(before * Hidden)], second = given[(before * Hidden)..];
            merged.RunRows(first, before, memory, causal: true, keep: true);
            Assert.Equal(before, memory.Length);
            var tried = (float[])second.Clone();
            merged.RunRows(tried, rows - before, memory, causal: false, keep: false);
            Assert.Equal(before, memory.Length);
            merged.RunRows(second, rows - before, memory, causal: true, keep: true);
            Close(whole, [.. first, .. second], 1e-4f);

            // Looking ahead changes the first of these rows.
            Assert.NotEqual(second[..Hidden], tried[..Hidden]);
            Assert.Throws<ArgumentException>(() => merged.RunRows(new float[Hidden], 1, memory, causal: true, keep: true));
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>Heads that share a key, and rows that see kept ones: the blocks on the chip against the layers on the processor.</summary>
    [Fact]
    public void BlocksOnTheDevice_SeeKeptRows_AsTheLayersDo()
    {
        VulkanBackend device;
        try { device = new VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var _ = device;
        string path = TwoLayers();
        try
        {
            using var file = SafetensorsLoader.Open(path);
            using var layers = new Qwen3HiddenStates(file, 10_000f, "b.");
            var shape = new GatedBlockShape("b.model.layers", 2, Hidden, Hidden / Head, Head, Inner, Head / 2, Qwen3HiddenStates.Eps, ["self_attn.qkv_proj"], "self_attn.o_proj",
                ["mlp.gate_up_proj"], "mlp.down_proj", "self_attn.q_norm.weight", "self_attn.k_norm.weight", QkvByHead: false, Bias: false) { KeyHeads = KeyHeads };
            Assert.True(GatedBlocksOnDevice.FitsOn(device, file, shape));
            using var blocks = new GatedBlocksOnDevice(device, file, shape);
            // A second set of kept rows replaces the first, and there may be fewer rows than there is room for.
            foreach (var (before, rows, room) in new[] { (13, 30, 30), (40, 21, 25) })
            {
                var memory = layers.NewMemory(before + room);
                layers.RunRows(SomeRows(before), before, memory, causal: true, keep: true);
                float[] here = SomeRows(rows), there = SomeRows(rows);
                layers.RunRows(here, rows, memory, causal: false, keep: false);

                blocks.Remember(before, room, block => (memory.Keys[block], memory.Values[block]));
                var turns = shape.Rope(rows, (row, angles) =>
                {
                    for (int i = 0; i < angles.Length; i++) angles[i] = (before + row) * MathF.Pow(10_000f, -2f * i / Head);
                });
                blocks.Run(there, turns, [new BlockRows(0, rows)],
                    block => [shape.Modulation([], file.ReadF32($"b.model.layers.{block}.input_layernorm.weight"), file.ReadF32($"b.model.layers.{block}.post_attention_layernorm.weight"))]);
                Close(here, there, 2e-3f);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Converter_TakesItsSizesFromTheFile_AndStretchesChangeNothing()
    {
        // Two blocks, three and two times longer; the odd one needs a place more at its end.
        int[] channels = [32, 16, 16], strides = [3, 2];
        const int latentChannels = 4, frames = 90;
        var random = new Random(6);
        List<(string, int[], byte[])> tensors = [];
        void Add(string numbered, string named, float reach, float from, params int[] shape)
        {
            float[] values = [.. Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => from + (random.NextSingle() * 2 - 1) * reach)];
            foreach (string name in new[] { "x.decoder." + numbered, "decoder." + named }) tensors.Add((name, shape, MemoryMarshal.AsBytes<float>(values).ToArray()));
        }
        void Conv(string numbered, string named, bool bias, int biases, params int[] shape)
        {
            Add(numbered + ".weight_g", named + ".weight_g", 0.2f, 0.6f, shape[0], 1, 1);
            Add(numbered + ".weight_v", named + ".weight_v", 1f, 0f, shape);
            if (bias) Add(numbered + ".bias", named + ".bias", 0.1f, 0f, biases);
        }
        void Snake(string numbered, string named, int count)
        {
            Add(numbered + ".alpha", named + ".alpha", 0.5f, 0f, count);
            Add(numbered + ".beta", named + ".beta", 0.5f, 0f, count);
        }
        Conv("layers.0", "conv1", true, channels[0], channels[0], latentChannels, 7);
        for (int i = 0; i < 2; i++)
        {
            string at = $"layers.{i + 1}.layers.", to = $"block.{i}.";
            Snake(at + "0", to + "snake1", channels[i]);
            Conv(at + "1", to + "conv_t1", true, channels[i + 1], channels[i], channels[i + 1], 2 * strides[i]);
            for (int u = 0; u < 3; u++)
            {
                string from = $"{at}{u + 2}.layers.", unit = $"{to}res_unit{u + 1}.";
                Snake(from + "0", unit + "snake1", channels[i + 1]);
                Conv(from + "1", unit + "conv1", true, channels[i + 1], channels[i + 1], channels[i + 1], 7);
                Snake(from + "2", unit + "snake2", channels[i + 1]);
                Conv(from + "3", unit + "conv2", true, channels[i + 1], channels[i + 1], channels[i + 1], 1);
            }
        }
        Snake("layers.3", "snake1", channels[2]);
        Conv("layers.4", "conv2", false, 0, 2, channels[2], 7);

        string path = Flux3TurboTests.WriteSafetensors(null, tensors);
        try
        {
            using var file = SafetensorsLoader.Open(path);
            var weights = AceStepOobleckDecoderWeights.LoadNumbered(file, "x.decoder.");
            Assert.Equal((latentChannels, 6), (weights.LatentChannels, weights.SamplesPerFrame));
            Assert.Equal(channels, weights.Channels);
            Assert.Equal(strides, weights.Strides);

            float[] latent = [.. Enumerable.Range(0, latentChannels * frames).Select(_ => random.NextSingle() * 2 - 1)];
            var whole = AceStepOobleckDecoder.Decode(weights, latent, frames);
            Assert.Equal(2 * frames * 6, whole.Length);
            Close(whole, AceStepOobleckDecoder.Decode(AceStepOobleckDecoderWeights.Load(file), latent, frames), 0f);
            Close(whole, AceStepOobleckDecoder.DecodeInStretches(weights, latent, frames, stretch: 16), 1e-4f);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void OtherFiles_AreNotTakenForYuE2()
    {
        string path = Flux3TurboTests.WriteSafetensors(null, [("model.diffusion_model.vae2llm.weight", [1], new byte[4])]);
        try
        {
            Assert.False(YuE2Pipeline.IsYuE2File(path));
            Assert.False(YuE2Pipeline.IsYuE2File(path + ".none"));
            Assert.Throws<InvalidDataException>(() => YuE2Pipeline.Load(path));
            File.WriteAllText(path, "");
            Assert.False(YuE2Pipeline.IsYuE2File(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void Close(float[] expected, float[] got, float tolerance)
    {
        Assert.Equal(expected.Length, got.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - got[i]) <= tolerance * MathF.Max(1f, MathF.Abs(expected[i])), $"{i}: {got[i]}, expected {expected[i]}");
    }
}
