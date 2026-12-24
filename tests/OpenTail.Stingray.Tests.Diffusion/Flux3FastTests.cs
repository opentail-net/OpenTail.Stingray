using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Flux3Klein;
using OpenTail.Stingray.Diffusion.TextEncoders;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// FLUX.3 Klein with small made-up weights, named and valued as make_golden.py (Black Forest Labs' formulas): the velocity with and without
/// pictures to follow, the text states with filling rows, the noise levels, the template and sizes, and the device against the processor.
/// </summary>
public sealed class Flux3FastTests
{
    /// <summary>make_golden.py's weights(): a linear congruential generator started from the FNV-1a hash of the name; values in [-1/4, 1/4).</summary>
    internal static float[] Golden(string name, int count)
    {
        uint x = 2166136261u;
        foreach (byte b in Encoding.UTF8.GetBytes(name)) x = (x ^ b) * 16777619u;
        var values = new float[count];
        for (int i = 0; i < count; i++)
        {
            x = x * 1664525u + 1013904223u;
            values[i] = ((x >> 8) / 16777216f * 2 - 1) * 0.25f;
        }
        return values;
    }

    /// <summary>The golden script's "input.*" tensors: the same values times 4.</summary>
    internal static float[] Input(string name, int count) => Golden(name, count).Select(v => v * 4f).ToArray();

    /// <summary>
    /// Tensors by name, as a mapped file serves them: matrices through <see cref="TryGetRaw"/> as pinned arrays (so the text model can read
    /// rows), vectors through <see cref="ReadF32"/>. Each tensor holds the makers' values for its name, times <paramref name="times"/> and the scale.
    /// </summary>
    internal sealed class NamedWeights(float scale = 1f) : IWeightLoader
    {
        private readonly Dictionary<string, (float[] Values, int Rows, int Cols)> _tensors = new(StringComparer.Ordinal);

        /// <summary>A matrix [rows, cols], or a vector of <paramref name="rows"/> values when <paramref name="cols"/> is 0.</summary>
        public NamedWeights Add(string name, int rows, int cols = 0, float times = 1f)
        {
            int count = cols == 0 ? rows : rows * cols;
            var values = GC.AllocateArray<float>(count, pinned: true);
            var golden = Golden(name, count);
            for (int i = 0; i < count; i++) values[i] = golden[i] * times * scale;
            _tensors[name] = (values, rows, cols);
            return this;
        }

        /// <summary>A matrix or vector with the given values, in place of the makers' ones (not scaled).</summary>
        public NamedWeights Put(string name, int rows, int cols, float[] values)
        {
            var pinned = GC.AllocateArray<float>(values.Length, pinned: true);
            values.CopyTo(pinned, 0);
            _tensors[name] = (pinned, rows, cols);
            return this;
        }

        public bool Contains(string name) => _tensors.ContainsKey(name);

        public float[] ReadF32(string name) => (float[])_tensors[name].Values.Clone();

        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, DType.Float32, 0, 0);
            if (!_tensors.TryGetValue(name, out var tensor) || tensor.Cols == 0) return false;
            dataPtr = Marshal.UnsafeAddrOfPinnedArrayElement(tensor.Values, 0);
            byteLen = tensor.Values.Length * sizeof(float);
            (rows, cols) = (tensor.Rows, tensor.Cols);
            return true;
        }

        public void Dispose() { }
    }

    /// <summary>The transformer's tensors for these sizes, under the names make_golden.py gives them. The defaults are the golden script's.</summary>
    internal static NamedWeights Transformer(int hidden = 32, int heads = 2, int mlp = 40, int channels = 8, int text = 24, int early = 2, int single = 2,
        bool flowMap = true, float scale = 1f)
    {
        int headDim = hidden / heads;
        var w = new NamedWeights(scale);
        w.Add("emb_in.image.weight", hidden, channels).Add("emb_in.image_cond.weight", hidden, channels).Add("txt_in.weight", hidden, text);
        void Embed(string name) => w.Add(name + ".in_layer.weight", hidden, 256).Add(name + ".out_layer.weight", hidden, hidden);
        Embed("time_in");
        if (flowMap) Embed("ref_time_in");
        foreach (string stage in new[] { "early", "single" })
            foreach (string mode in new[] { "image", "image_cond", "txt" })
                w.Add($"{stage}_stream_modulations.{mode}.lin.weight", 3 * hidden, hidden);
        void Block(string p)
        {
            w.Add(p + ".q_proj.weight", hidden, hidden).Add(p + ".k_proj.weight", hidden, hidden).Add(p + ".v_proj.weight", hidden, hidden)
                .Add(p + ".attn_out.weight", hidden, hidden).Add(p + ".mlp_in.weight", 2 * mlp, hidden).Add(p + ".mlp_out.weight", hidden, mlp)
                .Add(p + ".norm.query_norm.scale", headDim).Add(p + ".norm.key_norm.scale", headDim);
        }
        for (int i = 0; i < early; i++)
        {
            Block($"content_mode_blocks.image.{i}");
            Block($"content_mode_blocks.image_cond.{i}");
            Block($"txt_mode_blocks.{i}");
        }
        for (int i = 0; i < single; i++) Block($"single_blocks.{i}");
        w.Add("final_layer.image.adaLN_modulation.1.weight", 2 * hidden, hidden).Add("final_layer.image.linear.weight", channels, hidden);
        return w;
    }

    /// <summary>A Qwen3 text model of <paramref name="layers"/> layers, hidden 16, two query heads of 8, one key-value head, MLP 24, vocabulary 32.</summary>
    private static NamedWeights TextModel(int layers)
    {
        var w = new NamedWeights().Add("model.embed_tokens.weight", 32, 16, times: 4f);
        for (int l = 0; l < layers; l++)
        {
            string p = $"model.layers.{l}.";
            w.Add(p + "input_layernorm.weight", 16, 0, 4f)
                .Add(p + "self_attn.q_proj.weight", 16, 16).Add(p + "self_attn.k_proj.weight", 8, 16).Add(p + "self_attn.v_proj.weight", 8, 16)
                .Add(p + "self_attn.o_proj.weight", 16, 16).Add(p + "self_attn.q_norm.weight", 8, 0, 4f).Add(p + "self_attn.k_norm.weight", 8, 0, 4f)
                .Add(p + "post_attention_layernorm.weight", 16, 0, 4f)
                .Add(p + "mlp.gate_proj.weight", 24, 16).Add(p + "mlp.up_proj.weight", 24, 16).Add(p + "mlp.down_proj.weight", 16, 24);
        }
        return w.Add("model.norm.weight", 16, 0, 4f);
    }

    private static string GoldenPath(string file)
    {
        string dir = Directory.GetCurrentDirectory();
        for (int i = 0; i < 8; i++)
        {
            string p = Path.Combine(dir, "tests", "OpenTail.Stingray.Tests.Diffusion", "TestData", "Flux3Golden", file);
            if (File.Exists(p)) return p;
            var parent = Directory.GetParent(dir);
            if (parent is null) break;
            dir = parent.FullName;
        }
        throw new FileNotFoundException($"The FLUX.3 golden file {file} was not found above the working folder.", file);
    }

    private static JsonDocument ReadGolden(string file) => JsonDocument.Parse(File.ReadAllText(GoldenPath(file)));

    private static float[] Floats(JsonDocument doc, string key) =>
        doc.RootElement.GetProperty(key).EnumerateArray().Select(e => (float)e.GetDouble()).ToArray();

    internal static float Difference(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        float worst = 0;
        for (int i = 0; i < expected.Length; i++) worst = MathF.Max(worst, MathF.Abs(expected[i] - actual[i]));
        return worst;
    }

    /// <summary>Checks against an expected array within 1e-4 of its largest value, and prints the difference.</summary>
    private static void AssertClose(float[] expected, float[] actual, string what)
    {
        float size = expected.Max(MathF.Abs), difference = Difference(expected, actual);
        Console.WriteLine($"[Flux3] {what}: largest difference {difference:E3} at largest value {size:G6} (relative {difference / size:E2})");
        Assert.True(difference <= 1e-4f * size, $"{what}: difference {difference} is more than 1e-4 of {size}");
    }

    [Fact]
    public void Velocity_MatchesTheMakersScript_WithoutAndWithPicturesToFollow()
    {
        using var golden = ReadGolden("transformer.json");
        using var model = new Flux3KleinModel(Transformer());
        Assert.True(model.Params.FlowMap);
        var text = model.ProjectText(Input("input.text", 5 * 24));
        var image = Input("input.image", 12 * 8);

        var before = (float[])text.Clone();
        AssertClose(Floats(golden, "velocity"), model.Forward(image, 3, 4, 0.75f, 0.5f, text), "velocity");
        Assert.Equal(before, text);   // a picture gives the same projected prompt to every step

        var pictures = new[]
        {
            new Flux3KleinReference(Input("input.ref0", 6 * 8), 2, 3),
            new Flux3KleinReference(Input("input.ref1", 6 * 8), 3, 2),
        };
        AssertClose(Floats(golden, "velocityTwoReferences"), model.Forward(image, 3, 4, 0.75f, 0.5f, text, pictures), "velocityTwoReferences");
    }

    [Fact]
    public void FromWeights_FindsTheSizes()
    {
        var p = Flux3KleinParams.FromWeights(Transformer());
        Assert.Equal(32, p.HiddenSize);
        Assert.Equal(2, p.NumHeads);
        Assert.Equal(16, p.HeadDim);
        Assert.Equal(40, p.MlpHidden);
        Assert.Equal(8, p.Channels);
        Assert.Equal(24, p.TextDim);
        Assert.Equal(2, p.EarlyBlocks);
        Assert.Equal(2, p.SingleBlocks);
        Assert.True(p.FlowMap);
        Assert.Equal(new[] { 4, 4, 4, 4 }, p.AxesDim);
        Assert.False(Flux3KleinParams.FromWeights(Transformer(flowMap: false)).FlowMap);
        Assert.Throws<InvalidDataException>(() => Flux3KleinParams.FromWeights(new NamedWeights()));
    }

    [Fact]
    public void WithoutTheFlowMap_TheModelLoadsAndIgnoresTheNextLevel()
    {
        using var model = new Flux3KleinModel(Transformer(flowMap: false));
        Assert.False(model.Params.FlowMap);
        var text = model.ProjectText(Input("input.text", 5 * 24));
        var image = Input("input.image", 12 * 8);
        Assert.Equal(model.Forward(image, 3, 4, 0.75f, 0.5f, text), model.Forward(image, 3, 4, 0.75f, 0.9f, text));
    }

    [Fact]
    public void Levels_MatchTheMakersSchedule()
    {
        using var golden = ReadGolden("transformer.json");
        float[] want = Floats(golden, "schedule16"), got = Flux3KleinPipeline.Levels(16);
        Assert.Equal(want.Length, got.Length);
        Assert.Equal(0f, got[^1]);
        for (int i = 0; i < want.Length; i++)
            Assert.True(MathF.Abs(got[i] - want[i]) <= 1e-6f * MathF.Max(1f, MathF.Abs(want[i])), $"level {i} is {got[i]}, expected {want[i]}");
    }

    [Fact]
    public void Template_AndPictureSizes()
    {
        Assert.Equal("<|im_start|>user\nA cat<|im_end|>\n<|im_start|>assistant\n", Flux3KleinTextConditioning.Render("A cat"));
        Assert.Null(Flux3KleinPipeline.SizeError(512, 512));
        Assert.Null(Flux3KleinPipeline.SizeError(64, 4096));
        Assert.NotNull(Flux3KleinPipeline.SizeError(500, 512));
        Assert.NotNull(Flux3KleinPipeline.SizeError(32, 32));
        Assert.NotNull(Flux3KleinPipeline.SizeError(8192, 512));
    }

    [Fact]
    public void Qwen3HiddenStates_MatchTheMakersStates_WithFillingRows()
    {
        using var golden = ReadGolden("text.json");
        using var states = new Qwen3HiddenStates(TextModel(4), 5_000_000f);
        Assert.Equal((2, 1, 16, 8), (states.QueryHeads, states.KvHeads, states.Hidden, states.HeadDim));
        int[] ids = golden.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int real = golden.RootElement.GetProperty("real").GetInt32();

        // The real tokens, then five filling rows at position 1 with token 30.
        var got = states.Run(ids[..real], ids.Length - real, 30, 1, new[] { 1, 2, 3 }, out _);
        AssertClose(Floats(golden, "after1"), got[0], "after1");
        AssertClose(Floats(golden, "after2"), got[1], "after2");
        AssertClose(Floats(golden, "after3"), got[2], "after3");
    }

    [Fact]
    public void Fill_RepeatsOneFillingRow_AndRoundsToEighty()
    {
        int[] taps = Flux3KleinTextConditioning.TapLayers.ToArray();
        using var states = new Qwen3HiddenStates(TextModel(32), 5_000_000f);
        foreach (int count in new[] { 79, 80, 81 })
        {
            int[] ids = Enumerable.Range(0, count).Select(i => i % 31 + 1).ToArray();
            var text = Flux3KleinTextConditioning.Fill(states, ids, 30);
            int rows = (count + 79) / 80 * 80, width = taps.Length * states.Hidden;
            Assert.Equal(rows, text.Rows);
            Assert.Equal(width, text.Width);
            Assert.Equal(rows * width, text.States.Length);

            // The real rows are what the layers give with no filling row at all (a different row count, so a rounding tolerance).
            var real = states.Run(ids, 0, 30, null, taps, out _);
            for (int j = 0; j < taps.Length; j++)
            {
                var want = new float[count * states.Hidden];
                for (int t = 0; t < count; t++)
                    real[j].AsSpan(t * states.Hidden, states.Hidden).CopyTo(want.AsSpan(t * states.Hidden));
                var got = new float[count * states.Hidden];
                for (int t = 0; t < count; t++)
                    text.States.AsSpan(t * width + j * states.Hidden, states.Hidden).CopyTo(got.AsSpan(t * states.Hidden));
                Assert.True(Difference(want, got) <= 1e-5f * MathF.Max(1f, want.Max(MathF.Abs)), $"layer tap {j}: real rows differ");
            }

            // Every filling row is the first one.
            for (int t = count; t < rows; t++)
                Assert.Equal(text.States.AsSpan(count * width, width).ToArray(), text.States.AsSpan(t * width, width).ToArray());
        }
    }

    [Fact]
    public void BlocksOnTheDevice_GiveTheProcessorsVelocity()
    {
        VulkanBackend device;
        try { device = new VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var _ = device;
        var weights = Transformer(hidden: 512, heads: 4, mlp: 768, channels: 8, text: 32, early: 2, single: 2, scale: 0.05f);
        using var here = new Flux3KleinModel(weights);
        using var there = new Flux3KleinModel(weights, device: device);
        Assert.True(there.RunsOnDevice);

        // Two prompt lengths and shapes; with and without pictures to follow, so the working buffers are made anew as the rows change.
        var pictures = new[] { new Flux3KleinReference(Input("input.ref0", 6 * 8), 2, 3), new Flux3KleinReference(Input("input.ref1", 6 * 8), 3, 2) };
        var cases = new (int Tokens, int H, int W, IReadOnlyList<Flux3KleinReference>? Refs)[]
        {
            (5, 4, 12, null), (80, 4, 12, pictures), (5, 6, 8, pictures), (80, 6, 8, null),
        };
        foreach (var (tokens, h, w, refs) in cases)
        {
            var latent = Input("input.image", h * w * 8);
            var text = here.ProjectText(Input("input.text", tokens * 32));
            var expected = here.Forward(latent, h, w, 0.6f, 0.4f, text, refs);
            var actual = there.Forward(latent, h, w, 0.6f, 0.4f, text, refs);
            float size = expected.Max(MathF.Abs), difference = Difference(expected, actual);
            Console.WriteLine($"[Flux3] device {tokens} text rows, {h}x{w}, refs {refs?.Count ?? 0}: difference {difference:E3} at largest value {size:G6}");
            Assert.True(difference < 2e-3f * size, $"difference {difference} at size {size}");
        }
    }
}
