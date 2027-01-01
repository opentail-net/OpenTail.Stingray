using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Flux3Klein;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// The FLUX.3 Klein turbo add-on with small made-up pairs (the golden sizes of <see cref="Flux3FastTests"/>): the pairs added on the processor
/// against the same sums held up front, the device against the processor, the grid's levels and the fused last layer, and the refusals.
/// </summary>
public sealed class Flux3TurboTests
{
    private const int Hidden = 32, Heads = 2, Mlp = 40, Channels = 8, Text = 24, Rank = Flux3KleinTurbo.Rank, Grid = Flux3KleinTurbo.Grid;

    private static Flux3KleinParams Sizes(int hidden = Hidden, int heads = Heads, int mlp = Mlp, int channels = Channels, int text = Text) => new()
    {
        HiddenSize = hidden, NumHeads = heads, MlpHidden = mlp, Channels = channels, TextDim = text, EarlyBlocks = 2, SingleBlocks = 2,
    };

    internal static byte[] Bytes(float[] values)
    {
        var bytes = new byte[values.Length * sizeof(float)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    /// <summary>Writes a safetensors file with the given tensors, all of one type, and, if given, a pdd_config in its metadata. Returns its path.</summary>
    internal static string WriteSafetensors(string? pddConfig, IEnumerable<(string Name, int[] Shape, byte[] Bytes)> tensors, string type = "F32")
    {
        var data = new MemoryStream();
        var entries = new List<string>();
        foreach (var (name, shape, bytes) in tensors)
        {
            long start = data.Position;
            data.Write(bytes);
            entries.Add($"\"{name}\":{{\"dtype\":\"{type}\",\"shape\":[{string.Join(",", shape)}],\"data_offsets\":[{start},{data.Position}]}}");
        }
        var parts = new List<string>();
        // The config is plain text with quotes: escape the two characters that need it.
        if (pddConfig is not null) parts.Add($"\"__metadata__\":{{\"pdd_config\":\"{pddConfig.Replace("\\", "\\\\").Replace("\"", "\\\"")}\"}}");
        parts.AddRange(entries);
        byte[] header = Encoding.UTF8.GetBytes("{" + string.Join(",", parts) + "}");

        string path = Path.Combine(Path.GetTempPath(), $"stingray_test_{Guid.NewGuid():N}.safetensors");
        using var file = File.Create(path);
        Span<byte> length = stackalloc byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(length, (ulong)header.Length);
        file.Write(length);
        file.Write(header);
        data.Position = 0;
        data.CopyTo(file);
        return path;
    }

    /// <summary>
    /// Writes an add-on for these matrices: each one's pair with the golden values under its own names, scaled by <paramref name="scale"/>, the
    /// grid of sigmas (uniform by default), and a head bank of the given channels and hidden size.
    /// </summary>
    private static string WriteAddOn(IEnumerable<(string Name, int Rows, int Cols)> matrices, float scale = 1f, float[]? sigmas = null,
        int channels = Channels, int hidden = Hidden)
    {
        var tensors = new List<(string Name, int[] Shape, byte[] Bytes)>();
        foreach (var (name, rows, cols) in matrices)
        {
            string stem = "diffusion_model." + name[..^".weight".Length];
            tensors.Add((stem + ".lora_A.weight", new[] { Rank, cols }, Bytes(Golden("turbo.A." + name, Rank * cols).Select(v => v * scale).ToArray())));
            tensors.Add((stem + ".lora_B.weight", new[] { rows, Rank }, Bytes(Golden("turbo.B." + name, rows * Rank).Select(v => v * scale).ToArray())));
            tensors.Add((stem + ".alpha", Array.Empty<int>(), Bytes(new[] { (float)Rank })));
        }
        tensors.Add(("pdd.heads", new[] { Grid, channels, hidden }, Bytes(Golden("pdd.heads", Grid * channels * hidden))));
        sigmas ??= Enumerable.Range(0, Grid + 1).Select(i => 1f - i / (float)Grid).ToArray();
        string config = "{\"trajectory_steps\":128,\"L_min\":16,\"L_max\":32,\"lora_rank\":128,\"lora_alpha\":128,\"sigmas\":["
            + string.Join(",", sigmas.Select(s => s.ToString("R", CultureInfo.InvariantCulture))) + "]}";
        return WriteSafetensors(config, tensors);
    }

    private static float[] Golden(string name, int count) => Flux3FastTests.Golden(name, count);

    /// <summary>The matrix W + B A for a pair of the add-on, as the golden values give them, so that one model can hold the sum up front.</summary>
    private static float[] Summed(string name, int rows, int cols)
    {
        float[] w = Golden(name, rows * cols), a = Golden("turbo.A." + name, Rank * cols), b = Golden("turbo.B." + name, rows * Rank);
        var sum = new float[rows * cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
            {
                float change = 0;
                for (int k = 0; k < Rank; k++) change += b[r * Rank + k] * a[k * cols + c];
                sum[r * cols + c] = w[r * cols + c] + change;
            }
        return sum;
    }

    [Fact]
    public void Processor_AddingThePairs_EqualsTheSumsHeldUpFront()
    {
        var p = Sizes();
        string file = WriteAddOn(Flux3KleinModel.TurboMatrices(p));
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            using var withPairs = new Flux3KleinModel(Flux3FastTests.Transformer(), turbo: turbo);
            var summed = Flux3FastTests.Transformer();
            foreach (var (name, rows, cols) in Flux3KleinModel.TurboMatrices(p)) summed.Put(name, rows, cols, Summed(name, rows, cols));
            using var upFront = new Flux3KleinModel(summed);
            using var plain = new Flux3KleinModel(Flux3FastTests.Transformer());

            var image = Flux3FastTests.Input("input.image", 12 * Channels);
            var pictures = new[]
            {
                new Flux3KleinReference(Flux3FastTests.Input("input.ref0", 6 * Channels), 2, 3),
                new Flux3KleinReference(Flux3FastTests.Input("input.ref1", 6 * Channels), 3, 2),
            };
            var text = Flux3FastTests.Input("input.text", 5 * Text);
            float[] added = withPairs.Forward(image, 3, 4, 0.75f, 0.5f, withPairs.ProjectText(text), pictures);
            float[] expected = upFront.Forward(image, 3, 4, 0.75f, 0.5f, upFront.ProjectText(text), pictures);
            float[] without = plain.Forward(image, 3, 4, 0.75f, 0.5f, plain.ProjectText(text), pictures);

            // The pairs must change the picture at all, or the comparison proves nothing.
            float size = expected.Max(MathF.Abs);
            Assert.True(Flux3FastTests.Difference(without, added) > 1e-3f * size, "the add-on did not change the velocity");
            float difference = Flux3FastTests.Difference(expected, added);
            Console.WriteLine($"[Flux3Turbo] processor sum: largest difference {difference:E3} at largest value {size:G6}");
            Assert.True(difference <= 1e-4f * size, $"difference {difference} is more than 1e-4 of {size}");
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void Forward_TwoCallsWithTheAddOn_GiveTheSameVelocity()
    {
        string file = WriteAddOn(Flux3KleinModel.TurboMatrices(Sizes()));
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            using var model = new Flux3KleinModel(Flux3FastTests.Transformer(), turbo: turbo);
            var image = Flux3FastTests.Input("input.image", 12 * Channels);
            var text = model.ProjectText(Flux3FastTests.Input("input.text", 5 * Text));
            var first = model.Forward(image, 3, 4, 0.75f, 0.5f, text);
            Assert.Equal(first, model.Forward(image, 3, 4, 0.75f, 0.5f, text));
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void Levels_AndJumps_FollowTheGrid()
    {
        string file = WriteAddOn(Flux3KleinModel.TurboMatrices(Sizes()));
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            Assert.Equal(new[] { 0, 16, 32, 48, 64, 80, 96, 112, 128 }, Flux3KleinTurbo.Jumps(8));
            Assert.Equal(new[] { 0, 32, 64, 96, 128 }, Flux3KleinTurbo.Jumps(4));

            float[] eight = turbo.Levels(8);
            Assert.Equal(9, eight.Length);
            for (int k = 0; k < 8; k++) Assert.Equal(1.0 - k * 16.0 / Grid, eight[k], 6);
            Assert.Equal(0.875, eight[1], 6);
            Assert.Equal(0.125, eight[7], 6);
            Assert.Equal(0f, eight[8]);

            float[] four = turbo.Levels(4);
            Assert.Equal(new[] { 1f, 0.75f, 0.5f, 0.25f, 0f }, four);
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void LastLayer_OnAUniformGrid_IsTheMeanOfItsFineStepsHeads()
    {
        string file = WriteAddOn(Flux3KleinModel.TurboMatrices(Sizes()));
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            int size = Channels * Hidden;
            float[] heads = Golden("pdd.heads", Grid * size);

            // Eight steps: step 0 covers fine steps 0 to 15, each with an equal share, 1/16.
            float[] first = turbo.LastLayer(8, 0);
            Assert.Equal(size, first.Length);
            for (int j = 0; j < size; j++)
            {
                float mean = 0;
                for (int i = 0; i < 16; i++) mean += heads[i * size + j] / 16f;
                Assert.True(MathF.Abs(first[j] - mean) <= 1e-6f, $"value {j} is {first[j]}, expected {mean}");
            }

            // Four steps: the last step covers fine steps 96 to 127; its end is the grid's 0, from the missing or zero last sigma.
            float[] last = turbo.LastLayer(4, 3);
            for (int j = 0; j < size; j++)
            {
                float mean = 0;
                for (int i = 96; i < 128; i++) mean += heads[i * size + j] / 32f;
                Assert.True(MathF.Abs(last[j] - mean) <= 1e-6f, $"value {j} is {last[j]}, expected {mean}");
            }
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void LastLayerArgument_ReplacesTheLinearLayer()
    {
        float[] fused = Golden("fused.last", Channels * Hidden);
        using var replaced = new Flux3KleinModel(Flux3FastTests.Transformer().Put("final_layer.image.linear.weight", Channels, Hidden, fused));
        using var plain = new Flux3KleinModel(Flux3FastTests.Transformer());
        var image = Flux3FastTests.Input("input.image", 12 * Channels);
        var text = plain.ProjectText(Flux3FastTests.Input("input.text", 5 * Text));
        float[] direct = replaced.Forward(image, 3, 4, 0.75f, 0.5f, text);
        float[] argument = plain.Forward(image, 3, 4, 0.75f, 0.5f, text, lastLayer: fused);
        float size = direct.Max(MathF.Abs), difference = Flux3FastTests.Difference(direct, argument);
        Assert.True(difference <= 1e-5f * size, $"difference {difference} at size {size}");
    }

    [Fact]
    public void AddOn_WithAMissingPair_IsRefusedAndNamesIt()
    {
        var matrices = Flux3KleinModel.TurboMatrices(Sizes()).Where(m => m.Name != "single_blocks.1.q_proj.weight").ToList();
        string file = WriteAddOn(matrices);
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            var error = Assert.Throws<InvalidDataException>(() => new Flux3KleinModel(Flux3FastTests.Transformer(), turbo: turbo));
            Assert.Contains("single_blocks.1.q_proj.weight", error.Message);
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void AddOn_ForAMatrixTheModelLacks_IsRefusedAndNamesIt()
    {
        var matrices = Flux3KleinModel.TurboMatrices(Sizes()).Append(("bogus.weight", 4, 4)).ToList();
        string file = WriteAddOn(matrices);
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            var error = Assert.Throws<InvalidDataException>(() => new Flux3KleinModel(Flux3FastTests.Transformer(), turbo: turbo));
            Assert.Contains("bogus.weight", error.Message);
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void AddOn_WithAWrongSize_IsRefusedAndNamesIt()
    {
        var matrices = Flux3KleinModel.TurboMatrices(Sizes())
            .Select(m => m.Name == "content_mode_blocks.image.0.q_proj.weight" ? (m.Name, m.Rows, m.Cols + 1) : (m.Name, m.Rows, m.Cols))
            .ToList();
        string file = WriteAddOn(matrices);
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            var error = Assert.Throws<InvalidDataException>(() => new Flux3KleinModel(Flux3FastTests.Transformer(), turbo: turbo));
            Assert.Contains("content_mode_blocks.image.0.q_proj.weight", error.Message);
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void AddOnForAnotherModel_IsRefused()
    {
        string file = WriteAddOn(Flux3KleinModel.TurboMatrices(Sizes()));
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            Assert.Throws<InvalidDataException>(() => new Flux3KleinModel(Flux3FastTests.Transformer(64, 4, 80), turbo: turbo));
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void Open_RefusesAFileWithoutTheAddOnsConfig()
    {
        var tensors = new (string Name, int[] Shape, byte[] Bytes)[]
        {
            ("pdd.heads", new[] { Grid, Channels, Hidden }, Bytes(Golden("pdd.heads", Grid * Channels * Hidden))),
        };
        string file = WriteSafetensors(null, tensors);
        try
        {
            var error = Assert.Throws<InvalidDataException>(() => Flux3KleinTurbo.Open(file));
            Assert.Contains("pdd_config", error.Message);
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void OtherStepCounts_AndTheQuickModel_AreRefused()
    {
        Assert.Throws<ArgumentException>(() => Flux3KleinTurbo.Jumps(16));
        Assert.Throws<ArgumentException>(() => Flux3KleinTurbo.Jumps(2));
        string file = WriteAddOn(Flux3KleinModel.TurboMatrices(Sizes()));
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            Assert.Throws<ArgumentException>(() => turbo.Levels(16));
        }
        finally
        {
            File.Delete(file);
        }
        Assert.NotNull(Flux3KleinPipeline.TurboError(quick: false, steps: 16));
        Assert.NotNull(Flux3KleinPipeline.TurboError(quick: true, steps: 8));
        Assert.Null(Flux3KleinPipeline.TurboError(quick: false, steps: 8));
        Assert.Null(Flux3KleinPipeline.TurboError(quick: false, steps: 4));
    }

    /// <summary>The real add-on against the real slow model: every name and size matches. Reads headers only; skipped when the files are absent.</summary>
    [Fact]
    public void RealFiles_NamesAndSizesMatchTheSlowModel()
    {
        const string folder = @"F:\_models\diffusion\flux3-klein";
        string turboPath = Path.Combine(folder, "Flux-3-Klein-turbo-pdd-4_8-steps-comfy.safetensors");
        string slowPath = Path.Combine(folder, "flux-3-image-klein-base-Q4_K_M.gguf");
        if (!File.Exists(turboPath) || !File.Exists(slowPath)) Assert.Skip("the FLUX.3 Klein turbo and slow model files are not on this machine");

        using var turbo = Flux3KleinTurbo.Open(turboPath);
        using var weights = GgufWeightLoader.Open(slowPath);
        var p = Flux3KleinParams.FromWeights(weights);
        Assert.Equal((5, 28), (p.EarlyBlocks, p.SingleBlocks));
        turbo.Check(Flux3KleinModel.TurboMatrices(p));
        Assert.Equal(9, turbo.Levels(8).Length);
    }

    [Fact]
    public void BlocksOnTheDevice_WithTheAddOn_GiveTheProcessorsVelocity()
    {
        VulkanBackend device;
        try { device = new VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var _ = device;

        var p = Sizes(hidden: 512, heads: 4, mlp: 768, channels: 8, text: 32);
        string file = WriteAddOn(Flux3KleinModel.TurboMatrices(p), scale: 0.05f, channels: 8, hidden: 512);
        try
        {
            using var turbo = Flux3KleinTurbo.Open(file);
            var weights = Flux3FastTests.Transformer(hidden: 512, heads: 4, mlp: 768, channels: 8, text: 32, early: 2, single: 2, scale: 0.05f);
            using var here = new Flux3KleinModel(weights, turbo: turbo);
            using var there = new Flux3KleinModel(weights, device: device, turbo: turbo);
            Assert.True(there.RunsOnDevice);

            var pictures = new[]
            {
                new Flux3KleinReference(Flux3FastTests.Input("input.ref0", 6 * 8), 2, 3),
                new Flux3KleinReference(Flux3FastTests.Input("input.ref1", 6 * 8), 3, 2),
            };
            var cases = new (int Tokens, int H, int W, IReadOnlyList<Flux3KleinReference>? Refs)[]
            {
                (5, 4, 12, null), (80, 4, 12, pictures), (5, 6, 8, pictures), (80, 6, 8, null),
            };
            foreach (var (tokens, h, w, refs) in cases)
            {
                var latent = Flux3FastTests.Input("input.image", h * w * 8);
                var text = here.ProjectText(Flux3FastTests.Input("input.text", tokens * 32));
                var expected = here.Forward(latent, h, w, 0.6f, 0.4f, text, refs);
                var actual = there.Forward(latent, h, w, 0.6f, 0.4f, text, refs);
                float size = expected.Max(MathF.Abs), difference = Flux3FastTests.Difference(expected, actual);
                Console.WriteLine($"[Flux3Turbo] device {tokens} text rows, {h}x{w}, refs {refs?.Count ?? 0}: difference {difference:E3} at largest value {size:G6}");
                Assert.True(difference < 2e-3f * size, $"difference {difference} at size {size}");
            }
        }
        finally
        {
            File.Delete(file);
        }
    }
}
