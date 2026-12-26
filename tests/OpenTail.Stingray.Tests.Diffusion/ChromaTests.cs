using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Chroma;
using OpenTail.Stingray.Vulkan;
using Xunit;
using NamedWeights = OpenTail.Stingray.Tests.Diffusion.Flux3FastTests.NamedWeights;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Chroma1 and Radiance with small made-up weights: the settings table, text, noise levels, places, the pixel head, and the graphics device against the processor.</summary>
public sealed class ChromaTests
{
    private const int Text = 4096;

    private static float[] Values(string name, int count, float times = 1f) => [.. Flux3FastTests.Input(name, count).Select(v => v * times)];

    /// <summary>A transformer of two double and three single blocks, so that no two counts are the same.</summary>
    private static NamedWeights Weights(int d = 256, bool radiance = false, bool table = true, params string[] markers)
    {
        var w = new NamedWeights(0.05f);
        void Affine(string name, int outputs, int inputs) => w.Add(name + ".weight", outputs, inputs).Add(name + ".bias", outputs);
        void Norm(string name)
        {
            foreach (string part in new[] { "query_norm", "key_norm" }) w.Add($"{name}.norm.{part}.scale", 128, times: 20f);
        }
        Affine("txt_in", d, Text);
        for (int i = 0; i < 2; i++)
            foreach (string side in new[] { "img", "txt" })
            {
                string block = $"double_blocks.{i}.{side}_";
                Affine(block + "attn.qkv", 3 * d, d);
                Norm(block + "attn");
                Affine(block + "attn.proj", d, d);
                Affine(block + "mlp.0", 4 * d, d);
                Affine(block + "mlp.2", d, 4 * d);
            }
        for (int i = 0; i < 3; i++)
        {
            Affine($"single_blocks.{i}.linear1", 7 * d, d);
            Affine($"single_blocks.{i}.linear2", d, 5 * d);
            Norm($"single_blocks.{i}");
        }
        if (radiance)
        {
            Affine("img_in_patch", d, 768);
            Affine("nerf_image_embedder.embedder.0", 64, 67);
            for (int i = 0; i < 4; i++)
            {
                Affine($"nerf_blocks.{i}.param_generator", 3 * 64 * 256, d);
                w.Add($"nerf_blocks.{i}.norm.scale", 64, times: 20f);
            }
            w.Add("nerf_final_layer_conv.norm.scale", 64, times: 20f).Add("nerf_final_layer_conv.conv.weight", 3 * 64 * 9).Add("nerf_final_layer_conv.conv.bias", 3);
        }
        else
        {
            Affine("img_in", d, 64);
            Affine("final_layer.linear", 64, d);
        }
        if (table)
        {
            const int inner = 96;
            Affine("distilled_guidance_layer.in_proj", inner, 64);
            for (int i = 0; i < 5; i++)
            {
                Affine($"distilled_guidance_layer.layers.{i}.in_layer", inner, inner);
                Affine($"distilled_guidance_layer.layers.{i}.out_layer", inner, inner);
                w.Add($"distilled_guidance_layer.norms.{i}.scale", inner, times: 20f);
            }
            Affine("distilled_guidance_layer.out_proj", d, inner);
        }
        foreach (string marker in markers) w.Put(marker, 0, 0, []);
        return w;
    }

    private static readonly FluxParams Small = new() { HiddenSize = 256, NumHeads = 2, DoubleBlocks = 2, SingleBlocks = 3 };

    [Fact]
    public void TheTable_HasARowForEverySetting_InTheMakersOrder()
    {
        var full = new FluxParams();
        Assert.Equal(344, full.ModulationRows);
        Assert.Equal((0, 111), (full.SingleModulation(0), full.SingleModulation(37)));
        Assert.Equal((114, 222), (full.PictureModulation(0), full.PictureModulation(18)));
        Assert.Equal((228, 336), (full.TextModulation(0), full.TextModulation(18)));
        Assert.Equal(342, full.FinalModulation);

        // The level, then a guidance of nought, then the row's own number; cosines before sines.
        var input = ChromaModulationTable.Input(0.25f, 3);
        Assert.Equal(3 * 64, input.Length);
        for (int row = 0; row < 3; row++)
        {
            Assert.Equal(MathF.Cos(250f), input[row * 64], 5);
            Assert.Equal(MathF.Sin(250f), input[row * 64 + 8], 5);
            Assert.Equal(MathF.Cos(250f * MathF.Pow(10000f, -3f / 8f)), input[row * 64 + 3], 5);
            Assert.Equal((1f, 0f), (input[row * 64 + 16], input[row * 64 + 24]));
            Assert.Equal(MathF.Cos(1000f * row), input[row * 64 + 32], 5);
            Assert.Equal(MathF.Sin(1000f * row * MathF.Pow(10000f, -5f / 16f)), input[row * 64 + 48 + 5], 4);
        }
    }

    /// <summary>FLUX.1 whose own modulation layers give the table's rows, whatever they read, must draw what Chroma does with that table.</summary>
    [Fact]
    public void TheBlocks_TakeTheTablesRows_WhereFluxHasLayers()
    {
        const int d = 256;
        var p = Small with { HasModulationTable = true };
        Assert.Equal(3 * 3 + 2 * 6 + 2 * 6 + 2, p.ModulationRows);
        var table = Values("test.table", p.ModulationRows * d, 0.3f);
        var layers = Weights(table: false);
        int row = 0;
        void Layer(string name, int count)
        {
            layers.Put(name + ".weight", count * d, d, new float[count * d * d]).Put(name + ".bias", count * d, 0, table[(row * d)..((row + count) * d)]);
            row += count;
        }
        for (int i = 0; i < 3; i++) Layer($"single_blocks.{i}.modulation.lin", 3);
        for (int i = 0; i < 2; i++) Layer($"double_blocks.{i}.img_mod.lin", 6);
        for (int i = 0; i < 2; i++) Layer($"double_blocks.{i}.txt_mod.lin", 6);
        Layer("final_layer.adaLN_modulation.1", 2);
        Assert.Equal(p.ModulationRows, row);

        float[] picture = Values("test.picture", 6 * 64), text = Values("test.text", 5 * Text);
        int[] places = [.. new int[2 * 5], .. Flux2DRoPE.ImagePatchIds(2, 3)];
        var rope = Flux2DRoPE.BuildFreqs(places, 11, 128);
        using var flux = new FluxDiT(layers, Small, null);
        using var chroma = new FluxDiT(Weights(), p, null);
        float[] expected = flux.Forward(picture, text, rope, Values("test.vector", d)), actual = chroma.Forward(picture, text, rope, table);
        Assert.True(expected.Max(MathF.Abs) > 1e-3f);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void ThePrompt_KeepsItsEndMark_AndGetsOneRowOfPadding()
    {
        Assert.Equal([5, 6, 1, 0], ChromaPipeline.WithPadding([5, 6, 1], out int words, out int dropped));
        Assert.Equal((3, 0), (words, dropped));

        Assert.Equal(512, ChromaPipeline.WithPadding([.. Enumerable.Repeat(7, 510), 1], out words, out dropped).Length);
        Assert.Equal((511, 0), (words, dropped));

        int[] longest = ChromaPipeline.WithPadding([.. Enumerable.Repeat(7, 600), 1], out words, out dropped);
        Assert.Equal((512, 512, 89, 1), (longest.Length, words, dropped, longest[^1]));
    }

    [Fact]
    public void WordsAreNumbered_OnlyInFilesThatSaySo()
    {
        // The first axis turns pairs 0 to 7, by place / 10000^(i / 8).
        var (cos, sin) = Flux2DRoPE.BuildFreqs([0, 0, 0, 0, 0, 0, 2, 3], 4, 128, first: [0, 1, 2]);
        for (int row = 0; row < 3; row++)
            for (int i = 0; i < 64; i++)
            {
                double angle = i < 8 ? row * Math.Pow(10000, -i / 8.0) : 0;
                Assert.Equal(Math.Cos(angle), cos[row * 64 + i], 1e-6);
                Assert.Equal(Math.Sin(angle), sin[row * 64 + i], 1e-6);
            }
        Assert.Equal(Enumerable.Repeat(1f, 8), cos[(3 * 64)..(3 * 64 + 8)]);   // the picture stays at 0
        var plain = Flux2DRoPE.BuildFreqs([0, 0, 0, 0, 0, 0, 2, 3], 4, 128);
        Assert.Equal(plain.cos[(3 * 64)..], cos[(3 * 64)..]);

        float[] Drawn(params string[] markers)
        {
            using var model = new ChromaModel(Weights(radiance: true, markers: markers));
            model.Prepare(16, 32, Values("test.text", 4 * Text));
            return model.Forward(Values("test.pixels", 3 * 16 * 32), 0.5f);
        }
        Assert.NotEqual(Drawn(), Drawn("__sequential__"));
        Assert.Throws<NotSupportedException>(() => Drawn("__32x32__"));
    }

    [Fact]
    public void BetaLevels_AreTheDistributionsQuantiles()
    {
        // Where the quantiles have a formula: sin^2(pi u / 2) for 1/2 and 1/2, u itself for 1 and 1, the square root for 2 and 1.
        for (double u = 0.05; u < 1; u += 0.05)
        {
            Assert.Equal(Math.Pow(Math.Sin(Math.PI * u / 2), 2), BetaDistribution.Quantile(u, 0.5, 0.5), 10);
            Assert.Equal(u, BetaDistribution.Quantile(u, 1, 1), 10);
            Assert.Equal(Math.Sqrt(u), BetaDistribution.Quantile(u, 2, 1), 10);
            Assert.Equal(1 - BetaDistribution.Quantile(u, 0.6, 0.6), BetaDistribution.Quantile(1 - u, 0.6, 0.6), 10);
        }
        Assert.Equal((0.0, 1.0), (BetaDistribution.Quantile(0, 0.6, 0.6), BetaDistribution.Quantile(1, 0.6, 0.6)));

        float[] levels = EulerFlowScheduler.Beta(26).Timesteps.ToArray();
        Assert.Equal((26, 1f), (levels.Length, levels[0]));
        Assert.All(levels.Zip(levels[1..]), pair => Assert.True(pair.First > pair.Second));
        Assert.All(levels, level => Assert.Equal(MathF.Round(level * 1000), level * 1000, 3));
        Assert.InRange(levels[13], 0.499f, 0.502f);   // half way, by symmetry
        Assert.True(EulerFlowScheduler.Beta(400, 0.4, 0.4).NumSteps < 400);   // levels that would come twice
        Assert.Equal([1f], EulerFlowScheduler.Beta(1).Timesteps.ToArray());
    }

    /// <summary>Against the numbers that the makers' own lines (<c>euler_cfg</c> in <c>src/models/radiance.py</c>, 2026-12-26) give in PyTorch.</summary>
    [Fact]
    public void RadianceLevels_AreTheMakers()
    {
        Assert.Equal([1f, 0.850351f, 0.730674f, 0.564188f], ChromaPipeline.RadianceLevels(4).Timesteps.ToArray(), (a, b) => MathF.Abs(a - b) < 1e-5f);
        float[] levels = ChromaPipeline.RadianceLevels(28).Timesteps.ToArray();
        Assert.Equal(28, levels.Length);
        foreach (var (step, level) in new[] { (1, 0.957826f), (2, 0.935553f), (14, 0.730674f), (26, 0.335663f), (27, 0.243579f) })
            Assert.Equal(level, levels[step], 1e-5f);
        Assert.Equal([1f], ChromaPipeline.RadianceLevels(1).Timesteps.ToArray());
    }

    [Fact]
    public void Heun_TakesTheMeanOfBothEnds_AndOnePassForTheLastStep()
    {
        List<float> asked = [];
        float[] end = EulerFlowScheduler.FromLevels([1f, 0.6f, 0.1f, 0f]).Denoise([2f], (x, level) =>
        {
            asked.Add(level);
            return [3f * level * level + x[0]];
        }, steps: FlowSteps.Heun);
        Assert.Equal([1f, 0.6f, 0.6f, 0.1f, 0.1f], asked);
        float at = 2f;
        foreach (var (from, to) in new[] { (1f, 0.6f), (0.6f, 0.1f) })
        {
            float first = 3f * from * from + at, second = 3f * to * to + (at - (from - to) * first);
            at -= (from - to) * (first + second) / 2;
        }
        Assert.Equal(at - 0.1f * (3f * 0.01f + at), end[0], 5);
    }

    /// <summary>The pixel head against the reference's sums written out one by one, on a picture that is not square and has more than one row of patches.</summary>
    [Fact]
    public void ThePixelHead_GivesTheReferencesSums()
    {
        const int d = 256, height = 32, width = 48, patches = 6;
        var weights = Weights(radiance: true);
        float[] picture = Values("test.pixels", 3 * height * width), rows = Values("test.rows", patches * d);
        float[] Of(string name) => weights.ReadF32(name);
        float[] Normed(float[] x, string scale)
        {
            float size = MathF.Sqrt(x.Sum(v => v * v) / x.Length + 1e-6f);
            return [.. x.Zip(Of(scale), (v, s) => v / size * s)];
        }

        var features = new float[64, height, width];
        for (int patch = 0; patch < patches; patch++)
        {
            int down = patch / 3, right = patch % 3;
            var matrices = new List<(float[,] Gate, float[,] Value, float[,] Output)>();
            for (int block = 0; block < 4; block++)
            {
                float[] generator = Of($"nerf_blocks.{block}.param_generator.weight"), bias = Of($"nerf_blocks.{block}.param_generator.bias"), made = new float[bias.Length];
                for (int i = 0; i < made.Length; i++)
                {
                    float sum = bias[i];
                    for (int j = 0; j < d; j++) sum += generator[i * d + j] * rows[patch * d + j];
                    made[i] = sum;
                }
                float[,] Matrix(int from, int inputs, int outputs)
                {
                    var m = new float[inputs, outputs];
                    for (int o = 0; o < outputs; o++)
                    {
                        float length = MathF.Sqrt(Enumerable.Range(0, inputs).Sum(i => made[from + i * outputs + o] * made[from + i * outputs + o]));
                        for (int i = 0; i < inputs; i++) m[i, o] = made[from + i * outputs + o] / length;
                    }
                    return m;
                }
                matrices.Add((Matrix(0, 64, 256), Matrix(64 * 256, 64, 256), Matrix(2 * 64 * 256, 256, 64)));
            }
            for (int y = 0; y < 16; y++)
                for (int column = 0; column < 16; column++)
                {
                    float[] input = [.. Enumerable.Range(0, 3).Select(c => picture[(c * height + down * 16 + y) * width + right * 16 + column]),
                        .. from across in Enumerable.Range(0, 8) from along in Enumerable.Range(0, 8)
                           select MathF.Cos(column / 15f * across * MathF.PI) * MathF.Cos(y / 15f * along * MathF.PI) / (1 + across * along)];
                    float[] embedder = Of("nerf_image_embedder.embedder.0.weight"), shift = Of("nerf_image_embedder.embedder.0.bias");
                    float[] x = [.. Enumerable.Range(0, 64).Select(o => shift[o] + Enumerable.Range(0, 67).Sum(i => embedder[o * 67 + i] * input[i]))];
                    for (int block = 0; block < 4; block++)
                    {
                        var n = Normed(x, $"nerf_blocks.{block}.norm.scale");
                        var (gate, value, output) = matrices[block];
                        var hidden = new float[256];
                        for (int h = 0; h < 256; h++)
                        {
                            float g = 0, v = 0;
                            for (int i = 0; i < 64; i++) (g, v) = (g + n[i] * gate[i, h], v + n[i] * value[i, h]);
                            hidden[h] = g / (1 + MathF.Exp(-g)) * v;
                        }
                        for (int o = 0; o < 64; o++)
                            for (int h = 0; h < 256; h++) x[o] += hidden[h] * output[h, o];
                    }
                    for (int o = 0; o < 64; o++) features[o, down * 16 + y, right * 16 + column] = x[o];
                }
        }
        var normed = new float[64, height, width];
        for (int y = 0; y < height; y++)
            for (int column = 0; column < width; column++)
            {
                var pixel = Normed([.. Enumerable.Range(0, 64).Select(f => features[f, y, column])], "nerf_final_layer_conv.norm.scale");
                for (int f = 0; f < 64; f++) normed[f, y, column] = pixel[f];
            }
        float[] kernel = Of("nerf_final_layer_conv.conv.weight"), last = Of("nerf_final_layer_conv.conv.bias"), expected = new float[3 * height * width];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < height; y++)
                for (int column = 0; column < width; column++)
                {
                    float sum = last[c];
                    for (int f = 0; f < 64; f++)
                        for (int k = 0; k < 9; k++)
                            if (y + k / 3 - 1 is >= 0 and < height and var ky && column + k % 3 - 1 is >= 0 and < width and var kx) sum += kernel[(c * 64 + f) * 9 + k] * normed[f, ky, kx];
                    expected[(c * height + y) * width + column] = sum;
                }

        using var linear = new QuantizedWeightCache(weights, budgetBytes: 0);
        var drawn = new RadiancePixelHead(new CachedWeightReader(weights, ""), linear, Small).Draw(picture, rows, height, width);
        AssertClose(expected, drawn, 1e-4f);
    }

    /// <summary>A file that says so predicts the picture; what the steps need is the way from it to the noise, for each unit of the level.</summary>
    [Fact]
    public void APredictedPicture_BecomesAVelocity()
    {
        var pixels = Values("test.pixels", 3 * 32 * 48);
        float[] Of(params string[] markers)
        {
            using var model = new ChromaModel(Weights(radiance: true, markers: markers));
            Assert.Equal((3, 16, 1), (model.Params.LatentChannels, model.Params.PatchSize, model.Params.VaeScaleFactor));
            model.Prepare(32, 48, Values("test.text", 4 * Text));
            return model.Forward(pixels, 0.4f);
        }
        AssertClose([.. pixels.Zip(Of(), (noisy, picture) => (noisy - picture) / 0.4f)], Of("__x0__"), 1e-6f);
    }

    /// <summary>Two prompts of different lengths, as guidance has them, read in turn from one set of buffers.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheGraphicsDevice_GivesTheProcessorsVelocity(bool radiance)
    {
        VulkanBackend device;
        try { device = new VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var _ = device;
        var weights = Weights(radiance: radiance, markers: radiance ? ["__sequential__"] : []);
        using var here = new ChromaModel(weights);
        using var there = new ChromaModel(weights, device);
        Assert.True(there.RunsOnDevice);
        Assert.False(here.RunsOnDevice);
        // A product with half-precision weights is computed in 16 bits on the device: 0.0009 off, against 3E-7 with full ones (2026-12-26). Radiance has four more of them, one after the other.
        float tolerance = radiance ? 5e-3f : 2e-3f;
        foreach (var (height, width) in new[] { (4, 6), (6, 2) })
        {
            int h = height * (radiance ? 8 : 1), w = width * (radiance ? 8 : 1);
            float[][] texts = [Values("test.text", 9 * Text), Values("test.other", 4 * Text)];
            var latent = Values("test.latent", (radiance ? 3 : 16) * h * w);
            here.Prepare(h, w, texts);
            there.Prepare(h, w, texts);
            foreach (int prompt in new[] { 0, 1, 0 })
                AssertClose(here.Forward(latent, 0.7f, prompt), there.Forward(latent, 0.7f, prompt), tolerance);
        }
        Assert.NotEqual(here.Forward(Values("test.latent", (radiance ? 3 * 64 : 16) * 12), 0.7f), here.Forward(Values("test.latent", (radiance ? 3 * 64 : 16) * 12), 0.7f, 1));
    }

    [Theory]
    [InlineData("Chroma1-HD-Q4_K_M.gguf", ChromaKind.Hd)]
    [InlineData("Chroma1-HD-Flash-Q4_K_M.gguf", ChromaKind.Flash)]
    [InlineData("chroma1_base.safetensors", ChromaKind.Base)]
    [InlineData("Chroma1-Radiance-latest_x0_0401-Q4_K_L.gguf", ChromaKind.Radiance)]
    [InlineData("chroma-unlocked-v35.gguf", ChromaKind.Hd)]
    [InlineData("Chroma1-HD-database.gguf", ChromaKind.Hd)]
    public void TheNameTellsWhichChromaItIs(string name, ChromaKind kind)
    {
        Assert.True(ChromaPipeline.IsChromaFile(name));
        Assert.Equal(kind, ChromaPipeline.KindOf(name));
        Assert.Equal(kind == ChromaKind.Radiance ? 2 : 3, ChromaPipeline.Parts(name).Length);
    }

    [Fact]
    public void OtherModels_AreNoChroma()
    {
        Assert.False(ChromaPipeline.IsChromaFile("flux1-dev-Q4_K_S.gguf"));
        Assert.False(ChromaPipeline.IsChromaFile("latest_x0.safetensors"));   // not there, so its tensors cannot tell
        Assert.Null(ChromaPipeline.SizeError(512, 768));
        Assert.NotNull(ChromaPipeline.SizeError(512, 760));
    }

    private static void AssertClose(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        float size = expected.Max(MathF.Abs), difference = expected.Zip(actual, (a, b) => MathF.Abs(a - b)).Max();
        Assert.True(size > 1e-6f && difference <= tolerance * size, $"difference {difference:E3} at largest value {size:G6}");
    }
}
