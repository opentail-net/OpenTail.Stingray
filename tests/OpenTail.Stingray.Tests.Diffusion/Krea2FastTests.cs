using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Krea2;
using OpenTail.Stingray.Diffusion.QwenImage21;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Krea-2 with small made-up weights: sizes, norms, modulation, text fusion, positions, patches, schedule and template.</summary>
public sealed class Krea2FastTests
{
    [Fact]
    public void RopeTablesReuseOnlyIdenticalGeometry()
    {
        using var model = new Krea2Model(TinyWeights());
        var first = model.RopeFor(2, 2, 3);
        var again = model.RopeFor(2, 2, 3);
        Assert.Same(first.Cos, again.Cos);
        Assert.Same(first.Sin, again.Sin);
        var other = model.RopeFor(2, 3, 2);
        Assert.NotSame(first.Cos, other.Cos);
        var expected = QwenImage21RoPE.Build(Krea2Model.Positions(2, 3, 2), Krea2Params.FromWeights(TinyWeights()).AxesDim, 1000f);
        Assert.Equal(expected.Cos, other.Cos);
        Assert.Equal(expected.Sin, other.Sin);
    }

    [Fact]
    public void WorkingMemoryAccountsForResolutionAndGroupedKeys()
    {
        var p = new Krea2Params();
        long small = Krea2GpuBlocks.WorkingBytes(p, 1024, true);
        long large = Krea2GpuBlocks.WorkingBytes(p, 4096, true);
        long expanded = Krea2GpuBlocks.WorkingBytes(p, 4096, false);
        Assert.Equal(4 * small, large);
        Assert.Equal(4096L * 2 * p.HiddenSize * sizeof(float), expanded - large);
    }

    private sealed class FakeWeights : IWeightLoader
    {
        public readonly Dictionary<string, float[]> Tensors = new(StringComparer.Ordinal);

        /// <summary>Shapes [rows, columns] to report, for the size reading only: no data is behind them.</summary>
        public readonly Dictionary<string, (int Rows, int Columns)> Shapes = new(StringComparer.Ordinal);

        private readonly Random _random = new(7);

        public float Spread { get; init; } = 0.3f;

        public void Add(string name, int length) => Tensors[name] = Floats(length, Spread);

        public float[] Floats(int length, float spread = 1f) =>
            [.. Enumerable.Range(0, length).Select(_ => (float)(_random.NextDouble() * 2 - 1) * spread)];

        public bool Contains(string name) => Tensors.ContainsKey(name);
        public float[] ReadF32(string name) => (float[])Tensors[name].Clone();

        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype) = (0, 0, default);
            bool known = Shapes.TryGetValue(name, out var shape);
            (rows, cols) = shape;
            return known;
        }

        public void Dispose() { }
    }

    private const int Channels = 2, Hidden = 32, Mlp = 24, TextDim = 16, TextLayers = 3, TextMlp = 20, TimeDim = 8;

    // Two query heads over one key-value head in the blocks, one over one in the text fusion; heads of 32 / 2 and 16.
    private static FakeWeights TinyWeights(int layers = 1, int hidden = Hidden, int headDim = 16, int mlpHidden = Mlp, float spread = 0.3f)
    {
        var w = new FakeWeights { Spread = spread };
        void Affine(string name, int inDim, int outDim)
        {
            w.Add(name + ".weight", inDim * outDim);
            w.Add(name + ".bias", outDim);
        }
        void Attention(string name, int dim, int headDim, int kvDim)
        {
            w.Add(name + "wq.weight", dim * dim);
            w.Add(name + "wk.weight", dim * kvDim);
            w.Add(name + "wv.weight", dim * kvDim);
            w.Add(name + "wo.weight", dim * dim);
            w.Add(name + "gate.weight", dim * dim);
            w.Add(name + "qknorm.qnorm.scale", headDim);
            w.Add(name + "qknorm.knorm.scale", headDim);
        }
        void Block(string name, int dim, int headDim, int kvDim, int mlp)
        {
            Attention(name + "attn.", dim, headDim, kvDim);
            w.Add(name + "prenorm.scale", dim);
            w.Add(name + "postnorm.scale", dim);
            w.Add(name + "mlp.gate.weight", dim * mlp);
            w.Add(name + "mlp.up.weight", dim * mlp);
            w.Add(name + "mlp.down.weight", mlp * dim);
        }
        Affine("first", Channels * 4, hidden);
        Affine("tmlp.0", TimeDim, hidden);
        Affine("tmlp.2", hidden, hidden);
        Affine("tproj.1", hidden, 6 * hidden);
        for (int i = 0; i < 2; i++)
        {
            Block($"txtfusion.layerwise_blocks.{i}.", TextDim, 16, TextDim, TextMlp);
            Block($"txtfusion.refiner_blocks.{i}.", TextDim, 16, TextDim, TextMlp);
        }
        w.Add("txtfusion.projector.weight", TextLayers);
        w.Add("txtmlp.0.scale", TextDim);
        Affine("txtmlp.1", TextDim, hidden);
        Affine("txtmlp.3", hidden, hidden);
        for (int i = 0; i < layers; i++)
        {
            Block($"blocks.{i}.", hidden, headDim, headDim, mlpHidden);
            w.Add($"blocks.{i}.mod.lin", 6 * hidden);
        }
        w.Add("last.norm.scale", hidden);
        w.Add("last.modulation.lin", 2 * hidden);
        Affine("last.linear", hidden, Channels * 4);
        return w;
    }

    private static void Close(float[] expected, float[] actual, float tolerance = 1e-4f)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i] - expected[i], -tolerance, tolerance);
    }

    private static float Difference(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();

    private static float[] Product(float[] x, float[] weight, float[]? bias = null)
    {
        int inDim = x.Length, outDim = weight.Length / inDim;
        var y = new float[outDim];
        for (int o = 0; o < outDim; o++)
        {
            for (int i = 0; i < inDim; i++) y[o] += weight[o * inDim + i] * x[i];
            if (bias is not null) y[o] += bias[o];
        }
        return y;
    }

    private static float[] RmsNorm(float[] x, float[] storedScale)
    {
        float mean = x.Sum(v => v * v) / x.Length;
        return [.. x.Select((v, i) => v / MathF.Sqrt(mean + 1e-5f) * (1f + storedScale[i]))];
    }

    private static float Silu(float x) => x / (1f + MathF.Exp(-x));

    [Fact]
    public void Sizes_AreReadFromTheWeights()
    {
        var w = TinyWeights(layers: 3);

        var p = Krea2Params.FromWeights(w);

        Assert.Equal((Channels, Hidden, 2, 1, 3, Mlp), (p.LatentChannels, p.HiddenSize, p.NumHeads, p.NumKvHeads, p.NumLayers, p.MlpHidden));
        Assert.Equal((TextDim, TextLayers, 1, 1, TextMlp, TimeDim),
            (p.TextDim, p.TextLayers, p.TextHeads, p.TextKvHeads, p.TextMlpHidden, p.TimeSinusoidDim));
        Assert.Equal([32, 48, 48], new Krea2Params().AxesDim);
        Assert.Equal([4, 6, 6], p.AxesDim);
    }

    [Fact]
    public void Sizes_TakeAMatrixsRowsAsItsOutputWhenTheFileHasShapes()
    {
        var w = TinyWeights();
        // As the GGUF reports them: [rows = outputs, columns = inputs].
        w.Shapes["blocks.0.attn.wk.weight"] = (16, Hidden);
        w.Shapes["blocks.0.mlp.gate.weight"] = (Mlp, Hidden);
        w.Shapes["txtfusion.layerwise_blocks.0.attn.wk.weight"] = (TextDim, TextDim);
        w.Shapes["txtfusion.layerwise_blocks.0.mlp.gate.weight"] = (TextMlp, TextDim);
        w.Shapes["tmlp.0.weight"] = (Hidden, TimeDim);

        var p = Krea2Params.FromWeights(w);

        Assert.Equal((1, Mlp, 1, TextMlp, TimeDim), (p.NumKvHeads, p.MlpHidden, p.TextKvHeads, p.TextMlpHidden, p.TimeSinusoidDim));
    }

    [Fact]
    public void AnotherTransformer_IsRefused() =>
        Assert.Throws<InvalidDataException>(() => Krea2Params.FromWeights(new FakeWeights()));

    [Fact]
    public void Norm_ScalesByOnePlusTheStoredScale()
    {
        var weights = TinyWeights();
        using var model = new Krea2Model(weights);
        var x = weights.Floats(2 * TextDim);

        var normed = model.Norm(x, "txtmlp.0.scale", TextDim);

        var scale = weights.Tensors["txtmlp.0.scale"];
        Close([.. RmsNorm(x[..TextDim], scale), .. RmsNorm(x[TextDim..], scale)], normed);
    }

    // The block's six parts are tvec + mod.lin; with tproj's weight zero, tvec is its bias.
    private static void SetParts(FakeWeights w, params float[] parts)
    {
        w.Tensors["tproj.1.weight"] = new float[Hidden * 6 * Hidden];
        var values = parts.SelectMany(v => Enumerable.Repeat(v / 2, Hidden)).ToArray();
        w.Tensors["tproj.1.bias"] = values;
        w.Tensors["blocks.0.mod.lin"] = (float[])values.Clone();
    }

    /// <summary>The joint sequence before the block (run with both gates zero) and after it (with the given parts).</summary>
    private static (float[] Before, float[] After) RunBlock(params float[] parts)
    {
        float[] Run(params float[] values)
        {
            var w = TinyWeights();
            SetParts(w, values);
            using var model = new Krea2Model(w);
            float[] after = [];
            model.BlockOutput = (_, x) => after = (float[])x.Clone();
            model.Forward(w.Floats(Channels * 16), 4, 4, 0.5f, w.Floats(2 * Hidden));
            return after;
        }
        return (Run(0.3f, 0.2f, 0f, 0.4f, 0.1f, 0f), Run(parts));
    }

    [Fact]
    public void Modulation_FirstThreePartsAreScaleShiftAndGateOfAttention()
    {
        // Scale -1 leaves only the shift as the attention's input, the same for every token; values are not rotated, so every
        // token gets the same result, which the test can compute.
        const float shift = 0.7f, gate = 1.5f;
        var (before, after) = RunBlock(-1f, shift, gate, 0.4f, 0.1f, 0f);

        var w = TinyWeights();
        var input = Enumerable.Repeat(shift, Hidden).ToArray();
        var value = Product(input, w.Tensors["blocks.0.attn.wv.weight"]);
        var gates = Product(input, w.Tensors["blocks.0.attn.gate.weight"]);
        // Both query heads read the one key-value head.
        var gated = Enumerable.Range(0, Hidden).Select(i => value[i % 16] / (1f + MathF.Exp(-gates[i]))).ToArray();
        var added = Product(gated, w.Tensors["blocks.0.attn.wo.weight"]).Select(v => gate * v).ToArray();

        for (int row = 0; row < before.Length / Hidden; row++)
            Close(added, [.. Enumerable.Range(0, Hidden).Select(i => after[row * Hidden + i] - before[row * Hidden + i])]);
    }

    [Fact]
    public void Modulation_LastThreePartsAreScaleShiftAndGateOfTheMlp()
    {
        const float scale = 0.4f, shift = -0.6f, gate = 0.8f;
        var (before, after) = RunBlock(0.3f, 0.2f, 0f, scale, shift, gate);

        var w = TinyWeights();
        for (int row = 0; row < before.Length / Hidden; row++)
        {
            var x = before[(row * Hidden)..((row + 1) * Hidden)];
            var h = RmsNorm(x, w.Tensors["blocks.0.postnorm.scale"]).Select(v => (1f + scale) * v + shift).ToArray();
            var up = Product(h, w.Tensors["blocks.0.mlp.up.weight"]);
            var gated = Product(h, w.Tensors["blocks.0.mlp.gate.weight"]).Select((v, i) => Silu(v) * up[i]).ToArray();
            var mlp = Product(gated, w.Tensors["blocks.0.mlp.down.weight"]);
            Close([.. x.Select((v, i) => v + gate * mlp[i])], after[(row * Hidden)..((row + 1) * Hidden)]);
        }
    }

    [Fact]
    public void LastLayer_TakesScaleThenShiftFromTheTimeEmbedding()
    {
        var w = TinyWeights();
        // A time embedding of 0.25 everywhere; scale row -> -1, so only the shift row reaches the output.
        w.Tensors["tmlp.2.weight"] = new float[Hidden * Hidden];
        w.Tensors["tmlp.2.bias"] = [.. Enumerable.Repeat(0.25f, Hidden)];
        var shift = w.Floats(Hidden);
        w.Tensors["last.modulation.lin"] = [.. Enumerable.Repeat(-1.25f, Hidden), .. shift.Select(v => v - 0.25f)];
        using var model = new Krea2Model(w);

        var velocity = model.Forward(w.Floats(Channels * 16), 4, 4, 0.5f, w.Floats(2 * Hidden));

        var token = Product(shift, w.Tensors["last.linear.weight"], w.Tensors["last.linear.bias"]);
        var tokens = Enumerable.Range(0, 4).SelectMany(_ => token).ToArray();
        Close(EulerFlowScheduler.UnpackLatent(tokens, Channels, 4, 4), velocity);
    }

    [Fact]
    public void LayerwiseFusion_MixesTheLayersOfOneTokenOnly()
    {
        var weights = TinyWeights();
        using var model = new Krea2Model(weights);
        var states = weights.Floats(3 * TextLayers * TextDim);
        var changed = (float[])states.Clone();
        // One layer of the middle token.
        for (int i = 0; i < TextDim; i++) changed[TextLayers * TextDim + i] += 0.5f;

        var before = model.FuseLayers(states);
        var after = model.FuseLayers(changed);

        Assert.Equal(3 * TextDim, before.Length);
        Close(before[..TextDim], after[..TextDim], 1e-6f);
        Close(before[(2 * TextDim)..], after[(2 * TextDim)..], 1e-6f);
        Assert.True(Difference(before[TextDim..(2 * TextDim)], after[TextDim..(2 * TextDim)]) > 1e-4f);
        // The refiner blocks look across the tokens, so the whole prompt differs after them.
        Assert.True(Difference(model.ProjectText(states)[..Hidden], model.ProjectText(changed)[..Hidden]) > 1e-5f);
    }

    [Fact]
    public void Positions_AndRotation_MatchAScalarVersion()
    {
        Assert.Equal([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 1, 0, 0, 1, 1, 0, 1, 2], Krea2Model.Positions(2, 2, 3));

        var p = new Krea2Params();
        const int heads = 2;
        var positions = Krea2Model.Positions(1, 3, 4);
        int tokens = positions.Length / 3;
        var x = new FakeWeights().Floats(tokens * heads * p.HeadDim);

        var rotated = (float[])x.Clone();
        var (cos, sin) = QwenImage21RoPE.Build(positions, p.AxesDim, p.RopeTheta);
        QwenImage21RoPE.Apply(rotated, cos, sin, tokens, heads, p.HeadDim);

        var expected = (float[])x.Clone();
        for (int t = 0; t < tokens; t++)
            for (int head = 0; head < heads; head++)
                for (int axis = 0, at = (t * heads + head) * p.HeadDim; axis < 3; at += p.AxesDim[axis++])
                    for (int i = 0; i < p.AxesDim[axis]; i += 2)
                    {
                        double angle = positions[t * 3 + axis] / Math.Pow(1000, (double)i / p.AxesDim[axis]);
                        double a = x[at + i], b = x[at + i + 1];
                        expected[at + i] = (float)(a * Math.Cos(angle) - b * Math.Sin(angle));
                        expected[at + i + 1] = (float)(a * Math.Sin(angle) + b * Math.Cos(angle));
                    }
        Close(expected, rotated, 1e-5f);
    }

    [Fact]
    public void Patches_HoldChannelThenRowThenColumn()
    {
        // Two channels of 4 x 6, each value saying where it was.
        var latent = new float[2 * 4 * 6];
        for (int c = 0; c < 2; c++)
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 6; x++) latent[(c * 4 + y) * 6 + x] = c * 100 + y * 10 + x;

        var tokens = EulerFlowScheduler.PackLatent(latent, 2, 4, 6);

        // The last token of the first row of patches.
        Assert.Equal([4f, 5, 14, 15, 104, 105, 114, 115], tokens[(2 * 8)..(3 * 8)]);
        Assert.Equal([20f, 21, 30, 31, 120, 121, 130, 131], tokens[(3 * 8)..(4 * 8)]);
        Assert.Equal(latent, EulerFlowScheduler.UnpackLatent(tokens, 2, 4, 6));
    }

    [Fact]
    public void Schedule_IsKreasOwn()
    {
        // e^1.15 / (e^1.15 + 1/u - 1) at u = 1, 7/8, ... 1/8, then 0.
        Close([1f, 0.956724f, 0.904531f, 0.840349f, 0.759511f, 0.654567f, 0.512844f, 0.310901f, 0f], Krea2Pipeline.Sigmas(8), 2e-6f);
        Assert.Equal(Krea2Pipeline.DefaultSteps + 1, Krea2Pipeline.Sigmas().Length);
    }

    [Fact]
    public void SevenSteps_AreStableDiffusionCppsEightWithoutTheOneThatDoesNothing() =>
        Close([1f, 0.949928f, 0.887723f, 0.808367f, 0.703631f, 0.559025f, 0.346428f, 0f], Krea2Pipeline.Sigmas(7), 2e-3f);

    [Fact]
    public void RawSchedule_ShiftFollowsThePictureSize()
    {
        // mu = 0.5 + (tokens - 256) * 0.65 / 6144: 512x512 is 1024 tokens, 1024x1024 is 4096.
        Close([1f, 0.842886f, 0.641355f, 0.373469f, 0f], Krea2Pipeline.RawSigmas(4, 1024), 2e-6f);
        Close([1f, 0.881307f, 0.712232f, 0.452057f, 0f], Krea2Pipeline.RawSigmas(4, 4096), 2e-6f);
        // At 6400 tokens the shift is e^1.15, as Turbo's.
        Close(Krea2Pipeline.Sigmas(4), Krea2Pipeline.RawSigmas(4, 6400), 2e-6f);
    }

    [Theory]
    [InlineData("Krea-2-Base-Q4_K_M.gguf", true)]
    [InlineData("krea2_raw-Q4_K_M.gguf", true)]
    [InlineData("krea2raw.gguf", true)]
    [InlineData("F:/x/krea-2-turbo/Krea-2-Base-Q4_K_M.gguf", true)]
    [InlineData("Krea-2-Turbo-Q4_K_M.gguf", false)]
    [InlineData("krea2_turbo.gguf", false)]
    [InlineData("Krea2_Turbo_Raw_INT8.gguf", false)]
    [InlineData("krea2-strawberry.gguf", false)]
    [InlineData("F:/x/krea-2-raw/Krea-2-Turbo-Q4_K_M.gguf", false)]
    public void Raw_IsToldByTheFileName(string path, bool raw) => Assert.Equal(raw, Krea2Pipeline.IsRawFile(path));

    [Fact]
    public void Guidance_MovesFromTheEmptyPrompt_AsKreasOwnFormDoes()
    {
        // The prompt says 3 and the empty prompt 1. Moving 4.5 times the difference from the empty prompt gives 10,
        // the same as Krea's own form, 3 + 3.5 * (3 - 1).
        var velocity = new float[] { 3f, 0f };
        DiffusionOps.Guide(velocity, [1f, 2f], 4.5f);
        Assert.Equal([10f, -7f], velocity);
        Assert.Equal(3f + 3.5f * (3f - 1f), velocity[0]);
    }

    [Fact]
    public void Template_IsTheReferences_AndDropsTheSystemTurn()
    {
        Assert.Equal("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships " +
            "of the objects and background:<|im_end|>\n<|im_start|>user\na {cat}<|im_end|>\n<|im_start|>assistant\n", Krea2TextConditioning.Render("a {cat}"));
        // A made-up tokenizer: the prefix is 34 tokens, every other character one token.
        static int[] Encode(string text) => text.StartsWith(Krea2TextConditioning.Prefix, StringComparison.Ordinal)
            ? [.. Enumerable.Range(1000, 34), .. text[Krea2TextConditioning.Prefix.Length..].Select(c => (int)c)]
            : [.. text.Select(c => (int)c)];

        var (tokens, dropped) = Krea2TextConditioning.Tokenize(Encode, "a cat");

        Assert.Equal(34, dropped);
        Assert.Equal('a', tokens[dropped]);
        Assert.Throws<InvalidOperationException>(() => Krea2TextConditioning.Tokenize(text => [.. text.Select(c => (int)c)], "a cat"));
        // The reference reads after 2, 5, ... 35 layers; the engine's tap ids count from 0.
        Assert.Equal(Enumerable.Range(0, 12).Select(i => 3 * i + 1), Krea2TextConditioning.TapLayers.ToArray());
    }

    [Theory]
    [InlineData(512, 512, true)]
    [InlineData(1024, 528, true)]
    [InlineData(520, 512, false)]
    [InlineData(0, 512, false)]
    public void Sizes_MustDivideBySixteen(int width, int height, bool accepted) =>
        Assert.Equal(accepted, Krea2Pipeline.SizeError(width, height) is null);

    /// <summary>The chip against the processor, with sizes its shaders take: heads of 128 and rows of 256.</summary>
    [Fact]
    public void BlocksOnTheDevice_GiveTheProcessorsVelocity()
    {
        OpenTail.Stingray.Vulkan.VulkanBackend device;
        try { device = new OpenTail.Stingray.Vulkan.VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var _ = device;
        var weights = TinyWeights(layers: 2, hidden: 512, headDim: 128, mlpHidden: 768, spread: 0.05f);
        using var here = new Krea2Model(weights);
        using var there = new Krea2Model(weights, device: device);
        Assert.True(there.RunsOnDevice);
        Assert.Equal((4, 1), (there.Params.NumHeads, there.Params.NumKvHeads));

        // Two prompt lengths and two shapes of equally many tokens, so that the working buffers are made anew while the weights stay.
        foreach (var (tokens, h, w, t) in new[] { (5, 4, 12, 1f), (5, 4, 12, 0.5f), (5, 6, 8, 0.7f), (3, 6, 8, 0.2f) })
        {
            var latent = weights.Floats(Channels * h * w);
            var context = here.ProjectText(weights.Floats(tokens * TextLayers * TextDim));
            var expected = here.Forward(latent, h, w, t, context);
            var actual = there.Forward(latent, h, w, t, context);
            float size = expected.Max(MathF.Abs);
            Assert.True(Difference(expected, actual) < 2e-3f * size, $"difference {Difference(expected, actual)} at size {size}");
        }
    }

    /// <summary>An add-on for the given layers, and the same change worked into <paramref name="merged"/>.</summary>
    private static string AddOn(FakeWeights merged, IEnumerable<LoraLayer> layers, int rank, float? alpha, float strength, Func<LoraLayer, string> name)
    {
        var random = new FakeWeights();
        var tensors = new List<(string, int[], byte[])>();
        foreach (var layer in layers)
        {
            float[] down = random.Floats(rank * layer.Columns, 0.1f), up = random.Floats(layer.Rows * rank, 0.1f);
            tensors.Add((name(layer) + ".lora_A.weight", [rank, layer.Columns], Bytes(down)));
            tensors.Add((name(layer) + ".lora_B.weight", [layer.Rows, rank], Bytes(up)));
            if (alpha is { } a) tensors.Add((name(layer) + ".alpha", [1], Bytes([a])));

            float scale = strength * (alpha ?? rank) / rank;
            var weight = merged.Tensors[layer.Name + ".weight"];
            for (int row = 0; row < layer.Rows; row++)
                for (int column = 0; column < layer.Columns; column++)
                    for (int r = 0; r < rank; r++) weight[row * layer.Columns + column] += scale * up[row * rank + r] * down[r * layer.Columns + column];
        }
        return Flux3TurboTests.WriteSafetensors(null, tensors);

        static byte[] Bytes(float[] values) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
    }

    /// <summary>Two add-ons at once: one changes every layer it can and has an alpha, the other changes some and counts half.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AddOns_DrawWhatTheChangedWeightsDraw(bool onDevice)
    {
        OpenTail.Stingray.Vulkan.VulkanBackend? device = null;
        try { if (onDevice) device = new OpenTail.Stingray.Vulkan.VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var _ = device;
        FakeWeights Weights() => TinyWeights(layers: 2, hidden: 512, headDim: 128, mlpHidden: 768, spread: 0.05f);
        FakeWeights plain = Weights(), changed = Weights();
        var layers = Krea2Model.Layers(Krea2Params.FromWeights(plain)).ToList();
        string all = AddOn(changed, layers, rank: 3, alpha: 6f, strength: 1f, layer => "transformer." + layer.DiffusersName);
        string some = AddOn(changed, layers.Where(l => l.Name.EndsWith("mlp.up") || l.Name.EndsWith("attn.wq")), rank: 2, alpha: null, strength: 0.5f, layer => "diffusion_model." + layer.Name);
        try
        {
            float[] latent = plain.Floats(Channels * 8 * 12), states = plain.Floats(5 * TextLayers * TextDim);
            float[] Draw(FakeWeights file, IReadOnlyList<LoraFile>? loras, OpenTail.Stingray.Core.IComputeBackend? on)
            {
                using var model = new Krea2Model(file, device: on, loras: loras);
                Assert.Equal(on is not null, model.RunsOnDevice);
                return model.Forward(latent, 8, 12, 0.6f, model.ProjectText(states));
            }
            var expected = Draw(changed, null, null);
            float size = expected.Max(MathF.Abs);

            var actual = Draw(plain, [new(all), new(some, 0.5f)], device);

            Assert.True(Difference(expected, actual) < 2e-3f * size, $"difference {Difference(expected, actual)} at size {size}");
            Assert.True(Difference(expected, Draw(plain, null, null)) > 0.05f * size);
            Assert.True(Difference(expected, Draw(plain, [new(all)], null)) > 0.01f * size);
        }
        finally
        {
            File.Delete(all);
            File.Delete(some);
        }
    }

    [Fact]
    public void AddOn_ForAnotherModel_IsRefused()
    {
        var weights = TinyWeights();
        var layers = Krea2Model.Layers(Krea2Params.FromWeights(TinyWeights(hidden: 64, headDim: 32))).ToList();
        string larger = AddOn(TinyWeights(hidden: 64, headDim: 32), layers, 2, null, 1f, l => l.Name);
        string strange = AddOn(TinyWeights(hidden: 64, headDim: 32), layers.Take(1), 2, null, 1f, _ => "unet.conv_in");
        try
        {
            Assert.Contains("does not fit", Assert.Throws<InvalidDataException>(() => new Krea2Model(weights, loras: [new(larger)])).Message);
            Assert.Contains("another model", Assert.Throws<InvalidDataException>(() => new Krea2Model(weights, loras: [new(strange)])).Message);
        }
        finally
        {
            File.Delete(larger);
            File.Delete(strange);
        }
    }
}
