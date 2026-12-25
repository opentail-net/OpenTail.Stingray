using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.GatedBlocks;
using OpenTail.Stingray.Diffusion.Ideogram;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Ideogram 4.6 without its files.</summary>
public sealed class IdeogramTests
{
    [Theory]
    [InlineData("ideogram_4.6-Q4_K_M.gguf", true)]
    [InlineData("Ideogram-4.6-dev-Q8_0.gguf", true)]
    [InlineData("ideogram4_6.gguf", true)]
    [InlineData("Krea-2-Turbo-Q4_K_M.gguf", false)]
    public void IsIdeogramFile_GoesByTheName(string name, bool expected) => Assert.Equal(expected, IdeogramPipeline.IsIdeogramFile(name));

    /// <summary>Given pictures continue the user's turn, so the answer is opened only without them.</summary>
    [Fact]
    public void Render_OpensTheAnswerOnlyWithoutPictures()
    {
        Assert.Equal("<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n", IdeogramTextConditioning.Render("a cat"));
        Assert.Equal("<|im_start|>user\na cat<|im_end|>\n", IdeogramTextConditioning.Render("a cat", withPictures: true));
    }

    /// <summary>The levels as Python's statistics.NormalDist gives them for the reference's formula.</summary>
    [Fact]
    public void Sigmas_FollowTheReferencesCurve()
    {
        float[] small = [0.999877f, 0.987404f, 0.968529f, 0.9409f, 0.901955f, 0.848574f, 0.7773f, 0.684933f, 0.569758f, 0.433496f, 0.283595f, 0.134501f, 0f];
        float[] large = [0.999877f, 0.991061f, 0.977539f, 0.957474f, 0.928622f, 0.887957f, 0.831539f, 0.754565f, 0.651908f, 0.519733f, 0.358904f, 0.180175f, 0f];
        Assert.Equal(small, IdeogramPipeline.Sigmas(12, 512, 512), (a, b) => MathF.Abs(a - b) < 2e-6f);
        Assert.Equal(large, IdeogramPipeline.Sigmas(12, 1024, 1024), (a, b) => MathF.Abs(a - b) < 2e-6f);
    }

    [Theory]
    [InlineData(0.5, 0)]
    [InlineData(0.975, 1.959963984540054)]
    [InlineData(0.001, -3.090232306167813)]
    public void NormalQuantile_IsTheKnownOne(double share, double expected) => Assert.Equal(expected, IdeogramPipeline.NormalQuantile(share), 1e-9);

    /// <summary>FLUX.2 keeps a channel's four cells together, this model a cell's 32 channels.</summary>
    [Fact]
    public void Latent_GoesThereAndBack()
    {
        float[] zero = IdeogramLatent.FromFlux2(new float[128]), one = new float[128];
        one[5] = 1;   // channel 1, cell 1
        float[] moved = [.. IdeogramLatent.FromFlux2(one).Zip(zero, (a, b) => a - b)];
        Assert.Equal(1 * 32 + 1, Array.FindIndex(moved, v => v != 0));
        Assert.Single(moved, v => v != 0);

        var random = new Random(1);
        float[] tokens = [.. Enumerable.Range(0, 3 * 128).Select(_ => random.NextSingle() * 4 - 2)];
        Assert.Equal(tokens, IdeogramLatent.ToFlux2(IdeogramLatent.FromFlux2(tokens)), (a, b) => MathF.Abs(a - b) < 1e-5f);
    }

    /// <summary>Four tokens of 2x2 cells become one, whose 4x4 cells go row by row.</summary>
    [Fact]
    public void Grouped_ReadsTheCellsRowByRow()
    {
        const int height = 2, width = 4;
        var tokens = new float[height * width * 128];
        for (int y = 0; y < 2 * height; y++)
            for (int x = 0; x < 2 * width; x++)
                tokens.AsSpan((y / 2 * width + x / 2) * 128 + (y % 2 * 2 + x % 2) * 32, 32).Fill(10 * y + x);
        var grouped = IdeogramLatent.Grouped(tokens, height, width);
        float[] Cells(int token) => [.. Enumerable.Range(0, 16).Select(i => grouped[token * 512 + i * 32 + 31])];
        Assert.Equal([0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33], Cells(0));
        Assert.Equal([4, 5, 6, 7, 14, 15, 16, 17, 24, 25, 26, 27, 34, 35, 36, 37], Cells(1));
        Assert.Throws<ArgumentException>(() => IdeogramLatent.Grouped(new float[3 * 128], 1, 3));
    }

    /// <summary>The second given picture starts one place behind the first one's longest side; the picture stands far away.</summary>
    [Fact]
    public void Places_CountOnFromThePrompt()
    {
        var places = IdeogramModel.Places(2, [new([], 1, 3), new([], 1, 1)], 1, 2);
        Assert.Equal([(0, 0, 0), (1, 1, 1), (2, 2, 2), (2, 2, 3), (2, 2, 4), (6, 6, 6), (65536, 65536, 65536), (65536, 65536, 65537)], places);
    }

    [Theory]
    [InlineData(1024, 1024, false, true)]
    [InlineData(528, 512, false, true)]
    [InlineData(528, 512, true, false)]
    [InlineData(544, 512, true, true)]
    [InlineData(240, 512, false, false)]
    public void SizeError_WantsCoarserStepsForGivenPictures(int width, int height, bool pictures, bool fits) => Assert.Equal(fits, IdeogramPipeline.SizeError(width, height, pictures) is null);

    [Theory]
    [InlineData("dmd2-2steps-lora.safetensors", 2)]
    [InlineData("ideogram46_3steps_edmd_ladd_rank_64_lora_comfyui.safetensors", 3)]
    [InlineData("ideogram_4_turbotime_v1.safetensors", 4)]
    [InlineData("turbo-8-step.safetensors", 8)]
    [InlineData("trained-21500-stepsize.safetensors", 4)]
    public void TurboSteps_ComeFromTheName(string file, int expected) => Assert.Equal(expected, IdeogramPipeline.TurboSteps("F:/2-steps/" + file));

    /// <summary>
    /// Add-ons come with queries, keys and values as one layer, as this model has them, or as three, as Diffusers has them. The gate and the last product are one operation on the
    /// chip only without an add-on.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void Blocks_WithAnAddOn_AreTheBlocksWithChangedMatrices(bool asDiffusers, bool onTheChip) =>
        AddOnBlocks.Check(prefix => new(prefix, 2, Hidden: 256, Heads: 4, HeadDim: 64, MlpHidden: 512, RotaryPairs: 32, 1e-5f, ["attention.qkv"], "attention.o", ["feed_forward.w1", "feed_forward.w3"], "feed_forward.w2",
                null, null, QkvByHead: false, Bias: false, NormedResults: true),
            shape => IdeogramModel.Layers(shape, timeDim: 32),
            layer => layer.Name.EndsWith("adaln_modulation") ? null
                : !asDiffusers ? layer.DiffusersName == layer.Name ? "diffusion_model." + layer.Name : null
                : layer.DiffusersName.Contains(".to_") ? "transformer." + layer.DiffusersName : null, onTheChip);

    /// <summary>Blocks that normalise their results and keep the halves of the MLP apart give the same on the chip as on the processor.</summary>
    [Fact]
    public void Blocks_AreTheSameOnTheChip()
    {
        VulkanBackend? made = null;
        try { made = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"no Vulkan device: {ex.Message}"); }
        using var device = made!;
        const int hidden = 64, heads = 2, headDim = 32, mlp = 96, rows = 19;
        var shape = new GatedBlockShape("b", 2, hidden, heads, headDim, mlp, RotaryPairs: headDim / 2, 1e-5f, ["qkv"], "out", ["one", "two"], "down", "nq", "nk", QkvByHead: false, Bias: false, NormedResults: true);
        using var weights = new MadeUpWeights([.. Enumerable.Range(0, 2).SelectMany(i => new[]
        {
            ($"b.{i}.qkv.weight", 3 * hidden * hidden, 0.3f), ($"b.{i}.out.weight", hidden * hidden, 0.3f), ($"b.{i}.one.weight", mlp * hidden, 0.3f), ($"b.{i}.two.weight", mlp * hidden, 0.3f),
            ($"b.{i}.down.weight", hidden * mlp, 0.3f), ($"b.{i}.nq", headDim, 1.5f), ($"b.{i}.nk", headDim, 1.5f),
        })]);
        var random = new Random(11);
        float[] Numbers(int count, float reach) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * reach)];
        float[] start = Numbers(rows * hidden, 2f), norm = [.. Enumerable.Repeat(1f, hidden)];
        float[][] modulation = [shape.Modulation(Numbers(6 * hidden, 0.7f), norm, norm)];
        var rope = shape.Rope(rows, (row, angles) => { for (int i = 0; i < angles.Length; i++) angles[i] = row * 0.3f / (i + 1); });

        float[] Run(IGatedBlocks blocks)
        {
            using (blocks)
            {
                var x = (float[])start.Clone();
                blocks.Run(x, rope, [new(0, rows)], _ => modulation);
                return x;
            }
        }
        float[] expected = Run(new GatedBlocksOnProcessor(weights, shape)), actual = Run(new GatedBlocksOnDevice(device, weights, shape));
        double distance = Math.Sqrt(expected.Zip(actual, (a, b) => (double)(a - b) * (a - b)).Sum() / expected.Sum(v => (double)v * v));
        Assert.True(distance < 2e-3, $"relative L2 {distance:E2}");
        Assert.True(expected.Zip(start, (a, b) => Math.Abs(a - b)).Max() > 0.1f);
    }
}
