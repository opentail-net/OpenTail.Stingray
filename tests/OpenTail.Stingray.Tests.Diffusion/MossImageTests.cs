using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.GatedBlocks;
using OpenTail.Stingray.Diffusion.MossImage;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>MOSS-Image without its files.</summary>
public sealed class MossImageTests
{
    private static GatedBlockShape Shape(params string[] qkv) => new("b", 1, Hidden: 8, Heads: 2, HeadDim: 8, MlpHidden: 4, RotaryPairs: 4, 1e-6f, qkv, "out", ["up"], "down", null, null, QkvByHead: false, Bias: false, BlockGate.Situ);

    [Theory]
    [InlineData("MOSS-Image-SFT-Q4_K_M.gguf", true)]
    [InlineData("moss_image_sft.gguf", true)]
    [InlineData("MOSS-TTS.gguf", false)]
    public void IsMossImageFile_GoesByTheName(string name, bool expected) => Assert.Equal(expected, MossImagePipeline.IsMossImageFile(name));

    /// <summary>The prompt stands trimmed in a turn that ends where the reader would start to think.</summary>
    [Fact]
    public void Render_IsOneTurnUpToTheThinking() =>
        Assert.Equal("<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n<think>\n", MossImageTextConditioning.Render("  a cat\n"));

    /// <summary>With a product for each, the rows of queries, keys and values are counted from the start of their own.</summary>
    [Fact]
    public void RowsOf_CountFromTheStartOfTheirOwnProduct()
    {
        GatedBlockShape joint = Shape("qkv"), single = Shape("q", "k", "v");
        int inner = joint.Inner;
        for (int part = 0; part < 3; part++)
            Assert.Equal(joint.RowsOf(part).Select(row => row - part * inner), single.RowsOf(part));
        Assert.Equal(("qkv", "k"), (joint.ProductOf(GatedBlockShape.Keys), single.ProductOf(GatedBlockShape.Keys)));
    }

    /// <summary>
    /// Two blocks with an add-on for every product, on the processor and on the chip, against the same blocks with the changes worked into their matrices.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Blocks_WithAnAddOn_AreTheBlocksWithChangedMatrices(bool onTheChip)
    {
        const int hidden = 256, head = 64, mlp = 512;
        AddOnBlocks.Check(prefix => new(prefix, 2, hidden, hidden / head, head, mlp, head / 2, 1e-6f, ["q", "k", "v"], "o", ["up_gate"], "down", null, null, QkvByHead: false, Bias: false, BlockGate.Situ),
            shape => shape.Layers(), layer => "diffusion_model." + layer.Name, onTheChip);
    }

    private static float Situ(double value, double gate) => (float)(25 * Math.Tanh(value / 25) * 4 * Math.Tanh(gate / 4) / (1 + Math.Exp(-gate)));

    [Fact]
    public void Gated_LimitsBothHalves()
    {
        float[] value = [1f, -60f, 1000f, 3f], gate = [2f, 5f, 500f, -500f], result = new float[4];
        float[] expected = [.. value.Zip(gate, (v, g) => Situ(v, g))];
        Shape("qkv").Gated(value, gate, result);
        Assert.Equal(expected, result, (a, b) => MathF.Abs(a - b) < 1e-4f);
        Assert.Equal((100f, 0f), (result[2], MathF.Abs(result[3])));
    }

    [Fact]
    public void Gated_IsTheSameOnTheChip()
    {
        VulkanBackend? made = null;
        try { made = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"no Vulkan device: {ex.Message}"); }
        using var device = made!;
        const int rows = 37, mlp = 256;
        var random = new Random(7);
        float[] input = [.. Enumerable.Range(0, rows * 2 * mlp).Select(i => (random.NextSingle() * 2 - 1) * (i % 50 == 0 ? 2000f : 12f))];
        using var from = device.Upload(input, TensorShape.D2(rows, 2 * mlp));
        using var to = device.Allocate(TensorShape.D2(rows, mlp));
        device.SituGateMul(to, from, rows, mlp);
        device.Synchronize();
        var result = new float[rows * mlp];
        device.Download(to, result);
        for (int row = 0; row < rows; row++)
            for (int i = 0; i < mlp; i++)
                Assert.Equal(Situ(input[2 * row * mlp + i], input[(2 * row + 1) * mlp + i]), result[row * mlp + i], 2e-3f);
    }
}
