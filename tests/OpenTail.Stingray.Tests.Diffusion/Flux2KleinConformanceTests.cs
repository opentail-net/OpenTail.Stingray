using System.Linq;
using OpenTail.Stingray.Diffusion.Flux2;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Locks the FLUX.2 Klein 4B preset to the values in black-forest-labs/FLUX.2-klein-4B transformer/config.json
// (diffusers Flux2Transformer2DModel, downloaded 2026-11-30). No weights needed: this runs on every machine.
public sealed class Flux2KleinConformanceTests
{
    [Fact]
    public void Klein4B_MatchesTransformerConfig()
    {
        var p = Flux2Params.Klein4B;
        Assert.Equal(128, p.HeadDim);                  // attention_head_dim 128
        Assert.Equal(24, p.NumHeads);                  // num_attention_heads 24
        Assert.Equal(3072, p.HiddenSize);              // 24 * 128
        Assert.Equal(5, p.DepthDoubleBlocks);          // num_layers 5
        Assert.Equal(20, p.DepthSingleBlocks);         // num_single_layers 20
        Assert.Equal(7680, p.ContextInDim);            // joint_attention_dim 7680 = 3 x 2560 (Qwen3-4B taps)
        Assert.Equal(3.0f, p.MlpRatio);                // mlp_ratio 3.0
        Assert.False(p.GuidanceEmbed);                 // guidance_embeds false
        Assert.Equal(128, p.InChannels);
        Assert.Equal(128, p.OutChannels);
        Assert.Equal(2000f, p.Theta);                  // rope_theta 2000
        Assert.Equal(new[] { 32, 32, 32, 32 }, p.AxesDim); // axes_dims_rope, summing to head_dim 128
        Assert.Equal(p.HeadDim, p.AxesDim.Sum());
        Assert.False(p.QkvBias);
    }

    [Fact]
    public void Klein9B_IsToldFromThe4BByItsBlocks()
    {
        Assert.Same(Flux2Params.Klein4B, Flux2Params.KleinOf(new NamesOnly("single_blocks.19.linear1.weight")));
        var p = Flux2Params.KleinOf(new NamesOnly("single_blocks.20.linear1.weight"));
        Assert.Same(Flux2Params.Klein9B, p);
        Assert.Equal(128, p.HeadDim);
        Assert.Equal(3 * 4096, p.ContextInDim);
        Assert.Equal((8, 24), (p.DepthDoubleBlocks, p.DepthSingleBlocks));
        Assert.False(p.GuidanceEmbed);
    }

    private sealed class NamesOnly(string name) : OpenTail.Stingray.Core.IWeightLoader
    {
        public bool Contains(string n) => n == name;
        public float[] ReadF32(string n) => throw new NotSupportedException();
        public bool TryGetRaw(string n, out nint data, out long bytes, out OpenTail.Stingray.Core.DType type, out int rows, out int cols) =>
            throw new NotSupportedException();
        public void Dispose() { }
    }

    [Fact]
    public void Klein4B_IsNotTheDevLayout()
    {
        // The dev preset is 6144 wide with 48 heads and guidance on; Klein must differ in each of those.
        var dev = new Flux2Params();
        Assert.NotEqual(dev.HiddenSize, Flux2Params.Klein4B.HiddenSize);
        Assert.NotEqual(dev.NumHeads, Flux2Params.Klein4B.NumHeads);
        Assert.NotEqual(dev.GuidanceEmbed, Flux2Params.Klein4B.GuidanceEmbed);
    }
}
