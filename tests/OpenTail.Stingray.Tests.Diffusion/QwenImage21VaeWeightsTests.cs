using OpenTail.Stingray.Diffusion.QwenImage21;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class QwenImage21VaeWeightsTests
{
    [Theory]
    [InlineData("conv1.weight", "quant_conv.weight")]
    [InlineData("conv2.bias", "post_quant_conv.bias")]
    [InlineData("encoder.conv1.weight", "encoder.conv_in.weight")]
    [InlineData("decoder.head.0.gamma", "decoder.norm_out.gamma")]
    [InlineData("decoder.head.2.weight", "decoder.conv_out.weight")]
    [InlineData("encoder.middle.2.residual.6.bias", "encoder.mid_block.resnets.1.conv2.bias")]
    [InlineData("decoder.middle.1.to_qkv.weight", "decoder.mid_block.attentions.0.to_qkv.weight")]
    [InlineData("encoder.downsamples.2.downsamples.0.shortcut.weight", "encoder.down_blocks.2.resnets.0.conv_shortcut.weight")]
    [InlineData("encoder.downsamples.1.downsamples.2.time_conv.weight", "encoder.down_blocks.1.downsampler.time_conv.weight")]
    [InlineData("decoder.upsamples.4.upsamples.2.residual.3.gamma", "decoder.up_blocks.4.resnets.2.norm2.gamma")]
    [InlineData("decoder.upsamples.2.upsamples.3.resample.1.weight", "decoder.up_blocks.2.upsampler.resample.1.weight")]
    public void MapsWanNamesToDiffusers(string wan, string diffusers) =>
        Assert.Equal(diffusers, QwenImage21VaeWeights.DiffusersName(wan));

    [Fact]
    public void UnknownNamesAreNotMapped() =>
        Assert.Null(QwenImage21VaeWeights.DiffusersName("unrelated.weight"));
}
