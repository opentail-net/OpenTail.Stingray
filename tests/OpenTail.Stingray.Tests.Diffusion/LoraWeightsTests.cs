using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Add-ons (LoRA) worked into a Stable Diffusion checkpoint as its weights are read. Small made-up files.</summary>
public sealed class LoraWeightsTests : IDisposable
{
    private readonly List<string> _files = [];

    public void Dispose() { foreach (string file in _files) File.Delete(file); }

    /// <summary>A file whose tensors hold 1, 2, 3, ... divided by <paramref name="by"/>.</summary>
    private string Write(float by, params (string Name, int[] Shape)[] tensors)
    {
        string path = Flux3TurboTests.WriteSafetensors(null, tensors.Select(t =>
            (t.Name, t.Shape, Flux3TurboTests.Bytes([.. Enumerable.Range(1, t.Shape.Aggregate(1, (a, b) => a * b)).Select(i => i / by)]))));
        _files.Add(path);
        return path;
    }

    private LoraWeights Open(string checkpoint, params LoraFile[] loras) => new(SafetensorsLoader.Open(checkpoint), loras);

    [Theory] // The same layer in the three ways of naming it, and the oldest one.
    [InlineData("lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_out_0", ".lora_down.weight", ".lora_up.weight")]
    [InlineData("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_out_0", ".lora_down.weight", ".lora_up.weight")]
    [InlineData("unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0", ".lora_A.weight", ".lora_B.weight")]
    [InlineData("base_model.model.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0", ".lora_A.weight", ".lora_B.weight")]
    [InlineData("unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0", ".lora.down.weight", ".lora.up.weight")]
    [InlineData("unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.processor.to_out", "_lora.down.weight", "_lora.up.weight")]
    public void AMatrix_GetsTheProductOfItsPair_HoweverItIsNamed(string layer, string down, string up)
    {
        const string name = "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_out.0.weight", other = "model.diffusion_model.out.2.weight";
        string checkpoint = Write(1f, (name, [2, 3]), (other, [2, 2]));
        string lora = Write(10f, (layer + down, [1, 3]), (layer + up, [2, 1]));

        using var weights = Open(checkpoint, new LoraFile(lora, 0.5f));

        // up [0.1, 0.2] x down [0.1, 0.2, 0.3], at half strength.
        float[] expected = [1.005f, 2.01f, 3.015f, 4.01f, 5.02f, 6.03f];
        Assert.All(weights.ReadF32(name).Zip(expected), p => Assert.Equal(p.Second, p.First, 5));
        Assert.Equal([1f, 2f, 3f, 4f], weights.ReadF32(other));
        Assert.False(weights.TryGetRaw(name, out _, out _, out _, out _, out _)); // The bytes in the file are not the weight any more.
    }

    [Fact]
    public void Alpha_ScalesThePair_AndTwoAddOnsAddUp()
    {
        const string name = "cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight", layer = "lora_te_text_model_encoder_layers_0_self_attn_q_proj";
        string checkpoint = Write(1f, (name, [2, 2]));
        // Rank 2; alpha is 1, so the pair counts half: up [[1, 2], [3, 4]] x down [[1, 2], [3, 4]] = [[7, 10], [15, 22]].
        string lora = Write(1f, (layer + ".lora_down.weight", [2, 2]), (layer + ".lora_up.weight", [2, 2]), (layer + ".alpha", []));

        using var weights = Open(checkpoint, new LoraFile(lora), new LoraFile(lora, -0.5f));

        Assert.Equal([1 + 7 / 4f, 2 + 10 / 4f, 3 + 15 / 4f, 4 + 22 / 4f], weights.ReadF32(name));
    }

    [Fact]
    public void AConvolution_IsTreatedAsAMatrixOfItsKernels()
    {
        const string name = "model.diffusion_model.output_blocks.2.1.conv.weight", layer = "lora_unet_up_blocks_0_upsamplers_0_conv";
        string checkpoint = Write(1f, (name, [2, 1, 3, 3])), lora = Write(1f, (layer + ".lora_down.weight", [1, 1, 3, 3]), (layer + ".lora_up.weight", [2, 1, 1, 1]));

        using var weights = Open(checkpoint, new LoraFile(lora));

        Assert.Equal(Enumerable.Range(1, 18).Select(i => (float)(i <= 9 ? i + i : i + 2 * (i - 9))), weights.ReadF32(name));
    }

    [Fact]
    public void OpenClip_KeepsQueryKeyAndValueInOneMatrix_EachGetsItsThird()
    {
        const string name = "conditioner.embedders.1.model.transformer.resblocks.3.attn.in_proj_weight", layer = "lora_te2_text_model_encoder_layers_3_self_attn_k_proj";
        string checkpoint = Write(1f, (name, [6, 2])), lora = Write(1f, (layer + ".lora_down.weight", [1, 2]), (layer + ".lora_up.weight", [2, 1]));

        using var weights = Open(checkpoint, new LoraFile(lora));

        Assert.Equal([1f, 2, 3, 4, /* key: */ 5 + 1, 6 + 2, 7 + 2, 8 + 4, 9, 10, 11, 12], weights.ReadF32(name));
    }

    [Theory]
    [InlineData("input_blocks.0.0", "conv_in")]
    [InlineData("input_blocks.1.0.in_layers.2", "down_blocks.0.resnets.0.conv1")]
    [InlineData("input_blocks.2.1.proj_in", "down_blocks.0.attentions.1.proj_in")]
    [InlineData("input_blocks.3.0.op", "down_blocks.0.downsamplers.0.conv")]
    [InlineData("input_blocks.8.1.transformer_blocks.9.ff.net.0.proj", "down_blocks.2.attentions.1.transformer_blocks.9.ff.net.0.proj")]
    [InlineData("middle_block.0.emb_layers.1", "mid_block.resnets.0.time_emb_proj")]
    [InlineData("middle_block.1.proj_out", "mid_block.attentions.0.proj_out")]
    [InlineData("middle_block.2.out_layers.3", "mid_block.resnets.1.conv2")]
    [InlineData("output_blocks.0.0.skip_connection", "up_blocks.0.resnets.0.conv_shortcut")]
    [InlineData("output_blocks.2.1.conv", "up_blocks.0.upsamplers.0.conv")]
    [InlineData("output_blocks.5.2.conv", "up_blocks.1.upsamplers.0.conv")]
    [InlineData("output_blocks.11.1.proj_in", "up_blocks.3.attentions.2.proj_in")]
    [InlineData("time_embed.2", "time_embedding.linear_2")]
    [InlineData("label_emb.0.0", "add_embedding.linear_1")]
    [InlineData("out.2", "conv_out")]
    public void DiffusersName_IsTheSameLayer(string layer, string diffusers) => Assert.Equal(diffusers, LoraWeights.DiffusersName(layer));

    [Fact]
    public void AnAddOnThatDoesNotFit_IsAnError_NotAWeakerPicture()
    {
        string checkpoint = Write(1f, ("model.diffusion_model.middle_block.1.proj_in.weight", [4, 4]));
        const string layer = "lora_unet_mid_block_attentions_0_proj_in", elsewhere = "lora_unet_mid_block_attentions_7_proj_in";

        Assert.Contains("another model", Problem((layer + ".lora_down.weight", [1, 6]), (layer + ".lora_up.weight", [6, 1])), StringComparison.Ordinal);
        Assert.Contains("another model", Problem((elsewhere + ".lora_down.weight", [1, 4]), (elsewhere + ".lora_up.weight", [4, 1])), StringComparison.Ordinal);
        Assert.Contains("only 1 of its 2 parts", Problem((layer + ".lora_down.weight", [1, 4]), (layer + ".lora_up.weight", [4, 1]),
            (elsewhere + ".lora_down.weight", [1, 4]), (elsewhere + ".lora_up.weight", [4, 1])), StringComparison.Ordinal);
        Assert.Contains("not a LoRA", Problem(("model.weight", [2, 2])), StringComparison.Ordinal);
        Assert.Contains("damaged", Problem((layer + ".lora_down.weight", [1, 4])), StringComparison.Ordinal);
        Assert.Contains("not supported", Problem((layer + ".hada_w1_a", [1, 4])), StringComparison.Ordinal);

        string Problem(params (string, int[])[] tensors)
        {
            string lora = Write(1f, tensors);
            using var file = SafetensorsLoader.Open(checkpoint);
            return Assert.ThrowsAny<Exception>(() => new LoraWeights(file, [new LoraFile(lora)])).Message;
        }
    }

    [Theory]
    [InlineData("style.safetensors", "style.safetensors", 1f)]
    [InlineData("style.safetensors:0.8", "style.safetensors", 0.8f)]
    [InlineData(@"C:\models\style.safetensors", @"C:\models\style.safetensors", 1f)]
    [InlineData(@"C:\models\style.safetensors:-1", @"C:\models\style.safetensors", -1f)]
    public void Parse_TakesAStrengthAfterTheLastColon(string text, string path, float strength) => Assert.Equal(new LoraFile(path, strength), LoraFile.Parse(text));
}
