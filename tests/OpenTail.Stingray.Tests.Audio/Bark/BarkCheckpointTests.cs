using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>
/// Bark stage B1 (docs/3-product-and-runtime/2026-12-18-bark-tts-plan.md): the suno/bark-small pytorch_model.bin read by the
/// torch reader gives the tensor layout the config describes. Skips visibly unless the file is present (or
/// <c>STINGRAY_BARK_BIN</c> points at it).
/// </summary>
public sealed class BarkCheckpointTests
{
    private static Dictionary<string, TorchTensor> Read()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_BARK_BIN") ?? @"F:\_models\tts\bark-small\pytorch_model.bin";
        Assert.SkipUnless(File.Exists(path), "Bark checkpoint not found (set STINGRAY_BARK_BIN).");
        return TorchCheckpointReader.Read(path);
    }

    [Fact]
    public void Checkpoint_HasThreeGptStagesAndTheEncodecCodec()
    {
        var t = Read();
        // Each causal stage: 12 blocks x 7 tensors (no biases) + embeddings, final norm and head.
        Assert.Equal(12 * 7, t.Keys.Count(k => k.StartsWith("semantic.layers.", StringComparison.Ordinal)));
        Assert.Equal(12 * 7, t.Keys.Count(k => k.StartsWith("coarse_acoustics.layers.", StringComparison.Ordinal)));
        // The fine stage: 12 blocks x 8 tensors (layer norms carry biases).
        Assert.Equal(12 * 8, t.Keys.Count(k => k.StartsWith("fine_acoustics.layers.", StringComparison.Ordinal)));
        Assert.Contains(t.Keys, k => k.StartsWith("codec_model.decoder.", StringComparison.Ordinal));
        Assert.Contains(t.Keys, k => k.StartsWith("codec_model.encoder.", StringComparison.Ordinal));
    }

    [Fact]
    public void Checkpoint_ShapesMatchTheConfig()
    {
        var t = Read();
        Assert.Equal([129600, 768], t["semantic.input_embeds_layer.weight"].Shape);
        Assert.Equal([10048, 768], t["semantic.lm_head.weight"].Shape);
        Assert.Equal([12096, 768], t["coarse_acoustics.input_embeds_layer.weight"].Shape);
        Assert.Equal([12096, 768], t["coarse_acoustics.lm_head.weight"].Shape);
        Assert.Equal([1024, 768], t["fine_acoustics.position_embeds_layer.weight"].Shape);
        for (int c = 0; c < 8; c++)
            Assert.Equal([1056, 768], t[$"fine_acoustics.input_embeds_layers.{c}.weight"].Shape);
        for (int c = 0; c < 7; c++)
            Assert.Equal([1056, 768], t[$"fine_acoustics.lm_heads.{c}.weight"].Shape);
        Assert.Equal([3072, 768], t["semantic.layers.0.mlp.in_proj.weight"].Shape);
        Assert.Equal([2304, 768], t["semantic.layers.0.attn.att_proj.weight"].Shape);
    }

    [Fact]
    public void Checkpoint_CausalMaskBuffersReadAsBooleanValues()
    {
        // The causal stages store a lower-triangular mask as a torch bool buffer; it must read as 0/1 values.
        var t = Read();
        var mask = t["semantic.layers.0.attn.bias"];
        Assert.Equal([1, 1, 1024, 1024], mask.Shape);
        Assert.Equal(1f, mask.Data[0]);                // position (0,0) is visible
        Assert.Equal(0f, mask.Data[1]);                // position (0,1) is masked
        Assert.True(mask.Data.All(v => v == 0f || v == 1f));
    }

    [Fact]
    public void Checkpoint_CodecHasThirtyTwoQuantizerLevelsOfTheEncodecCodebookShape()
    {
        var t = Read();
        int levels = t.Keys.Count(k => k.StartsWith("codec_model.quantizer.layers.", StringComparison.Ordinal) && k.EndsWith(".codebook.embed", StringComparison.Ordinal));
        Assert.Equal(32, levels);
        Assert.Equal([1024, 128], t["codec_model.quantizer.layers.0.codebook.embed"].Shape);
    }
}
