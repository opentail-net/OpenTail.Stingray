using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.KandinskyImageSR;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyImageSrGgufTests
{
    private static string ConfigJson(int? modelDim = null, bool includeModelDim = true)
    {
        string layout = string.Join(",", Enumerable.Repeat("[12,1280]", 47));
        return $$"""
            {
              "attention_type":"regular",
              {{(includeModelDim ? $"\"model_dim\":{modelDim ?? 2560}," : "")}}
              "ff_dim":10240,"time_dim":512,"in_visual_dim":16,"out_visual_dim":16,
              "num_visual_blocks":47,"baked_latent_size":128,
              "axes_dims":[32,48,48],"patch_size":[1,2,2],"visual_cond":false,
              "baked_visual_modulation":true,
              "baked_timesteps":[0.005,0.01],"flash_layout":[{{layout}}]
            }
            """;
    }

    private static GgufIndex ValidIndex(string architecture = KandinskyImageSrGguf.Architecture, bool corruptShape = false)
    {
        var config = KandinskyImageSrGguf.ParseConfig(ConfigJson());
        var tensors = KandinskyImageSrGguf.CreateTensorInventory(config)
            .Select((expected, index) => new GgufTensorInfo(
                expected.Name,
                expected.Dimensions.Length,
                corruptShape && index == 0 ? [expected.Dimensions[0] + 1, expected.Dimensions[1]] : expected.Dimensions,
                expected.RequiredDType ?? DType.Float16,
                (ulong)index))
            .ToArray();
        return new GgufIndex(
            new GgufHeader(0, 3, (ulong)tensors.Length, 2),
            new Dictionary<string, object>
            {
                ["general.architecture"] = architecture,
                [KandinskyImageSrGguf.TransformerConfigMetadataKey] = ConfigJson()
            },
            tensors,
            [0]);
    }

    [Fact]
    public void ConfigParser_RejectsMissingRequiredFieldsAndWrongModelShape()
    {
        Assert.Throws<InvalidDataException>(() => KandinskyImageSrGguf.ParseConfig(ConfigJson(includeModelDim: false)));
        Assert.Throws<InvalidDataException>(() => KandinskyImageSrGguf.ParseConfig(ConfigJson(modelDim: 2048)));
    }

    [Fact]
    public void Inventory_ContainsFlashTensorNamesAndPerBlockShapes()
    {
        var config = KandinskyImageSrGguf.ParseConfig(ConfigJson());
        var tensors = KandinskyImageSrGguf.CreateTensorInventory(config);

        Assert.Equal(479, tensors.Count);
        Assert.Contains(tensors, tensor => tensor.Name == "visual_transformer_blocks.0.self_attention.qkv.weight" &&
            tensor.Dimensions.SequenceEqual([2560L, 4608L]) && tensor.RequiredDType == DType.Q8_0);
        Assert.Contains(tensors, tensor => tensor.Name == "visual_transformer_blocks.46.feed_forward.out_layer.weight" &&
            tensor.Dimensions.SequenceEqual([1280L, 2560L]) && tensor.RequiredDType == DType.Q8_0);
        Assert.Contains(tensors, tensor => tensor.Name == "time_embed_table" && tensor.Dimensions.SequenceEqual([512L, 2L]));
    }

    [Fact]
    public void IndexValidator_AcceptsMatchingSyntheticInventory()
    {
        var inventory = KandinskyImageSrGguf.ValidateIndex(ValidIndex());
        Assert.Equal(479, inventory.Tensors.Count);
        Assert.Throws<NotSupportedException>(inventory.EnsureLoadableByCurrentRuntime);
    }

    [Fact]
    public void IndexValidator_RejectsWrongArchitectureAndTensorShapes()
    {
        Assert.Throws<InvalidDataException>(() => KandinskyImageSrGguf.ValidateIndex(ValidIndex("llama")));
        Assert.Throws<InvalidDataException>(() => KandinskyImageSrGguf.ValidateIndex(ValidIndex(corruptShape: true)));
    }

    [Fact]
    public void IndexValidator_RejectsWrongQuantizedLinearDType()
    {
        GgufIndex index = ValidIndex();
        GgufTensorInfo[] tensors = index.Tensors.ToArray();
        int qkv = Array.FindIndex(tensors, tensor => tensor.Name == "visual_transformer_blocks.0.self_attention.qkv.weight");
        tensors[qkv] = tensors[qkv] with { DType = DType.Float16 };
        Assert.Throws<InvalidDataException>(() => KandinskyImageSrGguf.ValidateIndex(index with { Tensors = tensors }));
    }

    [Fact]
    public void RealGguf_OptInValidatesIndexWithoutReadingTensorPayloads()
    {
        string? path = Environment.GetEnvironmentVariable("OPENTAIL_KANDINSKY_IMAGESR_GGUF");
        Assert.SkipUnless(!string.IsNullOrWhiteSpace(path) && File.Exists(path),
            "Set OPENTAIL_KANDINSKY_IMAGESR_GGUF to the official Flash GGUF path to run this metadata-only inventory check.");

        using GgufModel model = GgufModel.Open(path!);
        var index = new GgufIndex(model.Header, model.Metadata, model.Tensors, [0]);
        InventoryCheck(KandinskyImageSrGguf.ValidateIndex(index));

        static void InventoryCheck(KandinskyImageSrGguf.Inventory inventory)
            => Assert.Equal(479, inventory.Tensors.Count);
    }
}
