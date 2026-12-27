using System.Text.Json;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>
/// Config and tensor inventory checks for the upstream Kandinsky ImageSR 2.0 Flash GGUF.
/// The schema and names follow kandinskylab/Kandinsky-ImageSR-2.0-Flash's transformer config
/// and quantization exporter (reviewed at upstream commit f8119222e190be41486adda7c5153751c198ff39).
/// This is metadata validation only, not a model loader.
/// </summary>
internal static class KandinskyImageSrGguf
{
    internal const string Architecture = "kandinsky-imagesr";
    internal const string TransformerConfigMetadataKey = "kandinsky-imagesr.transformer_config";

    internal sealed record Config(
        int ModelDim,
        int FeedForwardDim,
        int TimeDim,
        int InVisualDim,
        int OutVisualDim,
        int NumVisualBlocks,
        int BakedLatentSize,
        int[] AxesDims,
        int[] PatchSize,
        int[] FlashHeads,
        int[] FlashFeedForwardDims,
        double[] BakedTimesteps);

    internal sealed record TensorExpectation(string Name, long[] Dimensions, DType? RequiredDType, string Role);

    internal sealed record Inventory(Config Config, IReadOnlyList<TensorExpectation> Tensors)
    {
        /// <summary>The current Stingray diffusion path has no Kandinsky mixed-precision state loader.</summary>
        internal void EnsureLoadableByCurrentRuntime()
            => throw new NotSupportedException(
                "Kandinsky ImageSR GGUF inventory is valid, but full loading is not implemented. " +
                "The model requires Q8_0 visual-block linear weights plus Float16/Float32 embeddings, " +
                "biases, modulation tables, time embeddings, and bridge/output tensors.");
    }

    internal static Config ParseConfig(string json)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        JsonElement root = document.RootElement;
        if (root.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("Kandinsky transformer config must be a JSON object.");

        int modelDim = RequiredInt(root, "model_dim");
        int ffDim = RequiredInt(root, "ff_dim");
        int timeDim = RequiredInt(root, "time_dim");
        int inVisualDim = RequiredInt(root, "in_visual_dim");
        int outVisualDim = RequiredInt(root, "out_visual_dim");
        int blocks = RequiredInt(root, "num_visual_blocks");
        int bakedLatentSize = RequiredInt(root, "baked_latent_size");
        int[] axes = RequiredIntArray(root, "axes_dims");
        int[] patch = RequiredIntArray(root, "patch_size");
        double[] bakedTimesteps = RequiredNumberArray(root, "baked_timesteps");
        int[][] layout = RequiredPairArray(root, "flash_layout");

        RequireString(root, "attention_type", "regular");
        RequireBoolean(root, "visual_cond", false);
        RequireBoolean(root, "baked_visual_modulation", true);
        if (modelDim != 2560 || ffDim != 10240 || timeDim != 512 || inVisualDim != 16 ||
            outVisualDim != 16 || blocks != 47 || bakedLatentSize != 128 ||
            !axes.SequenceEqual([32, 48, 48]) || !patch.SequenceEqual([1, 2, 2]))
            throw new InvalidDataException("Transformer config is not the supported Kandinsky ImageSR 2.0 Flash shape.");
        if (axes.Any(v => v <= 0) || axes.Sum() != 128)
            throw new InvalidDataException("Kandinsky axes_dims must be positive and sum to the 128-dimension rotary head size.");
        if (layout.Length != blocks || layout.Any(pair => pair[0] <= 0 || pair[1] <= 0 || pair[0] * 128L > modelDim))
            throw new InvalidDataException("Kandinsky flash_layout must contain one valid [heads, feed-forward width] pair per visual block.");

        return new Config(modelDim, ffDim, timeDim, inVisualDim, outVisualDim, blocks, bakedLatentSize,
            axes, patch, layout.Select(pair => pair[0]).ToArray(), layout.Select(pair => pair[1]).ToArray(), bakedTimesteps);
    }

    internal static Inventory ValidateIndex(GgufIndex index)
    {
        if (!index.Metadata.TryGetValue("general.architecture", out object? architecture) ||
            architecture is not string architectureName || !StringComparer.Ordinal.Equals(architectureName, Architecture))
            throw new InvalidDataException($"GGUF general.architecture must be '{Architecture}'.");
        if (!index.Metadata.TryGetValue(TransformerConfigMetadataKey, out object? rawConfig) || rawConfig is not string configJson)
            throw new InvalidDataException($"GGUF is missing string metadata '{TransformerConfigMetadataKey}'.");

        Config config = ParseConfig(configJson);
        IReadOnlyList<TensorExpectation> expected = CreateTensorInventory(config);
        var actualByName = new Dictionary<string, GgufTensorInfo>(StringComparer.Ordinal);
        foreach (GgufTensorInfo tensor in index.Tensors)
            if (!actualByName.TryAdd(tensor.Name, tensor))
                throw new InvalidDataException($"GGUF contains duplicate tensor name '{tensor.Name}'.");

        foreach (TensorExpectation tensor in expected)
        {
            if (!actualByName.TryGetValue(tensor.Name, out GgufTensorInfo actual))
                throw new InvalidDataException($"GGUF is missing required tensor '{tensor.Name}'.");
            if (actual.NDimensions != tensor.Dimensions.Length || !actual.Dimensions.SequenceEqual(tensor.Dimensions))
                throw new InvalidDataException($"GGUF tensor '{tensor.Name}' has dimensions [{string.Join(",", actual.Dimensions)}], expected [{string.Join(",", tensor.Dimensions)}].");
            if (tensor.RequiredDType is DType required && actual.DType != required)
                throw new InvalidDataException($"GGUF tensor '{tensor.Name}' has dtype {actual.DType}, expected {required} for {tensor.Role}.");
            if (tensor.RequiredDType is null && actual.DType is not (DType.Float16 or DType.Float32))
                throw new InvalidDataException($"GGUF tensor '{tensor.Name}' uses unsupported non-linear dtype {actual.DType}; expected Float16 or Float32.");
        }
        if (actualByName.Count != expected.Count)
        {
            string extra = actualByName.Keys.Except(expected.Select(t => t.Name), StringComparer.Ordinal).FirstOrDefault() ?? "unknown";
            throw new InvalidDataException($"GGUF contains unexpected tensor '{extra}'.");
        }
        return new Inventory(config, expected);
    }

    internal static IReadOnlyList<TensorExpectation> CreateTensorInventory(Config config)
    {
        var result = new List<TensorExpectation>(config.NumVisualBlocks * 10 + 9);
        void Add(string name, DType? dtype, string role, params long[] dims)
            => result.Add(new TensorExpectation(name, dims, dtype, role));

        int model = config.ModelDim;
        int timesteps = config.BakedTimesteps.Length;
        int patchValues = config.PatchSize.Aggregate(1, (total, value) => checked(total * value));
        Add("visual_embeddings.in_layer.weight", null, "embedding", (long)patchValues * config.InVisualDim, model);
        Add("visual_embeddings.in_layer.bias", null, "bias", model);
        for (int i = 0; i < config.NumVisualBlocks; i++)
        {
            string prefix = $"visual_transformer_blocks.{i}";
            int heads = config.FlashHeads[i];
            int ff = config.FlashFeedForwardDims[i];
            int attentionWidth = checked(heads * 128);
            Add($"{prefix}.visual_modulation_table", null, "modulation table", 6L * model, timesteps);
            Add($"{prefix}.xattn_bias_table", null, "attention bias table", model, timesteps);
            Add($"{prefix}.self_attention.qkv.weight", DType.Q8_0, "quantized linear weight", model, 3L * attentionWidth);
            Add($"{prefix}.self_attention.qkv.bias", null, "linear bias", 3L * attentionWidth);
            Add($"{prefix}.self_attention.query_norm.weight", null, "normalization weight", 128);
            Add($"{prefix}.self_attention.key_norm.weight", null, "normalization weight", 128);
            Add($"{prefix}.self_attention.out_layer.weight", DType.Q8_0, "quantized linear weight", attentionWidth, model);
            Add($"{prefix}.self_attention.out_layer.bias", null, "linear bias", model);
            Add($"{prefix}.feed_forward.in_layer.weight", DType.Q8_0, "quantized linear weight", model, ff);
            Add($"{prefix}.feed_forward.out_layer.weight", DType.Q8_0, "quantized linear weight", ff, model);
        }
        Add("bridge.weight", null, "bridge weight", model, model);
        Add("bridge_bias", null, "bridge bias", model);
        Add("out_layer.modulation.out_layer.weight", null, "output modulation weight", config.TimeDim, 2L * model);
        Add("out_layer.modulation.out_layer.bias", null, "output modulation bias", 2L * model);
        Add("out_layer.out_layer.weight", null, "output projection", model, (long)patchValues * config.OutVisualDim);
        Add("out_layer.out_layer.bias", null, "output bias", (long)patchValues * config.OutVisualDim);
        Add("time_embed_table", null, "time embedding table", config.TimeDim, timesteps);
        return result;
    }

    private static int RequiredInt(JsonElement root, string name)
        => root.TryGetProperty(name, out JsonElement value) && value.TryGetInt32(out int result) && result > 0
            ? result : throw new InvalidDataException($"Kandinsky transformer config requires positive integer '{name}'.");

    private static int[] RequiredIntArray(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException($"Kandinsky transformer config requires integer array '{name}'.");
        int[] result = value.EnumerateArray().Select(item => item.TryGetInt32(out int number) ? number : -1).ToArray();
        if (result.Length == 0 || result.Any(item => item <= 0))
            throw new InvalidDataException($"Kandinsky transformer config requires positive integer values in '{name}'.");
        return result;
    }

    private static double[] RequiredNumberArray(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException($"Kandinsky transformer config requires numeric array '{name}'.");
        double[] numbers = value.EnumerateArray().Select(item => item.TryGetDouble(out double number) ? number : double.NaN).ToArray();
        if (numbers.Length == 0 || numbers.Any(item => !double.IsFinite(item) || item <= 0))
            throw new InvalidDataException($"Kandinsky transformer config requires positive finite values in '{name}'.");
        return numbers;
    }

    private static int[][] RequiredPairArray(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException($"Kandinsky transformer config requires pair array '{name}'.");
        var pairs = new List<int[]>();
        foreach (JsonElement pair in value.EnumerateArray())
        {
            if (pair.ValueKind != JsonValueKind.Array || pair.GetArrayLength() != 2)
                throw new InvalidDataException($"Each '{name}' entry must be [heads, feed-forward width].");
            int[] values = pair.EnumerateArray().Select(item => item.TryGetInt32(out int number) ? number : -1).ToArray();
            if (values.Any(item => item <= 0))
                throw new InvalidDataException($"Each '{name}' pair must contain positive integers.");
            pairs.Add(values);
        }
        return pairs.ToArray();
    }

    private static void RequireString(JsonElement root, string name, string expected)
    {
        if (!root.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.String || value.GetString() != expected)
            throw new InvalidDataException($"Kandinsky transformer config requires '{name}' = '{expected}'.");
    }

    private static void RequireBoolean(JsonElement root, string name, bool expected)
    {
        if (!root.TryGetProperty(name, out JsonElement value) || value.ValueKind is not (JsonValueKind.True or JsonValueKind.False) || value.GetBoolean() != expected)
            throw new InvalidDataException($"Kandinsky transformer config requires '{name}' = {expected.ToString().ToLowerInvariant()}.");
    }
}
