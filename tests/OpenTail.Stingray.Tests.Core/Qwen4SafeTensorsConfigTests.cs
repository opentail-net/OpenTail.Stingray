using System.Text.Json;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4SafeTensorsConfigTests(ITestOutputHelper output)
{
    [Fact]
    public void OfficialSafeTensorsLogitsAgreeWithQuantizedGguf()
    {
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && HasAllShards(directory),
            "Set STINGRAY_Q4E_TEST_SAFETENSORS to the complete official checkpoint.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var gguf = GgufModel.Open(path!);
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
        var nativeHp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, layers);
        var ggufHp = Qwen4ExpHyperparams.FromMetadata(gguf.Metadata, Convert.ToInt32(gguf.Metadata["qwen4exp.block_count"]));
        using var a = new Qwen4ExpForwardPass(native, nativeHp, Qwen4ExpTensorSet.Load(native, nativeHp, layers), maxContextLength: 64);
        using var b = new Qwen4ExpForwardPass(gguf, ggufHp, Qwen4ExpTensorSet.Load(gguf, ggufHp, ggufHp.NumLayer), maxContextLength: 64);
        var tokens = GgufTokenizer.FromGgufModel(gguf).Encode("Hello, world!").ToArray();
        Assert.NotEmpty(tokens);
        int Compare(ReadOnlySpan<float> x, ReadOnlySpan<float> y, string stage)
        {
            Assert.Equal(y.Length, x.Length);
            double dot = 0, xx = 0, yy = 0;
            int xMax = 0, yMax = 0;
            for (int i = 0; i < x.Length; i++)
            {
                dot += (double)x[i] * y[i]; xx += (double)x[i] * x[i]; yy += (double)y[i] * y[i];
                if (x[i] > x[xMax]) xMax = i;
                if (y[i] > y[yMax]) yMax = i;
            }
            double cosine = dot / Math.Sqrt(xx * yy);
            output.WriteLine($"{stage} native/GGUF logit cosine {cosine:F6}, argmax {xMax}/{yMax}");
            Assert.True(double.IsFinite(cosine) && cosine > 0.98, $"{stage} logit cosine against Q4_K_M GGUF: {cosine:F6}");
            return yMax;
        }
        int next = Compare(a.Prefill(tokens), b.Prefill(tokens), "prefill");
        for (int step = 0; step < 2; step++)
            next = Compare(a.Forward(next, tokens.Length + step), b.Forward(next, tokens.Length + step), $"decode {step}");
    }

    internal static bool HasAllShards(string directory)
    {
        string index = Path.Combine(directory, "model.safetensors.index.json");
        if (!File.Exists(index)) return false;
        using var json = JsonDocument.Parse(File.ReadAllBytes(index));
        if (!json.RootElement.TryGetProperty("weight_map", out var map) || map.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("SafeTensors index has no weight map.");
        var shards = map.EnumerateObject().Select(p => p.Value.GetString()
            ?? throw new InvalidDataException("Invalid SafeTensors shard name.")).Distinct(StringComparer.Ordinal).ToArray();
        return shards.Length > 0 && shards.All(name => File.Exists(Path.Combine(directory, name)));
    }

    [Fact]
    public void CheckpointReadinessRequiresEveryIndexedShard()
    {
        string directory = Path.Combine(Path.GetTempPath(), "stingray-shards-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            Assert.False(HasAllShards(directory));
            File.WriteAllText(Path.Combine(directory, "model.safetensors.index.json"),
                """{"weight_map":{"a":"first.safetensors","b":"last.safetensors","c":"first.safetensors"}}""");
            File.WriteAllText(Path.Combine(directory, "last.safetensors"), "");
            Assert.False(HasAllShards(directory));
            File.WriteAllText(Path.Combine(directory, "first.safetensors"), "");
            Assert.True(HasAllShards(directory));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void OfficialTensorShapesAgreeWithGgufWhereLayoutsMatch()
    {
        string? headers = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_HEADERS");
        Assert.SkipUnless(headers is not null && File.Exists(headers), "Set STINGRAY_Q4E_TEST_HEADERS to the checkpoint header manifest.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var model = GgufModel.Open(path!);
        var gguf = model.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        using var json = JsonDocument.Parse(File.ReadAllBytes(headers!));
        var missing = new List<string>();
        var mismatches = new List<string>();
        int compared = 0;
        foreach (var shard in json.RootElement.EnumerateObject())
        foreach (var item in shard.Value.EnumerateObject())
        foreach (var mapping in Qwen4SafeTensorsNames.Map(item.Name, 512))
        {
            if (!gguf.TryGetValue(mapping.Target, out var target))
            {
                string name = mapping.Target;
                string? alternate = null;
                foreach (var (suffix, merged) in new (string, string)[] {
                    ("hc_attn_down.weight", "hc_attn_down_inject.weight"), ("hc_attn_inject.weight", "hc_attn_down_inject.weight"),
                    ("hc_ffn_down.weight", "hc_ffn_down_inject.weight"), ("hc_ffn_inject.weight", "hc_ffn_down_inject.weight"),
                    ("attn_qkv.weight", "attn_qkv_gate.weight"), ("attn_gate.weight", "attn_qkv_gate.weight"),
                    ("ssm_beta.weight", "ssm_beta_alpha.weight"), ("ssm_alpha.weight", "ssm_beta_alpha.weight"),
                    ("ffn_gate_up_exps.weight", "ffn_gate_exps.weight") })
                    if (name.EndsWith(suffix, StringComparison.Ordinal))
                        alternate = name[..^suffix.Length] + merged;
                if (alternate is null || !gguf.TryGetValue(alternate, out target))
                    missing.Add(name);
                continue;
            }
            int[] shape = item.Value.GetProperty("shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            if (mapping.RowCount != 0) shape[0] = mapping.RowCount < 0 ? shape[0] - mapping.FirstRow : mapping.RowCount;
            if (item.Name.EndsWith(".conv1d.weight", StringComparison.Ordinal) && shape.Length == 3 && shape[1] == 1)
                shape = [shape[0], shape[2]];
            if (item.Name.EndsWith(".shared_expert_gate.weight", StringComparison.Ordinal) && shape.Length == 2 && shape[0] == 1)
                shape = [shape[1]];
            var dims = shape.Reverse().Select(v => (long)v).ToArray();
            if (!dims.SequenceEqual(target.Dimensions))
                mismatches.Add($"{mapping.Target}: [{string.Join(",", dims)}] vs [{string.Join(",", target.Dimensions)}]");
            compared++;
        }
        Assert.True(compared > 500, $"Only {compared} tensors compared.");
        Assert.True(missing.Count == 0 && mismatches.Count == 0,
            $"Missing ({missing.Count}): {string.Join(", ", missing.Take(25))}; shape mismatches ({mismatches.Count}): {string.Join(", ", mismatches.Take(15))}");
    }

    [Fact]
    public void OfficialTokenizerMatchesGgufOnRepresentativeText()
    {
        string? config = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_CONFIG");
        Assert.SkipUnless(config is not null && File.Exists(config), "Set STINGRAY_Q4E_TEST_CONFIG to the official config.json.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        var result = HuggingFaceTokenizerSource.Load(Path.GetDirectoryName(config!)!);
        Assert.True(result.IsUsable, string.Join("; ", result.Rejections));
        Assert.False(string.IsNullOrWhiteSpace(result.Source!.ChatTemplate));
        var native = GgufTokenizer.FromSource(result.Source!);
        using var model = GgufModel.Open(path!);
        var gguf = GgufTokenizer.FromGgufModel(model);
        foreach (string text in new[] { "Hello, world!", "The quick brown fox jumps over the lazy dog.", "你好，世界！", "café 123\nsecond line", "Привет, мир!" })
            Assert.Equal(gguf.Encode(text), native.Encode(text));
    }

    [Fact]
    public void OfficialTensorNamesMapToUniqueRuntimeNames()
    {
        string? config = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_CONFIG");
        Assert.SkipUnless(config is not null && File.Exists(config), "Set STINGRAY_Q4E_TEST_CONFIG to the official config.json.");
        using var json = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Path.GetDirectoryName(config!)!, "model.safetensors.index.json")));
        var names = new HashSet<string>(StringComparer.Ordinal);
        int mapped = 0;
        foreach (var item in json.RootElement.GetProperty("weight_map").EnumerateObject())
        {
            var mappings = Qwen4SafeTensorsNames.Map(item.Name, 512);
            if (item.Name.StartsWith("model.language_model.layers.", StringComparison.Ordinal)
                && !item.Name.Contains(".ple.ple_embedding.", StringComparison.Ordinal))
                Assert.NotEmpty(mappings);
            foreach (var mapping in mappings)
            {
                Assert.True(names.Add(mapping.Target), $"Duplicate target: {mapping.Target}");
                mapped++;
            }
        }
        Assert.True(mapped > 500);
    }

    [Fact]
    public void OfficialConfigMatchesCheckpointDimensions()
    {
        string? config = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_CONFIG");
        Assert.SkipUnless(config is not null && File.Exists(config), "Set STINGRAY_Q4E_TEST_CONFIG to the official config.json.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var model = GgufModel.Open(path!);
        var expected = Qwen4ExpHyperparams.FromMetadata(model.Metadata, Convert.ToInt32(model.Metadata["qwen4exp.block_count"]));
        using var json = JsonDocument.Parse(File.ReadAllBytes(config!));
        var metadata = Qwen4SafeTensorsConfig.Read(json.RootElement, expected.PleLayerMultipliers!.ToArray(),
            expected.PleHeadOffsets!.ToArray(), expected.PleHeadVocabSizes!.ToArray());
        var actual = Qwen4ExpHyperparams.FromMetadata(metadata, Convert.ToInt32(metadata["qwen4exp.block_count"]));
        Assert.Equal(expected.EmbedDim, actual.EmbedDim);
        Assert.Equal(expected.NumLayer - expected.NumLayerNextn, actual.NumLayer);
        Assert.Equal(expected.NumHeads, actual.NumHeads);
        Assert.Equal(expected.NumHeadsKv, actual.NumHeadsKv);
        Assert.Equal(expected.HeadDim, actual.HeadDim);
        Assert.Equal(expected.SsmInnerSize, actual.SsmInnerSize);
        Assert.Equal(expected.SsmStateSize, actual.SsmStateSize);
        Assert.Equal(expected.SsmDtRank, actual.SsmDtRank);
        Assert.Equal(expected.SsmGroupCount, actual.SsmGroupCount);
        Assert.Equal(expected.PleEmbeddingLengthPerLayer, actual.PleEmbeddingLengthPerLayer);
        Assert.Equal(expected.PleLayers!.ToArray(), actual.PleLayers!.ToArray());
        Assert.Equal(expected.RopeDim, actual.RopeDim);
    }
}
