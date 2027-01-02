using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4RoutedQ8KPrefillTests
{
    [Fact]
    public void CheckpointGroupedQ8KPrefillMatchesPerExpert()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MOE_Q8K_GROUPS") == "1",
            "Opt in to the bounded checkpoint comparison.");
        Assert.True(Qwen4ExpForwardPass.Q4KQ8K, "Set STINGRAY_Q4E_Q4K_Q8K=1.");
        Assert.True(Environment.GetEnvironmentVariable("STINGRAY_Q4E_MOE_GROUPS") != "0");
        Assert.True(string.IsNullOrEmpty(Environment.GetEnvironmentVariable("STINGRAY_Q4E_Q4K_REPACK"))
            || Environment.GetEnvironmentVariable("STINGRAY_Q4E_Q4K_REPACK") == "0");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        string text = string.Concat(Enumerable.Repeat(
            "A careful comparison measures the same inputs and records the result. ", 8));
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode(text).Take(64).ToArray();
        Assert.Equal(64, tokens.Length);
        using var separate = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 96);
        using var grouped = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 96);
        separate.MoeQ8KGroupsEnabled = false;
        grouped.MoeQ8KGroupsEnabled = true;
        float[] expected = separate.Prefill(tokens).ToArray();
        ReadOnlySpan<float> actual = grouped.Prefill(tokens);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                $"Logit {i}: per-expert {expected[i]}, grouped {actual[i]}.");
    }
}
