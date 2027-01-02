using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4RoutedQ8KPrefillTests
{
    [Fact]
    public void CheckpointGroupedQ8KRepresentativeRoutedProfile()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MOE_Q8K_PROFILE") == "1",
            "Opt in to the 620-token routed expert profile.");
        Assert.True(Qwen4ExpForwardPass.Q4KQ8K, "Set STINGRAY_Q4E_Q4K_Q8K=1.");
        RunRepresentativeProfile(groupedQ8K: true);
    }

    [Fact]
    public void CheckpointDefaultRepresentativeRoutedProfile()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MOE_DEFAULT_PROFILE") == "1",
            "Opt in to the 620-token routed expert profile.");
        Assert.False(Qwen4ExpForwardPass.Q4KQ8K, "Use the default Q8_KS activation path.");
        RunRepresentativeProfile(groupedQ8K: false);
    }

    private static void RunRepresentativeProfile(bool groupedQ8K)
    {
        var before = Qwen4ExpForwardPass.RoutedProfileSnapshot();
        Assert.True(before.Enabled, "Set STINGRAY_Q4E_PROFILE=1.");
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
            "A careful comparison measures the same inputs and records the result. ", 100));
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode(text).Take(620).ToArray();
        Assert.Equal(620, tokens.Length);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 640);
        pass.MoeQ8KGroupsEnabled = groupedQ8K;
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var logits = pass.Prefill(tokens);
        timer.Stop();
        Assert.True(float.IsFinite(logits[0]));
        var after = Qwen4ExpForwardPass.RoutedProfileSnapshot();
        double gateUp = after.GateUpMs - before.GateUpMs;
        double down = after.DownMs - before.DownMs;
        double experts = after.ExpertMs - before.ExpertMs;
        Assert.True(gateUp > 0 && down > 0 && experts > 0);
        Console.WriteLine($"620-token routed prefill groupedQ8K={groupedQ8K}: total {timer.Elapsed.TotalMilliseconds:F1} ms, " +
            $"expert stage {experts / tokens.Length:F3} ms/token, gate/up {gateUp / tokens.Length:F3}, down {down / tokens.Length:F3} ms/token.");
    }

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
        (float[] Logits, double Ms) Run(bool grouped, string phase)
        {
            using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 96);
            pass.MoeQ8KGroupsEnabled = grouped;
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            ReadOnlySpan<float> logits = pass.Prefill(tokens);
            double ms = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            Console.WriteLine($"Q8_K prefill {phase} grouped={grouped} ms={ms:F1}");
            return (logits.ToArray(), ms);
        }
        static void Match(float[] expected, float[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                    $"Logit {i}: per-expert {expected[i]}, grouped {actual[i]}.");
        }
        var separate = Run(false, "warmup"); var grouped = Run(true, "warmup");
        Match(separate.Logits, grouped.Logits);
        if (Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MOE_Q8K_TIMING") != "1") return;
        var a = Run(false, "timed"); var b = Run(true, "timed");
        var c = Run(true, "timed"); var d = Run(false, "timed");
        Match(separate.Logits, a.Logits); Match(separate.Logits, b.Logits);
        Match(separate.Logits, c.Logits); Match(separate.Logits, d.Logits);
        Console.WriteLine($"Q8_K prefill mean per-expert={(a.Ms + d.Ms) / 2:F1} ms grouped={(b.Ms + c.Ms) / 2:F1} ms.");
    }
}
