using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using System.Runtime.InteropServices;
using Xunit;

namespace OpenTail.Stingray.Tests.ForwardPass;

public sealed class Qwen35NineBPrefillTierTests : HeavyTestBase
{
    [Fact]
    public void TwoTokenPrefillAndContinuationMatchOriginalPath()
    {
        string? path = ModelLocator.FindDeep("Qwen3.5-9B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen3.5 9B checkpoint is absent");
        using var model = GgufModel.Open(path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        Assert.Equal(4096, hp.EmbeddingDim);
        Assert.False(hp.IsMoE);
        Assert.Equal("qwen35", model.Metadata["general.architecture"] as string);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var backend = new CpuBackend();
        using var pass = new HybridGdnForwardPass(model, backend, hp);
        int[] prefix = tokenizer.Encode("The station opened in the autumn.").ToArray();
        bool previous = SimdKernels.BatchedMatVecTierEnabled;
        bool previousQ8 = SimdKernels.Q8PrefillEnabled;
        bool previousFast = SimdKernels.Q8PrefillFastGemm;
        bool previousFloat = SimdKernels.FloatPrefillEnabled;
        bool previousMicro = MicroGemmConfig.IsEnabled;
        int previousFloor = SimdKernels.MinBatchForQ8Prefill;
        try
        {
            SimdKernels.Q8PrefillEnabled = true;
            SimdKernels.Q8PrefillFastGemm = false;
            SimdKernels.FloatPrefillEnabled = false;
            MicroGemmConfig.IsEnabled = false;
            SimdKernels.MinBatchForQ8Prefill = 1;
            foreach (int[] before in new[] { Array.Empty<int>(), prefix })
            {
                List<float[]> Run(bool tier)
                {
                    SimdKernels.BatchedMatVecTierEnabled = tier;
                    pass.ResetCache();
                    if (before.Length > 0) pass.Prefill(before);
                    long callsBefore = Interlocked.Read(ref SimdKernels.BatchedMatVecTierCalls);
                    ReadOnlySpan<float> logits = pass.Prefill(new[] { 760, 14367 }, before.Length);
                    long calls = Interlocked.Read(ref SimdKernels.BatchedMatVecTierCalls) - callsBefore;
                    if (tier) Assert.True(calls > 0, "The tiered kernel did not run during the two-token prefill.");
                    else Assert.Equal(0, calls);
                    var result = new List<float[]> { logits.ToArray() };
                    for (int i = 0; i < 4; i++)
                    {
                        logits = pass.Forward(Sampler.Greedy(logits), before.Length + 2 + i);
                        result.Add(logits.ToArray());
                    }
                    return result;
                }

                var expected = Run(false);
                var actual = Run(true);
                for (int i = 0; i < expected.Count; i++)
                    Assert.True(MemoryMarshal.AsBytes(expected[i].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual[i].AsSpan())));
            }
        }
        finally
        {
            SimdKernels.BatchedMatVecTierEnabled = previous;
            SimdKernels.Q8PrefillEnabled = previousQ8;
            SimdKernels.Q8PrefillFastGemm = previousFast;
            SimdKernels.FloatPrefillEnabled = previousFloat;
            MicroGemmConfig.IsEnabled = previousMicro;
            SimdKernels.MinBatchForQ8Prefill = previousFloor;
        }
    }
}
