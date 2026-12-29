using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>Opt-in, resource-intensive comparison of the native checkpoint and quantized GGUF.</summary>
public sealed class Qwen4SafeTensorsExtendedParityTests(ITestOutputHelper output)
{
    [Fact]
    public void ExtendedCheckpointTeacherForcedAndGreedyComparison()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_EXTENDED") == "1",
            "Extended checkpoint comparison requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        var timer = Stopwatch.StartNew();
        using var gguf = GgufModel.Open(path!);
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
        var nativeHp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, layers);
        var ggufHp = Qwen4ExpHyperparams.FromMetadata(gguf.Metadata, Convert.ToInt32(gguf.Metadata["qwen4exp.block_count"]));
        var nativeTensors = Qwen4ExpTensorSet.Load(native, nativeHp, layers);
        var ggufTensors = Qwen4ExpTensorSet.Load(gguf, ggufHp, ggufHp.NumLayer);
        using var process = Process.GetCurrentProcess();
        process.Refresh();
        output.WriteLine($"Mapping and tensor setup: {timer.Elapsed.TotalSeconds:F2}s, working set {process.WorkingSet64 / 1048576} MiB");
        var tokenizer = GgufTokenizer.FromGgufModel(gguf);
        var cases = new (string Name, string Prompt, string Continuation)[]
        {
            ("code", "Review this C# function and explain its behavior.",
                "static int Sum(int[] values) { int result = 0; foreach (int value in values) result += value; return result; } "),
            ("json", "Produce a JSON report with a name and a count.",
                """{"name":"sample","count":3,"items":[1,2,3]} """),
            ("reasoning", "A train travels 60 km per hour for three hours. Explain the distance.",
                "The distance equals speed multiplied by time. Multiplying sixty by three gives one hundred eighty kilometers. ")
        };
        foreach (var item in cases)
        {
            using var a = new Qwen4ExpForwardPass(native, nativeHp, nativeTensors, maxContextLength: 512);
            using var b = new Qwen4ExpForwardPass(gguf, ggufHp, ggufTensors, maxContextLength: 512);
            int[] prompt = tokenizer.Encode(item.Prompt).ToArray();
            int[] forced = tokenizer.Encode(string.Concat(Enumerable.Repeat(item.Continuation, 24))).Take(128).ToArray();
            Assert.NotEmpty(prompt);
            Assert.Equal(128, forced.Length);
            double minCosine = 1, sumCosine = 0;
            int matching = 0, comparisons = 0;
            (int Native, int Gguf) Compare(ReadOnlySpan<float> x, ReadOnlySpan<float> y)
            {
                Assert.Equal(y.Length, x.Length);
                double dot = 0, xx = 0, yy = 0;
                int ix = 0, iy = 0;
                for (int i = 0; i < x.Length; i++)
                {
                    dot += (double)x[i] * y[i]; xx += (double)x[i] * x[i]; yy += (double)y[i] * y[i];
                    if (x[i] > x[ix]) ix = i;
                    if (y[i] > y[iy]) iy = i;
                }
                double cosine = dot / Math.Sqrt(xx * yy);
                Assert.True(double.IsFinite(cosine) && cosine > 0.98, $"{item.Name}: logit cosine {cosine:F6}");
                minCosine = Math.Min(minCosine, cosine); sumCosine += cosine; comparisons++;
                if (ix == iy) matching++;
                return (ix, iy);
            }
            var next = Compare(a.Prefill(prompt), b.Prefill(prompt));
            for (int i = 0; i < forced.Length; i++)
                next = Compare(a.Forward(forced[i], prompt.Length + i), b.Forward(forced[i], prompt.Length + i));
            output.WriteLine($"{item.Name}: {comparisons} teacher-forced comparisons, cosine min/mean {minCosine:F6}/{sumCosine / comparisons:F6}, matching argmax {matching}");
            int greedyMatches = 0;
            for (int i = 0; i < 8; i++)
            {
                if (next.Native == next.Gguf) greedyMatches++;
                if (i < 7)
                {
                    int position = prompt.Length + forced.Length + i;
                    next = (ArgMax(a.Forward(next.Native, position)), ArgMax(b.Forward(next.Gguf, position)));
                }
            }
            output.WriteLine($"{item.Name}: independent greedy tokens matching {greedyMatches}/8");
        }
        process.Refresh();
        output.WriteLine($"Total {timer.Elapsed.TotalSeconds:F2}s, peak process working set {process.PeakWorkingSet64 / 1048576} MiB");
    }

    private static int ArgMax(ReadOnlySpan<float> logits)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
}
