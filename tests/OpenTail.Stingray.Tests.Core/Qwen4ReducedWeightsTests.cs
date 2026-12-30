using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4ReducedWeightsTests
{
    [Fact]
    public void CheckpointOutputReduction_PerplexityAcrossCodeJsonAndReasoning()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_OUTPUT_PPL") == "1",
            "Opt in to the bounded output-weight quality comparison.");
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var owner = new Qwen4ExpReducedWeights();
        var reduced = owner.Apply(tensors, gdn: false, output: true);
        Assert.Equal(DType.Q8_0, tensors.Output.DType);
        Assert.Equal(DType.Q4_0, reduced.Output.DType);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        var cases = new (string Name, string Text)[]
        {
            ("code", "public static int CountPositive(ReadOnlySpan<int> values) { int count = 0; " +
                "foreach (int value in values) { if (value > 0) count++; } return count; } " +
                "The method visits each value once and increments the counter only for positive values. " +
                "An empty input returns zero. A unit test should cover negative values, zero, and positive values. " +
                "The loop needs constant extra memory and does not modify the original array. " +
                "For the input minus two, zero, three and five, the expected count is two."),
            ("json", "{\"service\":\"inventory\",\"version\":2,\"enabled\":true,\"regions\":[\"north\",\"south\"]," +
                "\"limits\":{\"requests\":120,\"window_seconds\":60},\"routes\":[{\"name\":\"read\",\"method\":\"GET\"}," +
                "{\"name\":\"write\",\"method\":\"POST\"}],\"metadata\":{\"owner\":\"operations\",\"labels\":[\"internal\",\"stable\"]," +
                "\"audit\":{\"enabled\":true,\"retention_days\":30},\"retry\":{\"count\":3,\"delay_ms\":250}," +
                "\"alerts\":[{\"level\":\"warning\",\"threshold\":90},{\"level\":\"critical\",\"threshold\":100}]}}"),
            ("reasoning", "A library has three shelves with twenty four books on each shelf. " +
                "On Monday, readers borrow eighteen books and return seven. First multiply the number of shelves by the books per shelf. " +
                "This gives seventy two books. Subtract the eighteen borrowed books, then add the seven returned books. " +
                "The result is sixty one books remaining in the library. The calculation assumes no other books moved. " +
                "A second way to check the answer is to subtract the net change of eleven from seventy two. " +
                "Both calculations should give the same result when the return count is included.")
        };
        const int targets = 96, batch = 8;
        double baselineTotal = 0, reducedTotal = 0;
        foreach (var item in cases)
        {
            int[] tokens = tokenizer.Encode(item.Text).Take(targets + 1).ToArray();
            Assert.Equal(targets + 1, tokens.Length);
            double Score(Qwen4ExpTensorSet weights)
            {
                using var pass = new Qwen4ExpForwardPass(model, hp, weights, maxContextLength: targets + 16);
                double loss = 0;
                for (int p = 0; p < targets; p += batch)
                {
                    float[][] rows = pass.BatchVerify(tokens.AsSpan(p, batch).ToArray(), p);
                    for (int j = 0; j < batch; j++)
                    {
                        float[] row = rows[j];
                        float max = row.Max();
                        double sum = 0;
                        foreach (float value in row) sum += Math.Exp(value - max);
                        loss += Math.Log(sum) + max - row[tokens[p + j + 1]];
                    }
                }
                return loss;
            }
            double baseline = Score(tensors), changed = Score(reduced);
            Assert.True(double.IsFinite(baseline) && double.IsFinite(changed));
            baselineTotal += baseline;
            reducedTotal += changed;
            Console.WriteLine($"Output Q4 {item.Name}: targets={targets} baselinePpl={Math.Exp(baseline / targets):F6} " +
                $"reducedPpl={Math.Exp(changed / targets):F6} deltaNll={(changed - baseline) / targets:F6}");
        }
        Console.WriteLine($"Output Q4 total: targets={targets * cases.Length} baselinePpl={Math.Exp(baselineTotal / (targets * cases.Length)):F6} " +
            $"reducedPpl={Math.Exp(reducedTotal / (targets * cases.Length)):F6} deltaNll={(reducedTotal - baselineTotal) / (targets * cases.Length):F6}");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(-1)]
    public void ConvertsQ8BlockToQ4WithBoundedError(int sign)
    {
        byte[] source = new byte[34], target = new byte[18];
        BitConverter.TryWriteBytes(source, BitConverter.HalfToUInt16Bits((Half)0.125f));
        for (int i = 0; i < 32; i++) source[i + 2] = unchecked((byte)(sbyte)(sign * (i * 7 % 255 - 127)));
        Qwen4ExpReducedWeights.QuantizeBlock(source, target);
        float[] original = new float[32], restored = new float[32];
        Dequantize.ToFloat32(source, original, DType.Q8_0, 32);
        Dequantize.ToFloat32(target, restored, DType.Q4_0, 32);
        float bound = original.Max(Math.Abs) / 8 + 0.02f;
        for (int i = 0; i < 32; i++) Assert.InRange(Math.Abs(original[i] - restored[i]), 0, bound);
    }

    [Fact]
    public void RejectsInvalidBlockLengths()
    {
        Assert.Throws<ArgumentException>(() => Qwen4ExpReducedWeights.QuantizeBlock(new byte[33], new byte[18]));
    }
}
