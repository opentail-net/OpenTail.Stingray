using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4QuantizedExpertMatVecTests
{
    [Fact]
    public unsafe void RealExpertRowsMatchDequantizedReference()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_EXPERT_DOT_DIAGNOSTICS") == "1",
            "Real checkpoint expert diagnostics require explicit opt-in.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var model = GgufModel.Open(path!);
        foreach (int layer in new[] { 0, 19, 29 })
        foreach (string name in new[] { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" })
        {
            var info = model.FindTensor($"blk.{layer}.{name}.weight")
                ?? throw new InvalidOperationException($"Missing {name} at layer {layer}.");
            Assert.Equal(3, info.NDimensions);
            Assert.Contains(info.DType, new[] { DType.Q4_K, DType.Q6_K, DType.Q8_0 });
            int cols = checked((int)info.Dimensions[0]);
            int rows = checked((int)info.Dimensions[1]);
            int experts = checked((int)info.Dimensions[2]);
            Assert.True(rows >= 4 && experts > 0);
            int rowBytes = checked(cols / DTypeInfo.BlockSize(info.DType) * DTypeInfo.BytesPerBlock(info.DType));
            var input = new float[cols];
            for (int i = 0; i < cols; i++)
                input[i] = (float)(Math.Sin(i * 0.173) + 0.37 * Math.Cos(i * 0.071));
            const int count = 4;
            var actual = new float[count];
            var floatActivation = new float[count];
            var weights = new float[count * cols];
            double worst = 0;
            byte* start = model.GetTensorDataPtr(info);
            foreach (int expert in new[] { 0, experts / 2, experts - 1 })
            foreach (int first in new[] { 0, (rows / 2) - 2, rows - count })
            {
                byte* block = start + ((long)expert * rows + first) * rowBytes;
                Dequantize.ToFloat32(new ReadOnlySpan<byte>(block, count * rowBytes), weights, info.DType, weights.Length);
                fixed (float* a = actual, f = floatActivation, x = input)
                {
                    SimdKernels.MatVec(a, block, x, count, cols, info.DType);
                    if (info.DType == DType.Q4_K)
                        SimdKernels.MatVecQ4K(f, block, x, count, cols, allowQ8: false);
                }
                double error = 0, norm = 0;
                double floatError = 0;
                for (int r = 0; r < count; r++)
                {
                    double reference = 0;
                    for (int c = 0; c < cols; c++)
                        reference += (double)weights[r * cols + c] * input[c];
                    double delta = actual[r] - reference;
                    error += delta * delta;
                    if (info.DType == DType.Q4_K)
                        floatError += Math.Pow(floatActivation[r] - reference, 2);
                    norm += reference * reference;
                }
                double relativeRms = Math.Sqrt(error / norm);
                if (info.DType == DType.Q4_K)
                    Assert.True(Math.Sqrt(floatError / norm) < 0.00001,
                        $"Layer {layer} {name} expert {expert} rows {first}: F32 activation path differs from dequantized reference.");
                Assert.True(double.IsFinite(relativeRms) && relativeRms < 0.03,
                    $"Layer {layer} {name} {info.DType} expert {expert} rows {first}: relative RMS {relativeRms:F8}");
                worst = Math.Max(worst, relativeRms);
            }
            Console.WriteLine($"Layer {layer} {name} {info.DType}: worst sampled relative RMS {worst:F8}");
        }
    }
}
