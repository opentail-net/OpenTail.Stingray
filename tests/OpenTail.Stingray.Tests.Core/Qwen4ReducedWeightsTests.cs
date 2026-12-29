using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4ReducedWeightsTests
{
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
