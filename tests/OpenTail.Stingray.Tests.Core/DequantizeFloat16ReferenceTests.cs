using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="Dequantize.ToFloat32"/> for <see cref="DType.Float16"/> against the IEEE 754 binary16 layout, decoded here by hand (sign at
/// bit 15, exponent in bits 10..14 with bias 15, mantissa in bits 0..9) rather than by the <see cref="Half"/> type. Every one of the 65536 bit
/// patterns is checked. The count 65536 divides the vector width; 65533 leaves a scalar tail. Infinities and NaN are compared by class,
/// finite values bit for bit, so the sign of zero is part of the check.
/// </summary>
public sealed class DequantizeFloat16ReferenceTests
{
    [Theory]
    [InlineData(65536)]
    [InlineData(65533)]
    public void Float16_DecodesEveryBitPatternAsIeee754Binary16(int count)
    {
        byte[] src = new byte[count * 2];
        for (int i = 0; i < count; i++)
        {
            src[2 * i] = (byte)(i & 0xFF);
            src[2 * i + 1] = (byte)(i >> 8);
        }

        float[] got = new float[count];
        Dequantize.ToFloat32(src, got, DType.Float16, count);

        for (int i = 0; i < count; i++)
        {
            float expected = DecodeBinary16(i);
            if (float.IsNaN(expected))
            {
                Assert.True(float.IsNaN(got[i]), $"bits 0x{i:X4}: expected NaN, got {got[i]:G9}");
                continue;
            }
            Assert.True(BitConverter.SingleToInt32Bits(got[i]) == BitConverter.SingleToInt32Bits(expected),
                $"bits 0x{i:X4}: expected {expected:G9}, got {got[i]:G9}");
        }
    }

    /// <summary>
    /// IEEE 754 binary16 to float, from the layout: a normal value is (-1)^s * 2^(e-15) * (1 + m/1024); with e = 0 it is
    /// (-1)^s * 2^-14 * (m/1024); with e = 31 it is an infinity when m = 0 and NaN otherwise.
    /// </summary>
    private static float DecodeBinary16(int bits)
    {
        int sign = (bits >> 15) & 1;
        int exp = (bits >> 10) & 0x1F;
        int man = bits & 0x3FF;
        if (exp == 0x1F)
            return man != 0 ? float.NaN : (sign == 0 ? float.PositiveInfinity : float.NegativeInfinity);

        double magnitude = exp == 0
            ? man / 1024.0 * Math.Pow(2, -14)
            : (1 + man / 1024.0) * Math.Pow(2, exp - 15);
        return (float)(sign == 0 ? magnitude : -magnitude);
    }
}
