using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="Dequantize.ToFloat32"/> for BFloat16 against ggml's <c>ggml_compute_bf16_to_fp32</c> (ggml-impl.h, examples/audio.cpp/external/ggml),
/// which places the 16 bf16 bits in the upper half of a 32-bit word and leaves the lower half zero. Every one of the 65536 bit patterns is
/// checked, stored little-endian, and the output is compared bit for bit, so NaN payloads and the sign of zero are included.
/// </summary>
public sealed class DequantizeBf16ReferenceTests
{
    [Fact]
    public void BFloat16_DecodesEveryBitPatternByShiftingIntoTheUpperHalf()
    {
        const int count = 65536;
        byte[] src = new byte[count * 2];
        for (int i = 0; i < count; i++)
        {
            src[2 * i] = (byte)(i & 0xFF);
            src[2 * i + 1] = (byte)(i >> 8);
        }

        float[] got = new float[count];
        Dequantize.ToFloat32(src, got, DType.BFloat16, count);

        for (int i = 0; i < count; i++)
        {
            // ggml: u.i = (uint32_t)h.bits << 16, then read u.f.
            int expectedBits = (int)((uint)i << 16);
            Assert.True(BitConverter.SingleToInt32Bits(got[i]) == expectedBits,
                $"bf16 0x{i:X4}: expected bits 0x{(uint)expectedBits:X8}, got 0x{(uint)BitConverter.SingleToInt32Bits(got[i]):X8}");
        }
    }
}
