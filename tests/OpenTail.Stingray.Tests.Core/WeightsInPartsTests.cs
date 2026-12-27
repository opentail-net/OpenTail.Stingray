using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>Large tensors are read and unpacked in parts, on several threads. The numbers must be those that one thread gets.</summary>
public sealed class WeightsInPartsTests
{
    private const int Elements = 5 * (1 << 20) + 256 * 3; // more than one part of every kind, and a last part that is not full

    private static byte[] Bytes(long count)
    {
        var bytes = new byte[count];
        new Random(5).NextBytes(bytes);
        return bytes;
    }

    private static void SameBits(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual) =>
        Assert.True(MemoryMarshal.AsBytes(expected).SequenceEqual(MemoryMarshal.AsBytes(actual)));

    [Theory]
    [InlineData(DType.Float32)]
    [InlineData(DType.Float16)]
    [InlineData(DType.BFloat16)]
    [InlineData(DType.Q8_0)]
    [InlineData(DType.Q4_0)]
    [InlineData(DType.Q5_1)]
    [InlineData(DType.Q4_K)]
    [InlineData(DType.Q6_K)]
    public void ALargeTensor_IsUnpackedAsItsRowsAre(DType dtype)
    {
        byte[] stored = Bytes(DTypeInfo.ByteSize(Elements, dtype));
        float[] whole = new float[Elements], rows = new float[Elements];
        Dequantize.ToFloat32(stored, whole, dtype, Elements);
        const int Row = 256 * 13;
        int rowBytes = (int)DTypeInfo.ByteSize(Row, dtype);
        for (int at = 0, r = 0; at < Elements; at += Row, r++)
        {
            int count = Math.Min(Row, Elements - at);
            Dequantize.ToFloat32(stored.AsSpan(r * rowBytes, (int)DTypeInfo.ByteSize(count, dtype)), rows.AsSpan(at, count), dtype, count);
        }
        SameBits(rows, whole);
    }

    [Fact]
    public void ATensorShorterThanItsHeaderSays_IsRefused() =>
        Assert.ThrowsAny<ArgumentException>(() => Dequantize.ToFloat32(new byte[4L * Elements - 4], new float[Elements], DType.Float32, Elements));

    [Theory]
    [InlineData("F32", 4)]
    [InlineData("F16", 2)]
    [InlineData("BF16", 2)]
    [InlineData("F8_E4M3", 1)]
    public void ALargeSafetensorsTensor_IsReadWhole_AlsoByTwoThreadsAtOnce(string dtype, int size)
    {
        byte[] stored = Bytes((long)(Elements + 3) * size);
        string path = Path.Combine(Path.GetTempPath(), $"parts-{Guid.NewGuid():N}.safetensors");
        try
        {
            string header = $"{{\"small\":{{\"dtype\":\"{dtype}\",\"shape\":[3],\"data_offsets\":[0,{3 * size}]}},\"large\":{{\"dtype\":\"{dtype}\",\"shape\":[{Elements}],\"data_offsets\":[{3 * size},{stored.Length}]}}}}";
            using (var file = File.Create(path))
            {
                Span<byte> length = stackalloc byte[8];
                BinaryPrimitives.WriteInt64LittleEndian(length, header.Length);
                file.Write(length);
                file.Write(Encoding.ASCII.GetBytes(header));
                file.Write(stored);
            }
            float[] expected = new float[Elements + 3];
            switch (dtype)
            {
                case "F32": MemoryMarshal.Cast<byte, float>(stored).CopyTo(expected); break;
                case "F16": for (int i = 0; i < expected.Length; i++) expected[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(stored.AsSpan(i * 2)); break;
                case "BF16": for (int i = 0; i < expected.Length; i++) expected[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(stored.AsSpan(i * 2)) << 16); break;
                default: FastVectorTypeConverter.ConvertFp8E4M3ToF32(stored, expected); break;
            }

            using var loader = SafetensorsLoader.Open(path);
            float[][] read = new float[4][];
            Parallel.For(0, 4, i => read[i] = loader.ReadF32(i % 2 == 0 ? "large" : "small"));
            for (int i = 0; i < 4; i++) SameBits(i % 2 == 0 ? expected.AsSpan(3) : expected.AsSpan(0, 3), read[i]);
            Assert.True(stored.AsSpan(3 * size).SequenceEqual(loader.ReadRaw("large", out string kind)));
            Assert.Equal(dtype, kind);

            const int Row = Elements / 256; // the parts of a file are not a whole number of these
            float[] rows = new float[Elements];
            Assert.Throws<ArgumentException>(() => loader.ReadRows("large", 7, (_, _) => { })); // not a whole number of rows of 7
            loader.ReadRows("large", Row, (row, values) => values.CopyTo(rows.AsSpan(row * Row, Row)));
            SameBits(expected.AsSpan(3), rows);
        }
        finally { File.Delete(path); }
    }
}
