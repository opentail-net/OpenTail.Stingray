using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public class QuantizedWeightCacheInPlaceTests
{
    /// <summary>Without room for a copy, half-precision safetensors weights are multiplied in the file, with the bits the copy gives.</summary>
    [Theory]
    [InlineData("BF16", 50)]
    [InlineData("BF16", 3)]
    [InlineData("F16", 50)]
    public void WithoutABudget_HalfPrecisionWeights_GiveTheSameBitsAndTakeNoMemory(string dtype, int n)
    {
        const int rows = 40, cols = 1100;
        var random = new Random(2);
        var data = new byte[rows * cols * 2];
        for (int i = 0; i < rows * cols; i++)
        {
            float value = random.NextSingle() - 0.5f;
            ushort bits = dtype == "F16" ? BitConverter.HalfToUInt16Bits((Half)value) : (ushort)(BitConverter.SingleToUInt32Bits(value) >> 16);
            BitConverter.TryWriteBytes(data.AsSpan(i * 2), bits);
        }
        byte[] header = Encoding.UTF8.GetBytes($"{{\"w\":{{\"dtype\":\"{dtype}\",\"shape\":[{rows},{cols}],\"data_offsets\":[0,{data.Length}]}}}}");
        float[] x = new float[n * cols], bias = new float[rows];
        for (int i = 0; i < x.Length; i++) x[i] = random.NextSingle() - 0.5f;
        for (int i = 0; i < rows; i++) bias[i] = i;

        string path = Path.Combine(Path.GetTempPath(), $"stingray-{Guid.NewGuid():N}.safetensors");
        try
        {
            File.WriteAllBytes(path, [.. BitConverter.GetBytes((long)header.Length), .. header, .. data]);
            using var weights = SafetensorsLoader.Open(path);
            using var copying = new QuantizedWeightCache(weights, budgetBytes: 1 << 30);
            using var inPlace = new QuantizedWeightCache(weights, budgetBytes: 0);
            using var asked = new QuantizedWeightCache(weights, budgetBytes: 1 << 30, halvesStayInFile: true);

            float[] expected = copying.Linear("w", x, bias, n, cols, rows);
            Assert.Equal(expected, inPlace.Linear("w", x, bias, n, cols, rows));
            Assert.Equal(0, inPlace.UsedBytes);
            Assert.Equal(expected, asked.Linear("w", x, bias, n, cols, rows));
            Assert.Equal(0, asked.UsedBytes);
            Assert.Contains(expected, v => Math.Abs(v) > 1f);
        }
        finally { File.Delete(path); }
    }

    /// <summary>A weight that ComfyUI packed into 8 bits stays at 8 bits in memory, and multiplies as its unpacked numbers do.</summary>
    [Theory]
    [InlineData(50)]
    [InlineData(3)]
    public void AWeightPackedInTheFile_StaysAtEightBits(int n)
    {
        const int rows = 40, cols = 1024;
        var random = new Random(2);
        var data = new byte[rows * cols + rows * 4];
        random.NextBytes(data.AsSpan(0, rows * cols));
        for (int r = 0; r < rows; r++) BitConverter.TryWriteBytes(data.AsSpan(rows * cols + r * 4), 0.004f);
        byte[] settings = Encoding.UTF8.GetBytes("{\"format\":\"int8_tensorwise\",\"convrot\":true}");
        byte[] header = Encoding.UTF8.GetBytes($"{{\"m.weight\":{{\"dtype\":\"I8\",\"shape\":[{rows},{cols}],\"data_offsets\":[0,{rows * cols}]}},"
            + $"\"m.weight_scale\":{{\"dtype\":\"F32\",\"shape\":[{rows},1],\"data_offsets\":[{rows * cols},{data.Length}]}},"
            + $"\"m.comfy_quant\":{{\"dtype\":\"U8\",\"shape\":[{settings.Length}],\"data_offsets\":[{data.Length},{data.Length + settings.Length}]}}}}");
        var x = new float[n * cols];
        for (int i = 0; i < x.Length; i++) x[i] = random.NextSingle() - 0.5f;

        string path = Path.Combine(Path.GetTempPath(), $"stingray-{Guid.NewGuid():N}.safetensors");
        try
        {
            File.WriteAllBytes(path, [.. BitConverter.GetBytes((long)header.Length), .. header, .. data, .. settings]);
            using var weights = SafetensorsLoader.Open(path);
            using var cache = new QuantizedWeightCache(weights, budgetBytes: 1 << 30);

            float[] expected = DiffusionOps.Linear(x, weights.ReadF32("m.weight"), default, n, cols, rows);
            float[] actual = cache.Linear("m.weight", x, default, n, cols, rows, allowQ8: false);
            double error = 0, size = 0;
            for (int i = 0; i < expected.Length; i++) (error, size) = (error + Math.Pow(actual[i] - expected[i], 2), size + Math.Pow(expected[i], 2));
            Assert.InRange(Math.Sqrt(error / size), 0, 0.0065); // 8-bit weights alone give 0.0056; with rounded inputs it was 0.0072
            Assert.Equal(rows * cols / 32 * 34, cache.UsedBytes);
        }
        finally { File.Delete(path); }
    }
}
