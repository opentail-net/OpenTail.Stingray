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

            float[] expected = copying.Linear("w", x, bias, n, cols, rows);
            Assert.Equal(expected, inPlace.Linear("w", x, bias, n, cols, rows));
            Assert.Equal(0, inPlace.UsedBytes);
            Assert.Contains(expected, v => Math.Abs(v) > 1f);
        }
        finally { File.Delete(path); }
    }
}
