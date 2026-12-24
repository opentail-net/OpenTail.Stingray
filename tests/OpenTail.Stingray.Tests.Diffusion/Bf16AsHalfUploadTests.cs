using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>BF16 weights of a safetensors file put on the device in half precision: every value is the nearest half, and a product equals the one with BF16 weights.</summary>
public sealed class Bf16AsHalfUploadTests
{
    [Fact]
    public void Bf16Matrix_ArrivesAsTheNearestHalf_AndMultipliesTheSame()
    {
        VulkanBackend vk;
        try { vk = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
        using var _ = vk;
        if (vk.BestSgemmPrecision != SgemmPrecision.Fp16) Assert.Skip("The device does not multiply half precision fastest.");

        const int rows = 1300, cols = 256, inputs = 130;   // 332,800 values: more than one part of the conversion
        var random = new Random(7);
        var bits = new ushort[rows * cols];
        for (int i = 0; i < bits.Length; i++)
            bits[i] = (ushort)(BitConverter.SingleToUInt32Bits((random.NextSingle() - 0.5f) * 0.2f) >> 16);
        // Zero, minus zero, one, the largest half that BF16 has, and values below the half's normal range.
        float[] special = [0f, -0f, 1f, 65280f, -65280f, 3e-5f, -1e-6f, 1e-9f];
        for (int i = 0; i < special.Length; i++) bits[^(i + 1)] = (ushort)(BitConverter.SingleToUInt32Bits(special[i]) >> 16);
        float Value(int i) => BitConverter.UInt32BitsToSingle((uint)bits[i] << 16);

        string path = Path.Combine(Path.GetTempPath(), $"stingray-bf16-{Guid.NewGuid():N}.safetensors");
        try
        {
            byte[] header = Encoding.UTF8.GetBytes($"{{\"w\":{{\"dtype\":\"BF16\",\"shape\":[{rows},{cols}],\"data_offsets\":[0,{bits.Length * 2}]}}}}");
            using (var file = new BinaryWriter(File.Create(path)))
            {
                file.Write((long)header.Length);
                file.Write(header);
                foreach (ushort value in bits) file.Write(value);
            }

            using var weights = SafetensorsLoader.Open(path);
            var shape = TensorShape.D2(rows, cols);
            var half = QuantizedGpuUpload.TryUploadBf16(vk, weights, "w", shape, asHalf: true)!;
            var stored = QuantizedGpuUpload.TryUploadBf16(vk, weights, "w", shape)!;
            Assert.Equal(DType.Float16, half.DType);
            Assert.Equal(DType.BFloat16, stored.DType);

            var there = new Half[bits.Length];
            vk.DownloadHalf(half, there);
            for (int i = 0; i < bits.Length; i++) Assert.Equal((Half)Value(i), there[i]);

            // The special values would swamp the product, so the inputs leave out the last eight columns.
            var x = new float[inputs * cols];
            for (int i = 0; i < x.Length; i++) x[i] = i % cols < cols - special.Length ? random.NextSingle() * 2 - 1 : 0f;
            var input = vk.Upload(x, TensorShape.D2(inputs, cols), exact: true);
            float[] Product(Tensor w)
            {
                var output = vk.Allocate(TensorShape.D2(inputs, rows));
                vk.Sgemm(output, input, w, inputs, cols, rows);
                vk.Synchronize();
                var result = new float[inputs * rows];
                vk.Download(output, result);
                vk.Free(output);
                return result;
            }
            // Both products add up in half precision, so neither is exact: the one from halves must be no further from the true sums than the other.
            (double Rms, double Largest) Error(float[] product)
            {
                double sum = 0, largest = 0;
                for (int row = 0; row < inputs; row++)
                    for (int r = 0; r < rows; r++)
                    {
                        double want = 0;
                        for (int c = 0; c < cols; c++) want += (double)x[row * cols + c] * Value(r * cols + c);
                        double error = Math.Abs(product[row * rows + r] - want);
                        (sum, largest) = (sum + error * error, Math.Max(largest, error));
                    }
                return (Math.Sqrt(sum / product.Length), largest);
            }
            var fromHalf = Error(Product(half));
            var fromStored = Error(Product(stored));
            Console.WriteLine($"[Bf16AsHalf] error from halves {fromHalf.Rms:E2}, largest {fromHalf.Largest:E2}; from BF16 {fromStored.Rms:E2}, largest {fromStored.Largest:E2}");
            Assert.InRange(fromStored.Rms, 0, 1e-3);
            Assert.InRange(fromHalf.Rms, 0, fromStored.Rms * 1.1);
            Assert.InRange(fromHalf.Largest, 0, fromStored.Largest * 1.5);
            foreach (var tensor in new[] { half, stored, input }) vk.Free(tensor);
        }
        finally { File.Delete(path); }
    }
}
