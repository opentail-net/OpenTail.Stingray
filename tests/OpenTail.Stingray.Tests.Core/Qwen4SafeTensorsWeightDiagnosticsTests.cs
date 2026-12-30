using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4SafeTensorsWeightDiagnosticsTests
{
    [Fact]
    public unsafe void SampleMappedWeightsAgainstQuantizedGguf()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_WEIGHT_DIAGNOSTICS") == "1",
            "Checkpoint weight diagnostics require explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var gguf = GgufModel.Open(path!);
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        string[] prefixes = ["blk.0.", "blk.19.", "blk.29.", "blk.39."];
        var results = new List<(string Name, DType Type, double Cosine, double RelativeRms)>();
        var a = new float[256];
        var b = new float[256];
        foreach (var n in native.Tensors.OrderBy(t => t.Name, StringComparer.Ordinal))
        {
            if (!prefixes.Any(p => n.Name.StartsWith(p, StringComparison.Ordinal))) continue;
            var found = gguf.FindTensor(n.Name);
            if (found is not { } q || !n.Dimensions.SequenceEqual(q.Dimensions)) continue;
            if (q.DType is not (DType.Float32 or DType.Float16 or DType.BFloat16 or DType.Q4_K or DType.Q5_K or DType.Q6_K or DType.Q8_0 or DType.Q4_0 or DType.Q5_0)) continue;
            long count = n.ElementCount;
            int block = Math.Max(DTypeInfo.BlockSize(n.DType), DTypeInfo.BlockSize(q.DType));
            int sample = (int)Math.Min(256, count);
            if (sample == 0 || sample % block != 0) continue;
            long blocks = count / block;
            byte* np = native.GetTensorDataPtr(n);
            byte* qp = gguf.GetTensorDataPtr(q);
            double dot = 0, xx = 0, yy = 0, error = 0;
            var offsets = new HashSet<long>();
            for (int j = 0; j < 8; j++)
            {
                long offset = (blocks - sample / block) * j / 7 * block;
                if (!offsets.Add(offset)) continue;
                Dequantize.ToFloat32(new ReadOnlySpan<byte>(np + DTypeInfo.ByteSize(offset, n.DType),
                    checked((int)DTypeInfo.ByteSize(sample, n.DType))), a, n.DType, sample);
                Dequantize.ToFloat32(new ReadOnlySpan<byte>(qp + DTypeInfo.ByteSize(offset, q.DType),
                    checked((int)DTypeInfo.ByteSize(sample, q.DType))), b, q.DType, sample);
                for (int i = 0; i < sample; i++)
                {
                    double x = a[i], y = b[i];
                    dot += x * y; xx += x * x; yy += y * y; error += (x - y) * (x - y);
                }
            }
            if (xx == 0 && yy == 0) continue;
            double cosine = dot / Math.Sqrt(xx * yy);
            double relativeRms = Math.Sqrt(error / xx);
            Assert.True(double.IsFinite(cosine) && double.IsFinite(relativeRms), n.Name);
            results.Add((n.Name, q.DType, cosine, relativeRms));
        }
        Assert.True(results.Count >= 20, $"Only {results.Count} matching tensors sampled.");
        foreach (string prefix in prefixes)
            Assert.Contains(results, r => r.Name.StartsWith(prefix, StringComparison.Ordinal));
        Console.WriteLine($"Sampled {results.Count} shape-matched tensors across four trunk layers; eight evenly spaced blocks at most per tensor.");
        foreach (var r in results.OrderBy(r => r.Cosine).Take(15))
            Console.WriteLine($"{r.Name} ({r.Type}): cosine {r.Cosine:F6}, relative RMS {r.RelativeRms:F6}");
    }
}
