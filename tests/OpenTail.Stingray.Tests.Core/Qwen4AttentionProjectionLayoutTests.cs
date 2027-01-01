using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4AttentionProjectionLayoutTests
{
    [Fact]
    public void NativeVsGgufAttentionProjectionLayout()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_ATTENTION_LAYOUT") == "1",
            "Checkpoint attention projection comparison requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        using var gguf = GgufModel.Open(path!);
        int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
        Assert.True(Convert.ToInt32(gguf.Metadata["qwen4exp.block_count"]) >= layers);
        var hp = Qwen4ExpHyperparams.FromMetadata(gguf.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(gguf, hp, layers);
        int compared = 0;
        double minimumCosine = 1, maximumRelative = 0;
        foreach (var layer in tensors.Layers.Where(l => !l.IsRecurrent))
        foreach (var projection in new[] { layer.AttnQ, layer.AttnK, layer.AttnV, layer.AttnOut, layer.IndexQProj, layer.IndexKProj })
        {
            Assert.NotNull(projection);
            var g = projection!.Value.Info;
            var n = native.FindTensor(g.Name) ?? throw new InvalidDataException($"Missing native {g.Name}.");
            Assert.Equal(2, n.Dimensions.Length);
            Assert.Equal(n.Dimensions, g.Dimensions);
            int cols = checked((int)n.Dimensions[0]), rows = checked((int)n.Dimensions[1]);
            int ns = checked((int)DTypeInfo.ByteSize(cols, n.DType));
            int gs = checked((int)DTypeInfo.ByteSize(cols, g.DType));
            var nb = native.GetTensorData(n);
            var gb = gguf.GetTensorData(g);
            float[] x = new float[cols], y = new float[cols];
            for (int sample = 0; sample < 8; sample++)
            {
                int row = (int)((long)sample * (rows - 1) / 7);
                Dequantize.ToFloat32(nb.Slice(checked(row * ns), ns), x, n.DType, cols);
                Dequantize.ToFloat32(gb.Slice(checked(row * gs), gs), y, g.DType, cols);
                double dot = 0, xx = 0, yy = 0, error = 0;
                for (int i = 0; i < cols; i++)
                {
                    double u = x[i], v = y[i], d = u - v;
                    dot += u * v; xx += u * u; yy += v * v; error += d * d;
                }
                double cosine = dot / Math.Sqrt(xx * yy), relative = Math.Sqrt(error / xx);
                Assert.True(double.IsFinite(cosine) && cosine >= 0.99 && double.IsFinite(relative) && relative <= 0.15,
                    $"{g.Name} row {row} ({n.DType}/{g.DType}): cosine {cosine:G6}, relative RMS {relative:G6}.");
                minimumCosine = Math.Min(minimumCosine, cosine);
                maximumRelative = Math.Max(maximumRelative, relative);
            }
            compared++;
        }
        Assert.True(compared > 0 && compared % 6 == 0);
        Console.WriteLine($"Compared {compared} attention/index projections, eight rows each: minimum cosine {minimumCosine:G6}, maximum relative RMS {maximumRelative:G6}.");
    }
}
