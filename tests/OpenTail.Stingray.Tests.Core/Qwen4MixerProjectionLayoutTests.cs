using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4MixerProjectionLayoutTests
{
    [Fact]
    public unsafe void NativeVsGgufHyperConnectionAndPleProjections()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_MIXER_LAYOUT") == "1",
            "Checkpoint mixer projection comparison requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        using var gguf = GgufModel.Open(path!);
        int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(gguf, hp, layers);
        int compared = 0;
        double minimumCosine = 1, maximumRelative = 0;
        void Compare(string name, Qwen4ExpTensorRef? projection)
        {
            Assert.NotNull(projection);
            var g = projection!.Value;
            var n = native.FindTensor(name) ?? throw new InvalidDataException($"Missing native {name}.");
            Assert.Equal(2, n.Dimensions.Length);
            Assert.Equal(n.Dimensions, g.Info.Dimensions);
            int cols = checked((int)n.Dimensions[0]), rows = checked((int)n.Dimensions[1]);
            int ns = checked((int)DTypeInfo.ByteSize(cols, n.DType));
            int gs = checked((int)DTypeInfo.ByteSize(cols, g.DType));
            byte* np = native.GetTensorDataPtr(n);
            float[] x = new float[cols], y = new float[cols];
            for (int sample = 0; sample < 8; sample++)
            {
                int row = (int)((long)sample * (rows - 1) / 7);
                Dequantize.ToFloat32(new ReadOnlySpan<byte>(np + (long)row * ns, ns), x, n.DType, cols);
                Dequantize.ToFloat32(new ReadOnlySpan<byte>(g.DataPtr + (long)row * gs, gs), y, g.DType, cols);
                double dot = 0, xx = 0, yy = 0, error = 0;
                for (int i = 0; i < cols; i++)
                {
                    double u = x[i], v = y[i], d = u - v;
                    dot += u * v; xx += u * u; yy += v * v; error += d * d;
                }
                double cosine = dot / Math.Sqrt(xx * yy), relative = Math.Sqrt(error / xx);
                Assert.True(double.IsFinite(cosine) && cosine >= 0.99 && double.IsFinite(relative) && relative <= 0.15,
                    $"{name} row {row} ({n.DType}/{g.DType}): cosine {cosine:G6}, relative RMS {relative:G6}.");
                minimumCosine = Math.Min(minimumCosine, cosine);
                maximumRelative = Math.Max(maximumRelative, relative);
            }
            compared++;
        }
        foreach (var layer in tensors.Layers)
        {
            string prefix = $"blk.{layer.LayerIndex}.";
            foreach (var (suffix, weight) in new[]
            {
                ("hc_attn_down.weight", layer.HcAttnDown), ("hc_attn_up.weight", layer.HcAttnUp),
                ("hc_attn_inject.weight", layer.HcAttnInject), ("hc_ffn_down.weight", layer.HcFfnDown),
                ("hc_ffn_up.weight", layer.HcFfnUp), ("hc_ffn_inject.weight", layer.HcFfnInject)
            }) Compare(prefix + suffix, weight);
            if (layer.IsPle)
            {
                Compare(prefix + "ple_key.weight", layer.PleKey);
                Compare(prefix + "ple_value.weight", layer.PleValue);
            }
        }
        Compare("output_hc_down.weight", tensors.HcHeadDown);
        Compare("output_hc_up.weight", tensors.HcHeadUp);
        Assert.True(compared >= 6 * layers + 2);
        Console.WriteLine($"Compared {compared} HC/PLE projections, eight rows each: minimum cosine {minimumCosine:G6}, maximum relative RMS {maximumRelative:G6}.");
    }
}
