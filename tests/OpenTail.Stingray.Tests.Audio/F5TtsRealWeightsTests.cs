
namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class F5TtsRealWeightsTests : HeavyTestBase
{
    private const string ModelFileName = "f5tts_base.safetensors";

    private static string? FindModelPath(string fileName) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile(fileName);

    [Fact]
    public void F5Tts_RealModelFile_SafetensorsValid()
    {
        string? modelPath = FindModelPath(ModelFileName);
        if (modelPath is null) Assert.Skip("modelPath not found (checkpoint or fixture missing).");

        using var st = SafetensorsLoader.Open(modelPath);
        Assert.NotNull(st);
        Assert.True(st.TensorCount > 0, "F5-TTS safetensors must contain tensors");
    }

    [Fact]
    public void F5TtsPipeline_LoadRealSafetensors_SynthesizesAudio()
    {
        string? modelPath = FindModelPath(ModelFileName);
        if (modelPath is null) Assert.Skip("modelPath not found (checkpoint or fixture missing).");

        using var pipeline = F5TtsPipeline.Load(modelPath);
        Assert.NotNull(pipeline);
        Assert.Equal("F5-TTS", pipeline.Architecture);
        Assert.Equal(24000, pipeline.DefaultSampleRate);

        var request = new AudioGenerationRequest
        {
            Text = "Hello world! Flow matching text to speech.",
            Speed = 1.0f
        };

        var result = pipeline.Generate(request);
        Assert.NotNull(result);
        Assert.Equal(24000, result.SampleRate);
        Assert.True(result.Samples.Length > 0);
        Assert.True(result.Duration.TotalSeconds > 0.5);

        for (int i = 0; i < result.Samples.Length; i++)
        {
            Assert.False(float.IsNaN(result.Samples[i]), $"NaN in F5-TTS sample {i}");
            Assert.False(float.IsInfinity(result.Samples[i]), $"Infinity in F5-TTS sample {i}");
        }
    }

    [Fact]
    public void F5TtsPipeline_VulkanVsCpu_PreservesOutputAndMeasuresSpeed()
    {
        string? modelPath = FindModelPath(ModelFileName);
        if (modelPath is null) Assert.Skip("modelPath not found (checkpoint or fixture missing).");
        OpenTail.Stingray.Vulkan.VulkanBackend vulkan;
        try { vulkan = new OpenTail.Stingray.Vulkan.VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan backend unavailable: {ex.Message}"); return; }

        const int reps = 3;
        var cpuTimes = new double[reps];
        var gpuTimes = new double[reps];
        float[]? cpuAudio = null;
        float[]? gpuAudio = null;
        var request = new AudioGenerationRequest
        {
            Text = "Hello world! Flow matching text to speech, at normal speaking pace.",
            Speed = 1.0f,
            Steps = F5FlowMatchingOde.DefaultSteps,
            Seed = 42
        };

        using (vulkan)
        {
            using (var cpu = F5TtsPipeline.Load(modelPath!))
            {
                _ = cpu.Generate(request with { Text = "Warm up." });
                for (int i = 0; i < reps; i++)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    cpuAudio = cpu.Generate(request).Samples;
                    sw.Stop();
                    cpuTimes[i] = sw.Elapsed.TotalMilliseconds;
                }
            }

            using (var gpu = F5TtsPipeline.Load(modelPath!, backend: vulkan))
            {
                _ = gpu.Generate(request with { Text = "Warm up." });
                for (int i = 0; i < reps; i++)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    gpuAudio = gpu.Generate(request).Samples;
                    sw.Stop();
                    gpuTimes[i] = sw.Elapsed.TotalMilliseconds;
                }
            }
        }

        Assert.NotNull(cpuAudio);
        Assert.NotNull(gpuAudio);
        Assert.Equal(cpuAudio.Length, gpuAudio.Length);
        double dot = 0, normCpu = 0, normGpu = 0;
        for (int i = 0; i < cpuAudio.Length; i++)
        {
            dot += (double)cpuAudio[i] * gpuAudio[i];
            normCpu += (double)cpuAudio[i] * cpuAudio[i];
            normGpu += (double)gpuAudio[i] * gpuAudio[i];
        }
        double waveformCosine = dot / (Math.Sqrt(normCpu) * Math.Sqrt(normGpu));
        float[] cpuMel = new F5MelExtractor().ExtractMel(cpuAudio);
        float[] gpuMel = new F5MelExtractor().ExtractMel(gpuAudio);
        Assert.Equal(cpuMel.Length, gpuMel.Length);
        dot = normCpu = normGpu = 0;
        for (int i = 0; i < cpuMel.Length; i++)
        {
            dot += (double)cpuMel[i] * gpuMel[i];
            normCpu += (double)cpuMel[i] * cpuMel[i];
            normGpu += (double)gpuMel[i] * gpuMel[i];
        }
        double melCosine = dot / (Math.Sqrt(normCpu) * Math.Sqrt(normGpu));
        double rmsRatio = Math.Sqrt(normGpu / normCpu);
        Array.Sort(cpuTimes);
        Array.Sort(gpuTimes);
        Console.WriteLine($"[F5 end-to-end benchmark] real weights, {request.Steps} steps, median of {reps}: CPU={cpuTimes[1]:F0}ms, Vulkan={gpuTimes[1]:F0}ms, speedup={cpuTimes[1] / gpuTimes[1]:F2}x, waveform cosine={waveformCosine:F6}, mel cosine={melCosine:F6}, RMS ratio={rmsRatio:F6}");
        // Waveform cosine alone is phase-sensitive; F5's mel magnitude spectrum reflects the
        // speech content more directly. Loudness ratio guards against a simple scale shift.
        Assert.True(melCosine > 0.99, $"F5 end-to-end CPU/Vulkan mel cosine {melCosine} too low.");
        Assert.InRange(rmsRatio, 0.98, 1.02);
    }
}
