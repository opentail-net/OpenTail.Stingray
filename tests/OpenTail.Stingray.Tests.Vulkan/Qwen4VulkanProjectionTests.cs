using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Vulkan;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanProjectionTests
{
    [Fact]
    public void CheckpointMixerDecodeAgreesWithCpu() => CompareCheckpoint(shared: false);

    [Fact]
    public void CheckpointSharedExpertDecodeAgreesWithCpu() => CompareCheckpoint(shared: true);

    private static void CompareCheckpoint(bool shared)
    {
        string setting = shared ? "STINGRAY_Q4E_TEST_VULKAN_SHARED" : "STINGRAY_Q4E_TEST_VULKAN_MIXERS";
        Assert.SkipUnless(Environment.GetEnvironmentVariable(setting) == "1", $"Set {setting}=1 for the one-token checkpoint comparison.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var mixers = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024);
        using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        if (shared) hybrid.AttachVulkanShared(mixers);
        else hybrid.AttachVulkanMixers(mixers);
        int token = GgufTokenizer.FromGgufModel(model).Encode("Hello")[0];
        float[] expected = cpu.Forward(token, 0).ToArray(), actual = hybrid.Forward(token, 0).ToArray();
        double dot = 0, xx = 0, yy = 0;
        for (int i = 0; i < expected.Length; i++)
        { dot += (double)expected[i] * actual[i]; xx += (double)expected[i] * expected[i]; yy += (double)actual[i] * actual[i]; }
        double cosine = dot / Math.Sqrt(xx * yy);
        Console.WriteLine($"Qwen4 Vulkan {(shared ? "shared expert" : "mixer")} decode logit cosine {cosine:F6}");
        Assert.True(double.IsFinite(cosine) && cosine > 0.98);
    }

    [Fact]
    public void CheckpointSharedPrefillAgreesWithCpu() => ComparePrefill(routed: false);

    [Fact]
    public void CheckpointRoutedPrefillAgreesWithCpu() => ComparePrefill(routed: true);

    [Fact]
    public void CheckpointMixerPrefillAgreesWithCpu() => ComparePrefill(routed: false, mixer: true);

    private static void ComparePrefill(bool routed, bool mixer = false)
    {
        string setting = mixer ? "STINGRAY_Q4E_TEST_VULKAN_MIXER_PREFILL" : routed ? "STINGRAY_Q4E_TEST_VULKAN_EXPERT_PREFILL" : "STINGRAY_Q4E_TEST_VULKAN_SHARED_PREFILL";
        Assert.SkipUnless(Environment.GetEnvironmentVariable(setting) == "1",
            "Opt in to the checkpoint prefill comparison.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var cache = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024);
        using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        if (mixer) hybrid.AttachVulkanMixers(cache);
        else if (routed) hybrid.AttachVulkanExpertPrefill(cache);
        else hybrid.AttachVulkanSharedPrefill(cache);
        int count = mixer ? 20 : routed ? 16 : 8;
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("The capital of France is Paris. The capital of Italy is Rome. "
            + "The capital of Spain is Madrid. The capital of Germany is Berlin.").Take(count).ToArray();
        Assert.Equal(count, tokens.Length);
        float[] expected = cpu.Prefill(tokens).ToArray(), actual = hybrid.Prefill(tokens).ToArray();
        Assert.True(mixer ? cache.ProjectionBatchCalls > 0 : cache.SharedBatchCalls > 0, "No projection ran on Vulkan. Types: " +
            string.Join(", ", tensors.Layers.Where(l => l.FfnGateShexp.HasValue).Select(l =>
                $"{l.FfnGateShexp!.Value.DType}/{l.FfnUpShexp!.Value.DType}/{l.FfnDownShexp!.Value.DType}").Distinct()));
        double dot = 0, xx = 0, yy = 0;
        for (int i = 0; i < expected.Length; i++)
        { dot += (double)expected[i] * actual[i]; xx += (double)expected[i] * expected[i]; yy += (double)actual[i] * actual[i]; }
        double cosine = dot / Math.Sqrt(xx * yy);
        int cpuTop = Array.IndexOf(expected, expected.Max()), gpuTop = Array.IndexOf(actual, actual.Max());
        Console.WriteLine($"Qwen4 Vulkan {(mixer ? "mixer" : routed ? "routed" : "shared")} prefill logit cosine {cosine:F6}, batches={(mixer ? cache.ProjectionBatchCalls : cache.SharedBatchCalls)}, argmax={cpuTop}/{gpuTop}");
        Assert.True(double.IsFinite(cosine) && cosine > 0.98);
        Assert.Equal(cpuTop, gpuTop);
    }

    [Fact]
    public void CheckpointSharedExpertDecodeTiming()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_SHARED_TIMING") == "1",
            "Opt in to the short interleaved checkpoint timing.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var cache = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024);
        using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        hybrid.AttachVulkanShared(cache);
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("The capital of France is Paris. The capital of Italy is Rome.").Take(8).ToArray();
        Assert.Equal(8, tokens.Length);
        float[] Run(Qwen4ExpForwardPass pass, string label)
        {
            pass.ResetCache();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            ReadOnlySpan<float> last = default;
            for (int i = 0; i < tokens.Length; i++) last = pass.Forward(tokens[i], i);
            clock.Stop();
            Console.WriteLine($"QWEN4_SHARED_TIMING {label} tokens={tokens.Length} ms={clock.ElapsedMilliseconds}");
            return last.ToArray();
        }
        float[] expected = Run(cpu, "cpu");
        float[] actual = Run(hybrid, "vulkan");
        Run(hybrid, "vulkan");
        Run(cpu, "cpu");
        double dot = 0, xx = 0, yy = 0;
        for (int i = 0; i < expected.Length; i++)
        { dot += (double)expected[i] * actual[i]; xx += (double)expected[i] * expected[i]; yy += (double)actual[i] * actual[i]; }
        Assert.True(dot / Math.Sqrt(xx * yy) > 0.98);
    }

    [Fact]
    public unsafe void SharedExpertKeepsIntermediatesOnDevice()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int width = 32, hidden = 16;
        float[] gate = new float[width * hidden], up = new float[width * hidden], down = new float[width * hidden];
        float[] input = new float[width], actual = new float[width], expected = new float[width], middle = new float[hidden];
        for (int i = 0; i < gate.Length; i++)
        {
            gate[i] = (i % 7 - 3) * 0.03f;
            up[i] = (i % 11 - 5) * 0.02f;
            down[i] = (i % 13 - 6) * 0.01f;
        }
        for (int i = 0; i < width; i++) input[i] = (i % 5 - 2) * 0.1f;
        for (int r = 0; r < hidden; r++)
        {
            float g = 0, u = 0;
            for (int c = 0; c < width; c++) { g += gate[r * width + c] * input[c]; u += up[r * width + c] * input[c]; }
            middle[r] = g / (1 + MathF.Exp(-g)) * u;
        }
        for (int r = 0; r < width; r++)
            for (int c = 0; c < hidden; c++) expected[r] += down[r * hidden + c] * middle[c];
        fixed (float* g = gate, u = up, d = down)
        {
            var gu = new GgufTensorInfo("gate", 2, [width, hidden], DType.Float32, 0);
            var du = new GgufTensorInfo("down", 2, [hidden, width], DType.Float32, 0);
            var gw = new Qwen4ExpTensorRef("gate", gu, (byte*)g);
            var uw = new Qwen4ExpTensorRef("up", gu, (byte*)u);
            var dw = new Qwen4ExpTensorRef("down", du, (byte*)d);
            using var small = new Qwen4VulkanMixers(gpu, 1);
            Assert.False(small.TryShared(gw, uw, dw, input, actual));
            using var cache = new Qwen4VulkanMixers(gpu, 3L * gate.Length * sizeof(float));
            for (int repeat = 0; repeat < 2; repeat++)
            {
                Assert.True(cache.TryShared(gw, uw, dw, input, actual));
                for (int i = 0; i < width; i++) Assert.InRange(Math.Abs(expected[i] - actual[i]), 0, 0.00001f);
            }
        }
    }

    [Fact]
    public unsafe void MixerCacheProjectsAndEvictsWithinBudget()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int cols = 32, rows = 8;
        float[] a = new float[cols * rows], b = new float[cols * rows], input = new float[cols], result = new float[rows];
        for (int i = 0; i < a.Length; i++) { a[i] = (i % 7 - 3) * 0.1f; b[i] = -a[i]; }
        for (int i = 0; i < cols; i++) input[i] = (i % 5 - 2) * 0.2f;
        fixed (float* pa = a, pb = b)
        {
            var info = new GgufTensorInfo("mixer", 2, [cols, rows], DType.Float32, 0);
            var wa = new Qwen4ExpTensorRef("a", info, (byte*)pa);
            var wb = new Qwen4ExpTensorRef("b", info, (byte*)pb);
            using var cache = new Qwen4VulkanMixers(gpu, a.Length * sizeof(float));
            foreach (var (w, sign) in new[] { (wa, 1f), (wb, -1f), (wa, 1f) })
            {
                Assert.True(cache.TryProject(w, input, result));
                for (int r = 0; r < rows; r++)
                {
                    float expected = 0;
                    for (int c = 0; c < cols; c++) expected += sign * a[r * cols + c] * input[c];
                    Assert.InRange(Math.Abs(result[r] - expected), 0, 0.0001f);
                }
            }
            using var tooSmall = new Qwen4VulkanMixers(gpu, 1);
            Assert.False(tooSmall.TryProject(wa, input, result));
        }
    }

    [Fact]
    public unsafe void CheckpointMixerMatchesCpuWithinQuantizationTolerance()
    {
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var layer = Qwen4ExpTensorSet.Load(model, hp, layers).Layers[0];
        var weight = layer.AttnQkv!.Value;
        Assert.SkipUnless(Qwen4VulkanExperts.Supports(weight.DType), "Unsupported checkpoint mixer dtype.");
        int cols = (int)weight.Info.Dimensions[0], rows = (int)weight.Info.Dimensions[1];
        float[] input = new float[cols], expected = new float[rows], actual = new float[rows];
        for (int i = 0; i < cols; i++) input[i] = (i % 17 - 8) * 0.02f;
        fixed (float* x = input, y = expected)
            Qwen4ExpForwardPass.MatVecLlamaNumerics(y, weight.DataPtr, x, rows, cols, weight.DType);
        using var cache = new Qwen4VulkanMixers(gpu, weight.Info.ByteSize);
        Assert.True(cache.TryProject(weight, input, actual));
        double error = 0, norm = 0;
        for (int i = 0; i < rows; i++) { error += Math.Pow(actual[i] - expected[i], 2); norm += Math.Pow(expected[i], 2); }
        double relative = Math.Sqrt(error / norm);
        Console.WriteLine($"Qwen4 mixer {weight.DType}, relative RMS error {relative:F5}");
        Assert.InRange(relative, 0, 0.05);
    }

    [Fact]
    public unsafe void FloatProjectionMatchesCpu()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int cols = 256, rows = 16;
        float[] weights = new float[cols * rows], input = new float[cols], result = new float[rows];
        for (int i = 0; i < weights.Length; i++) weights[i] = (i % 19 - 9) * 0.01f;
        for (int i = 0; i < cols; i++) input[i] = (i % 13 - 6) * 0.1f;
        fixed (float* ptr = weights)
        {
            var info = new GgufTensorInfo("output.weight", 2, [cols, rows], DType.Float32, 0);
            using var projection = new Qwen4VulkanProjection(gpu, new Qwen4ExpTensorRef(info.Name, info, (byte*)ptr));
            projection.Project(input, result);
        }
        for (int r = 0; r < rows; r++)
        {
            float expected = 0;
            for (int c = 0; c < cols; c++) expected += weights[r * cols + c] * input[c];
            Assert.InRange(Math.Abs(result[r] - expected), 0, 0.0001f);
        }
    }

    [Fact]
    public unsafe void CheckpointOutputMatchesCpuWithinQuantizationTolerance()
    {
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        var info = model.FindTensor("output.weight")!.Value;
        int cols = (int)info.Dimensions[0], rows = (int)info.Dimensions[1];
        float[] input = new float[cols], expected = new float[rows], actual = new float[rows];
        for (int i = 0; i < cols; i++) input[i] = (i % 23 - 11) * 0.03f;
        byte* ptr = model.GetTensorDataPtr(info);
        fixed (float* x = input, y = expected)
            Qwen4ExpForwardPass.MatVecLlamaNumerics(y, ptr, x, rows, cols, info.DType);
        using var projection = new Qwen4VulkanProjection(gpu, new Qwen4ExpTensorRef(info.Name, info, ptr));
        projection.Project(input, actual);
        double error = 0, norm = 0;
        for (int i = 0; i < rows; i++)
        {
            Assert.True(float.IsFinite(actual[i]));
            error += Math.Pow(actual[i] - expected[i], 2);
            norm += Math.Pow(expected[i], 2);
        }
        double relative = Math.Sqrt(error / norm);
        Console.WriteLine($"Qwen4 output {info.DType}, relative RMS error {relative:F5}");
        Assert.InRange(relative, 0, 0.03);
    }

    [Fact]
    public unsafe void CheckpointRoutedExpertMatchesCpu()
    {
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var layer = Qwen4ExpTensorSet.Load(model, hp, layers).Layers[0];
        bool separate = layer.FfnGateExps is not null && layer.FfnUpExps is not null;
        var gateW = (separate ? layer.FfnGateExps : layer.FfnGateUpExps)!.Value;
        var upW = (separate ? layer.FfnUpExps : layer.FfnGateUpExps)!.Value;
        var downW = layer.FfnDownExps!.Value;
        Assert.SkipUnless(Qwen4VulkanExperts.Supports(gateW.DType) && Qwen4VulkanExperts.Supports(upW.DType)
            && Qwen4VulkanExperts.Supports(downW.DType), "Unsupported checkpoint expert dtype.");
        int embed = hp.EmbedDim, inter = (int)gateW.Info.Dimensions[1] / (separate ? 1 : 2);
        float[] input = new float[embed], gate = new float[inter], up = new float[inter], expected = new float[embed];
        float[] actual = new float[embed], g = new float[inter], u = new float[inter], d = new float[embed];
        for (int i = 0; i < embed; i++) input[i] = (i % 17 - 8) * 0.02f;
        static void Project(Qwen4ExpTensorRef w, int offset, float[] x, float[] y)
        {
            long stride = DTypeInfo.ByteSize(w.Info.Dimensions[0], w.DType);
            fixed (float* px = x, py = y)
                Qwen4ExpForwardPass.MatVecLlamaNumerics(py, w.DataPtr + offset * stride, px, y.Length, x.Length, w.DType);
        }
        Project(gateW, 0, input, gate);
        Project(upW, separate ? 0 : inter, input, up);
        for (int i = 0; i < inter; i++) gate[i] = gate[i] / (1 + MathF.Exp(-gate[i])) * up[i];
        Project(downW, 0, gate, expected);
        using var experts = new Qwen4VulkanExperts(gpu, 1);
        experts.Run(layer, input, actual, [0], [1], inter, separate, g, u, d);
        double error = 0, norm = 0;
        for (int i = 0; i < embed; i++)
        {
            Assert.True(float.IsFinite(actual[i]));
            error += Math.Pow(actual[i] - expected[i], 2);
            norm += Math.Pow(expected[i], 2);
        }
        double relative = Math.Sqrt(error / norm);
        Console.WriteLine($"Qwen4 expert {gateW.DType}/{downW.DType}, relative RMS error {relative:F5}");
        Assert.InRange(relative, 0, 0.05);
        Array.Clear(actual);
        experts.Run(layer, input, actual, [0], [1], inter, separate, g, u, d);
    }
    [Fact]
    public unsafe void CheckpointMixerBatchProjectionNumerics()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_MIXER_PREFILL") == "1", "Opt in.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Checkpoint required.");
        using var gpu = new VulkanBackend();
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var cache = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024);
        var candidates = tensors.Layers.SelectMany(l => new[] { l.AttnQkv, l.AttnGate, l.SsmAlpha, l.SsmBeta, l.SsmOut, l.AttnQ, l.AttnK, l.AttnV, l.AttnOut })
            .Where(w => w.HasValue).Select(w => w!.Value).DistinctBy(w => (nint)w.DataPtr).Take(12);
        int checkedCount = 0;
        foreach (var w in candidates)
        {
            int cols = (int)w.Info.Dimensions[0], rows = (int)w.Info.Dimensions[1], n = 20;
            float[] x = new float[n * cols], actual = new float[n * rows], expected = new float[n * rows];
            for (int i = 0; i < x.Length; i++) x[i] = MathF.Sin(i * 0.017f) * 0.03f;
            if (!cache.TryProjectBatch(w, x, actual, n, cols, rows)) continue;
            checkedCount++;
            fixed (float* px = x, py = expected)
                for (int t = 0; t < n; t++) Qwen4ExpForwardPass.MatVecLlamaNumerics(py + t * rows, w.DataPtr, px + t * cols, rows, cols, w.DType);
            double err = 0, norm = 0;
            for (int i = 0; i < actual.Length; i++) { err += Math.Pow(actual[i] - expected[i], 2); norm += Math.Pow(expected[i], 2); }
            Console.WriteLine($"{w.Name} {w.DType} {cols}x{rows} relative={Math.Sqrt(err / norm):F6}");
            Assert.InRange(Math.Sqrt(err / norm), 0, 0.01);
        }
    }
}
