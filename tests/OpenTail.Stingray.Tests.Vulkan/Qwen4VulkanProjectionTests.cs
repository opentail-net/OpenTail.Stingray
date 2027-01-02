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

    [Fact]
    public void CheckpointRoutedSparsePrefillAgreesWithCpu() => ComparePrefill(routed: true, sparseRows: 4);

    private static void ComparePrefill(bool routed, bool mixer = false, int sparseRows = 0)
    {
        string setting = sparseRows > 0 ? "STINGRAY_Q4E_TEST_VULKAN_SPARSE_PREFILL" :
            mixer ? "STINGRAY_Q4E_TEST_VULKAN_MIXER_PREFILL" : routed ? "STINGRAY_Q4E_TEST_VULKAN_EXPERT_PREFILL" : "STINGRAY_Q4E_TEST_VULKAN_SHARED_PREFILL";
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
        bool cpuSingles = routed && (sparseRows > 0 || Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_CPU_SINGLE") == "1");
        bool reuseRouted = cpuSingles || routed && Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_PREFILL_SCRATCH") == "1";
        using var cache = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024, reuseRoutedUploads: reuseRouted);
        using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        if (sparseRows > 0)
        {
            hybrid.VulkanRoutedCpuSingletonsEnabled = true;
            hybrid.VulkanRoutedCpuMaxRows = sparseRows;
        }
        if (mixer) hybrid.AttachVulkanMixers(cache);
        else if (routed) hybrid.AttachVulkanExpertPrefill(cache);
        else hybrid.AttachVulkanSharedPrefill(cache);
        int count = mixer ? 20 : routed ? 16 : 8;
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("The capital of France is Paris. The capital of Italy is Rome. "
            + "The capital of Spain is Madrid. The capital of Germany is Berlin.").Take(count).ToArray();
        Assert.Equal(count, tokens.Length);
        float[] expected = cpu.Prefill(tokens).ToArray(), actual = hybrid.Prefill(tokens).ToArray();
        if (reuseRouted)
        {
            var stats = cache.RoutedUploadStats;
            Assert.True(stats.Allocations > 0 && stats.Reloads > 0 && stats.UploadedBytes > 0);
            Console.WriteLine($"Routed prefill slots: allocations={stats.Allocations} reloads={stats.Reloads} scratchHits={stats.Hits} residentCacheHits={stats.CacheHits} residentBytes={stats.ResidentBytes} uploadedBytes={stats.UploadedBytes}.");
        }
        if (cpuSingles)
        {
            Assert.True(hybrid.VulkanRoutedCpuSingletonGroups > 0);
            Assert.Equal(0, cache.RoutedBatchCalls);
            if (sparseRows > 0) Assert.True(hybrid.VulkanRoutedCpuSparseGroups > hybrid.VulkanRoutedCpuSingletonGroups);
            Console.WriteLine($"Routed CPU groups: {hybrid.VulkanRoutedCpuSparseGroups} (singletons {hybrid.VulkanRoutedCpuSingletonGroups}); dense Vulkan batches: {cache.SharedBatchCalls}.");
        }
        Assert.True(mixer ? cache.ProjectionBatchCalls > 0 : cpuSingles ? cache.SharedBatchCalls > 0 : routed ? cache.RoutedBatchCalls > 0 : cache.SharedBatchCalls > 0, "No projection ran on Vulkan. Types: " +
            string.Join(", ", tensors.Layers.Where(l => l.FfnGateShexp.HasValue).Select(l =>
                $"{l.FfnGateShexp!.Value.DType}/{l.FfnUpShexp!.Value.DType}/{l.FfnDownShexp!.Value.DType}").Distinct()));
        double dot = 0, xx = 0, yy = 0;
        for (int i = 0; i < expected.Length; i++)
        { dot += (double)expected[i] * actual[i]; xx += (double)expected[i] * expected[i]; yy += (double)actual[i] * actual[i]; }
        double cosine = dot / Math.Sqrt(xx * yy);
        int cpuTop = Array.IndexOf(expected, expected.Max()), gpuTop = Array.IndexOf(actual, actual.Max());
        Console.WriteLine($"Qwen4 Vulkan {(mixer ? "mixer" : routed ? "routed" : "shared")} prefill logit cosine {cosine:F6}, batches={(mixer ? cache.ProjectionBatchCalls : routed ? cache.RoutedBatchCalls : cache.SharedBatchCalls)}, argmax={cpuTop}/{gpuTop}");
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
            var stats = cache.CacheStats;
            Assert.Equal(0L, stats.Hits);
            Assert.Equal(3L, stats.Misses);
            Assert.Equal(2L, stats.Evictions);
            Assert.Equal(3L * a.Length * sizeof(float), stats.UploadedBytes);
            Assert.Equal((long)a.Length * sizeof(float), stats.ResidentBytes);
            using var report = new StringWriter();
            cache.WriteProfile(report);
            Assert.Contains("misses=3 evictions=2", report.ToString());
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
    public unsafe void BatchedFloatOutputProjectionMatchesCpu()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int cols = 256, rows = 32, tokens = 17;
        var random = new Random(101);
        float[] Data(int n) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 0.2 - 0.1)).ToArray();
        float[] weights = Data(cols * rows), input = Data(tokens * cols), output = new float[tokens * rows];
        fixed (float* ptr = weights)
        {
            var info = new GgufTensorInfo("output.weight", 2, [cols, rows], DType.Float32, 0);
            using var projection = new Qwen4VulkanProjection(gpu, new Qwen4ExpTensorRef(info.Name, info, (byte*)ptr));
            Assert.True(projection.TryProjectBatch(input, output, tokens));
            Assert.Equal(1, projection.BatchCalls);
        }
        for (int t = 0; t < tokens; t++)
            for (int r = 0; r < rows; r++)
            {
                float expected = 0;
                for (int c = 0; c < cols; c++) expected += input[t * cols + c] * weights[r * cols + c];
                Assert.InRange(Math.Abs(output[t * rows + r] - expected), 0, 0.00001f);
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

    [Fact]
    public void CheckpointGdnScanSmokeTest() => CompareGdnOrQsa(false);

    [Fact]
    public void CheckpointQsaSmokeTest() => CompareGdnOrQsa(true);

    [Fact]
    public void CheckpointHcSmokeTest() => CompareGdnOrQsa(false, true);

    [Fact]
    public void CheckpointPleSmokeTest() => CompareGdnOrQsa(false, ple: true);

    [Fact]
    public void CheckpointRouterSmokeTest() => CompareGdnOrQsa(false, router: true);

    private static void CompareGdnOrQsa(bool attention, bool hc = false, bool ple = false, bool router = false)
    {
        string setting = router ? "STINGRAY_Q4E_TEST_VULKAN_ROUTER" : ple ? "STINGRAY_Q4E_TEST_VULKAN_PLE" : hc ? "STINGRAY_Q4E_TEST_VULKAN_HC" : attention ? "STINGRAY_Q4E_TEST_VULKAN_QSA" : "STINGRAY_Q4E_TEST_VULKAN_GDN";
        Assert.SkipUnless(Environment.GetEnvironmentVariable(setting) == "1", "Opt in to the checkpoint comparison.");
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
        using var scan = new Qwen4VulkanGdn(gpu);
        using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 64);
        using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 64);
        using var qsa = new Qwen4VulkanQsa(gpu);
        using var hcOps = new Qwen4VulkanHc(gpu);
        using var pleOps = new Qwen4VulkanPle(gpu);
        using var routerOps = new Qwen4VulkanRouter(gpu);
        if (router) hybrid.AttachVulkanRouter(routerOps); else if (ple) hybrid.AttachVulkanPle(pleOps); else if (hc) hybrid.AttachVulkanHc(hcOps); else if (attention) hybrid.AttachVulkanQsa(qsa); else hybrid.AttachVulkanGdn(scan);
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("The capital of France is Paris. The capital of Italy is Rome. "
            + "The capital of Spain is Madrid. The capital of Germany is Berlin.").Take(20).ToArray();
        Assert.Equal(20, tokens.Length);
        static double Cosine(float[] a, float[] b)
        {
            double dot = 0, xx = 0, yy = 0;
            for (int i = 0; i < a.Length; i++) { dot += (double)a[i] * b[i]; xx += (double)a[i] * a[i]; yy += (double)b[i] * b[i]; }
            return dot / Math.Sqrt(xx * yy);
        }
        float[] expected = cpu.Prefill(tokens).ToArray(), actual = hybrid.Prefill(tokens).ToArray();
        double prefill = Cosine(expected, actual);
        Console.WriteLine($"Qwen4 Vulkan prefill cosine {prefill:F6}, argmax {Array.IndexOf(expected, expected.Max())}/{Array.IndexOf(actual, actual.Max())}, calls={(router ? routerOps.Calls : ple ? pleOps.StepCalls : hc ? hcOps.CombineCalls : attention ? qsa.Calls : scan.ScanCalls)}");
        Assert.True(router ? routerOps.Calls > 0 : ple ? pleOps.StepCalls > 0 && pleOps.ProjectionCalls > 0 : hc ? hcOps.CombineCalls > 0 && hcOps.MixCalls > 0 : attention ? qsa.Calls > 0 : scan.ScanCalls > 0);
        Assert.True(double.IsFinite(prefill) && prefill > 0.90);
        Assert.Equal(Array.IndexOf(expected, expected.Max()), Array.IndexOf(actual, actual.Max()));
        for (int i = 0; i < 3; i++)
        {
            int token = 100 + i;
            expected = cpu.Forward(token, tokens.Length + i).ToArray();
            actual = hybrid.Forward(token, tokens.Length + i).ToArray();
            double cosine = Cosine(expected, actual);
            Console.WriteLine($"Qwen4 Vulkan decode {i} cosine {cosine:F6}, argmax {Array.IndexOf(expected, expected.Max())}/{Array.IndexOf(actual, actual.Max())}");
            Assert.True(double.IsFinite(cosine) && cosine > 0.90);
            Assert.Equal(Array.IndexOf(expected, expected.Max()), Array.IndexOf(actual, actual.Max()));
        }
    }

    [Fact]
    public void GdnSigmoidScanMatchesCpuStateAndOutput()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var scan = new Qwen4VulkanGdn(gpu);
        const int heads = 2, dim = 128, tokens = 20, width = heads * dim;
        var random = new Random(17);
        float[] Data(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale).ToArray();
        var q = Data(tokens * width, 0.08f); var k = Data(tokens * width, 0.08f);
        var v = Data(tokens * width, 0.7f); var z = Data(tokens * width, 3);
        var alpha = Data(tokens * heads, 1); var beta = Data(tokens * heads, 1);
        var a = new float[] { -1, -2 }; var dt = new float[] { -1, -1 };
        var norm = Enumerable.Repeat(1f, dim).ToArray();
        var state = Data(width * dim, 0.01f); var cpuState = (float[])state.Clone();
        var expected = new float[tokens * width]; var actual = new float[tokens * width];
        for (int t = 0; t < tokens; t++)
            OpenTail.Stingray.Cpu.GdnKernels.GdnRecurrenceDecode(q.AsSpan(t * width, width), k.AsSpan(t * width, width),
                v.AsSpan(t * width, width), alpha.AsSpan(t * heads, heads), beta.AsSpan(t * heads, heads), a, dt, norm,
                z.AsSpan(t * width, width), cpuState, expected.AsSpan(t * width, width), heads, dim, 1e-6f, useSigmoidGate: true);
        Assert.True(scan.TryScan(q, k, v, alpha, beta, a, dt, norm, z, state, actual, tokens, heads, dim, 1e-6f));
        static double Relative(float[] a, float[] b)
        {
            double err = 0, norm = 0;
            for (int i = 0; i < a.Length; i++) { err += Math.Pow(a[i] - b[i], 2); norm += (double)a[i] * a[i]; }
            return Math.Sqrt(err / norm);
        }
        double outputError = Relative(expected, actual), stateError = Relative(cpuState, state);
        Console.WriteLine($"GDN sigmoid output relative {outputError:F8}, state relative {stateError:F8}");
        Assert.InRange(outputError, 0, 0.0001);
        Assert.InRange(stateError, 0, 0.0001);
    }

    [Fact]
    public void QsaGqaSelectionMatchesCpu()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var qsa = new Qwen4VulkanQsa(gpu);
        const int heads = 4, kvHeads = 2, dim = 128, count = 17;
        var random = new Random(19);
        float[] Data(int n) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
        var q = Data(heads * dim);
        var keys = Enumerable.Range(0, count).Select(_ => Data(kvHeads * dim)).ToList();
        var vals = Enumerable.Range(0, count).Select(_ => Data(kvHeads * dim)).ToList();
        var selected = Enumerable.Range(0, count).Select(i => i % 3 != 0).ToArray();
        float[] expected = new float[heads * dim], actual = new float[heads * dim], scores = new float[heads * count];
        for (int kv = 0; kv < kvHeads; kv++)
            Qwen4ExpForwardPass.QsaAttendKvGroup(q, kv * (heads / kvHeads) * dim, heads / kvHeads,
                keys, vals, kv * dim, dim, count, selected, 1 / MathF.Sqrt(dim), scores, expected,
                kv * (heads / kvHeads) * dim);
        Assert.True(qsa.TryAttend(q, keys, vals, selected, count, heads, kvHeads, dim, actual));
        for (int i = 0; i < actual.Length; i++) Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 0.00001f);
    }

    [Fact]
    public void BatchedQsaSelectionsMatchCpu()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var qsa = new Qwen4VulkanQsa(gpu);
        const int heads = 8, kvHeads = 2, dim = 128, count = 23, tokens = 5;
        var random = new Random(47);
        float[] Data(int n) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
        float[][] queries = Enumerable.Range(0, tokens + 1).Select(_ => Data(heads * dim)).ToArray();
        var keys = Enumerable.Range(0, count).Select(_ => Data(kvHeads * dim)).ToList();
        var vals = Enumerable.Range(0, count).Select(_ => Data(kvHeads * dim)).ToList();
        bool[]?[] masks = Enumerable.Range(0, tokens + 1)
            .Select(t => t % 2 == 0 ? null : Enumerable.Range(0, count).Select(k => (k + t) % 3 != 0).ToArray()).ToArray();
        int[] counts = Enumerable.Range(0, tokens + 1).Select(t => count - t).ToArray();
        float[] actual = new float[tokens * heads * dim], expected = new float[actual.Length];
        for (int t = 0; t < tokens; t++)
        {
            float[] scores = new float[heads * count];
            for (int kv = 0; kv < kvHeads; kv++)
                Qwen4ExpForwardPass.QsaAttendKvGroup(queries[t + 1], kv * (heads / kvHeads) * dim, heads / kvHeads,
                    keys, vals, kv * dim, dim, counts[t + 1], masks[t + 1], 1 / MathF.Sqrt(dim), scores,
                    expected, (t * heads + kv * (heads / kvHeads)) * dim);
        }
        Assert.True(qsa.TryAttendBatch(queries, masks, counts, 1, tokens, keys, vals, heads, kvHeads, dim, actual));
        Assert.Equal(1, qsa.BatchCalls);
        for (int i = 0; i < actual.Length; i++) Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 0.00001f);
        float[][] gates = Enumerable.Range(0, tokens + 1).Select(_ => Data(heads * dim)).ToArray();
        gates[1][0] = -100; gates[1][1] = 100;
        for (int t = 0; t < tokens; t++)
            Qwen4ExpQsa.ApplyAttentionGate(expected.AsSpan(t * heads * dim, heads * dim), gates[t + 1]);
        Assert.True(qsa.TryAttendBatch(queries, masks, counts, 1, tokens, keys, vals, heads, kvHeads, dim, actual, gates));
        for (int i = 0; i < actual.Length; i++) Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 0.00001f);
        Assert.False(qsa.TryAttendBatch(queries, masks, counts, 1, tokens, keys, vals, heads, kvHeads, dim, actual, gates[..2]));
    }

    [Fact]
    public void BatchedQsaIndexerScoresMatchCpu()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var qsa = new Qwen4VulkanQsa(gpu, scoreIndexer: true, cacheKv: true);
        const int heads = 4, dim = 128, pools = 31, tokens = 5;
        var random = new Random(71);
        float[] Data(int n) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
        float[]?[] queries = Enumerable.Range(0, tokens + 1).Select(_ => Data(heads * dim)).ToArray();
        var keys = Enumerable.Range(0, pools).Select(_ => Data(dim)).ToList();
        int[] counts = Enumerable.Range(0, tokens + 1).Select(t => pools - t).ToArray();
        Assert.True(qsa.TryScoreBatch(queries, counts, 1, tokens, keys, heads, dim, out var scores, out int stride));
        Assert.Equal(1, qsa.IndexerCalls);
        for (int t = 0; t < tokens; t++)
            for (int p = 0; p < counts[t + 1]; p++)
            {
                float expected = Qwen4ExpQsa.ComputeBlockScore(queries[t + 1]!, keys[p], heads, dim);
                Assert.InRange(Math.Abs(scores[t * stride + p] - expected), 0, 0.00002f);
            }
        Assert.Equal(pools - 1, qsa.IndexRowsUploaded);
        counts[1] = pools;
        Assert.True(qsa.TryScoreBatch(queries, counts, 1, tokens, keys, heads, dim, out scores, out stride));
        Assert.Equal(pools, qsa.IndexRowsUploaded);
        keys[^1] = Data(dim);
        Assert.True(qsa.TryScoreBatch(queries, counts, 1, tokens, keys, heads, dim, out scores, out stride));
        Assert.Equal(2 * pools, qsa.IndexRowsUploaded);
        Assert.InRange(Math.Abs(scores[pools - 1] - Qwen4ExpQsa.ComputeBlockScore(queries[1]!, keys[^1], heads, dim)), 0, 0.00002f);
    }

    [Fact]
    public void QsaDeviceCacheHandlesAppendRollbackAndReplacement()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var cached = new Qwen4VulkanQsa(gpu, cacheKv: true);
        using var uncached = new Qwen4VulkanQsa(gpu);
        const int heads = 4, kv = 2, dim = 128;
        var random = new Random(83);
        float[] Data(int n) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
        var keys = Enumerable.Range(0, 3).Select(_ => Data(kv * dim)).ToList();
        var vals = Enumerable.Range(0, 3).Select(_ => Data(kv * dim)).ToList();
        float[] query = Data(heads * dim), a = new float[heads * dim], b = new float[heads * dim];
        void Compare()
        {
            Assert.True(cached.TryAttend(query, keys, vals, null, keys.Count, heads, kv, dim, a));
            Assert.True(uncached.TryAttend(query, keys, vals, null, keys.Count, heads, kv, dim, b));
            for (int i = 0; i < a.Length; i++) Assert.InRange(Math.Abs(a[i] - b[i]), 0, 0.00001f);
        }
        Compare(); Assert.Equal(3, cached.KvRowsUploaded);
        Compare(); Assert.Equal(3, cached.KvRowsUploaded);
        for (int i = 0; i < 2; i++) { keys.Add(Data(kv * dim)); vals.Add(Data(kv * dim)); }
        Compare(); Assert.Equal(5, cached.KvRowsUploaded);
        keys[4] = Data(kv * dim); vals[4] = Data(kv * dim);
        Compare(); Assert.Equal(10, cached.KvRowsUploaded);
        keys.RemoveRange(3, 2); vals.RemoveRange(3, 2);
        Compare(); Assert.Equal(13, cached.KvRowsUploaded);
    }

    [Fact]
    public void GdnDeviceCacheDetectsHostStateChanges()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var cached = new Qwen4VulkanGdn(gpu, cacheStates: true);
        using var uncached = new Qwen4VulkanGdn(gpu);
        const int heads = 2, dim = 128, tokens = 2, width = heads * dim;
        var random = new Random(91);
        float[] Data(int n, float scale) => Enumerable.Range(0, n)
            .Select(_ => (float)(random.NextDouble() * 2 - 1) * scale).ToArray();
        var q = Data(tokens * width, 0.1f); var k = Data(tokens * width, 0.1f);
        var v = Data(tokens * width, 0.5f); var z = Data(tokens * width, 1);
        var alpha = Data(tokens * heads, 1); var beta = Data(tokens * heads, 1);
        float[] a = [-1, -2], dt = [-1, -1], norm = Enumerable.Repeat(1f, dim).ToArray();
        var state = Data(width * dim, 0.01f); var reference = (float[])state.Clone();
        var actual = new float[tokens * width]; var expected = new float[actual.Length];
        void Scan()
        {
            Assert.True(cached.TryScan(q, k, v, alpha, beta, a, dt, norm, z, state, actual, tokens, heads, dim, 1e-6f, 3));
            Assert.True(uncached.TryScan(q, k, v, alpha, beta, a, dt, norm, z, reference, expected, tokens, heads, dim, 1e-6f));
            for (int i = 0; i < state.Length; i++) Assert.InRange(Math.Abs(state[i] - reference[i]), 0, 0.000001f);
            for (int i = 0; i < actual.Length; i++) Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 0.000001f);
        }
        Scan(); Assert.Equal(1, cached.StateUploads);
        Scan(); Assert.Equal(1, cached.StateUploads);
        state[0] = reference[0] = 0.75f;
        Scan(); Assert.Equal(2, cached.StateUploads);
    }

    [Fact]
    public void RoutedScatterAndReductionMatchTopKOrder()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int tokens = 3, topK = 2, width = 5;
        var owned = new List<Tensor>();
        Tensor Buffer(int n) { var t = gpu.Allocate(TensorShape.D1(n), exact: true); owned.Add(t); return t; }
        try
        {
            var input = Buffer(tokens * width); var pairs = Buffer(tokens * topK * width);
            var ids = Buffer(tokens); var weights = Buffer(tokens * topK); var output = Buffer(tokens * width); var unused = Buffer(1);
            float[] w = [0.25f, 0.75f, 0.6f, 0.4f, 0.1f, 0.9f];
            gpu.UploadInto(weights, w);
            float[] all = Enumerable.Range(0, tokens * topK * width).Select(i => i * 0.13f - 2).ToArray();
            foreach (int[] indices in new int[][] { [5, 0, 3], [1, 2, 4] })
            {
                float[] rows = new float[tokens * width];
                for (int t = 0; t < tokens; t++) all.AsSpan(indices[t] * width, width).CopyTo(rows.AsSpan(t * width));
                gpu.UploadInto(input, rows);
                gpu.UploadInto(ids, System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(indices.AsSpan()));
                gpu.Qwen4RouteCombine(input, pairs, ids, unused, unused, width, tokens, topK, reduce: false);
            }
            gpu.Qwen4RouteCombine(pairs, pairs, unused, weights, output, width, tokens, topK, reduce: true);
            float[] actual = new float[tokens * width];
            gpu.Download(output, actual);
            for (int t = 0; t < tokens; t++)
                for (int d = 0; d < width; d++)
                {
                    float expected = 0;
                    for (int k = 0; k < topK; k++) expected += all[(t * topK + k) * width + d] * w[t * topK + k];
                    Assert.InRange(Math.Abs(actual[t * width + d] - expected), 0, 0.000001f);
                }
        }
        finally { foreach (var tensor in owned) gpu.Free(tensor); }
    }

    [Fact]
    public void HcCombineMatchesCpu()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var hcOps = new Qwen4VulkanHc(gpu);
        const int tokens = 5, hc = 4, width = 2048;
        var random = new Random(29);
        float[] Data(int n) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
        var actual = Data(tokens * hc * width); var expected = (float[])actual.Clone();
        var block = Data(tokens * width); var inject = Data(tokens * hc);
        for (int t = 0; t < tokens; t++)
            Qwen4ExpGatedResidual.Combine(expected.AsSpan(t * hc * width, hc * width), block.AsSpan(t * width, width),
                inject.AsSpan(t * hc, hc), hc, width);
        hcOps.Combine(actual, block, inject, hc, width, tokens);
        for (int i = 0; i < actual.Length; i++) Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 0.000001f);
    }

    [Fact]
    public void PleBatchMatchesSequentialStepsAndHistory()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var ple = new Qwen4VulkanPle(gpu);
        const int width = 513, hc = 3, full = width * hc, kernel = 3, dilation = 2, slots = 5;
        var random = new Random(113);
        float[] Data(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale).ToArray();
        var nk = Data(full, 0.2f); var nq = Data(full, 0.2f); var nc = Data(full, 0.2f);
        var conv = Data(full * kernel, 0.3f);
        var history = Data(full * slots, 1);
        foreach (int tokens in new[] { 1, 4, 9, 16 })
        {
            var keys = Data(full * tokens, 1); var values = Data(width * tokens, 1);
            var actual = Data(full * tokens, 1); var expected = (float[])actual.Clone();
            var actualHist = (float[])history.Clone(); var expectedHist = (float[])history.Clone();
            for (int t = 0; t < tokens; t++)
                Assert.True(ple.TryStep(keys.AsSpan(t * full, full), expected.AsSpan(t * full, full),
                    values.AsSpan(t * width, width), nk, nq, nc, expectedHist, conv, width, hc, kernel, dilation, slots, 1e-6f));
            Assert.True(ple.TryBatch(keys, actual, values, nk, nq, nc, actualHist, conv, width, hc, kernel, dilation, slots, 1e-6f, tokens));
            for (int i = 0; i < actual.Length; i++) Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 0.00002f);
            for (int i = 0; i < actualHist.Length; i++) Assert.InRange(Math.Abs(actualHist[i] - expectedHist[i]), 0, 0.00002f);
        }
        Assert.Equal(4, ple.BatchCalls);
    }

    [Fact]
    public void PleStepMatchesCpuAndHistory()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var ple = new Qwen4VulkanPle(gpu);
        const int hc = 4, width = 2048, full = hc * width, kernel = 3, dilation = 2, slots = 5;
        var random = new Random(31);
        float[] Data(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale).ToArray();
        var key = Data(full, 1); var res = Data(full, 1); var value = Data(width, 1);
        var nk = Data(full, 0.2f); var nq = Data(full, 0.2f); var nc = Data(full, 0.2f);
        var history = Data(full * slots, 1); var conv = Data(full * kernel, 0.3f);
        var expected = (float[])res.Clone(); var expectedHist = (float[])history.Clone();
        var kn = new float[full]; var qn = new float[full]; var gate = new float[hc]; var gated = new float[full];
        var next = new float[full]; var convOut = new float[full];
        for (int t = 0; t < 3; t++)
        {
            Qwen4ExpPle.GroupedRmsNorm(key, nk, kn, hc, width, 1e-6f);
            Qwen4ExpPle.GroupedRmsNorm(expected, nq, qn, hc, width, 1e-6f);
            Qwen4ExpPle.ComputePleGate(kn, qn, gate, hc, width);
            for (int c = 0; c < hc; c++) for (int d = 0; d < width; d++) gated[c * width + d] = value[d] * gate[c];
            Qwen4ExpPle.GroupedRmsNorm(gated, nc, next, hc, width, 1e-6f);
            expectedHist.AsSpan(full).CopyTo(expectedHist); next.CopyTo(expectedHist.AsSpan((slots - 1) * full));
            Qwen4ExpPle.StepDilatedConv(expectedHist, conv, convOut, full, kernel, dilation, slots);
            for (int i = 0; i < full; i++) expected[i] += gated[i] + convOut[i];
            Assert.True(ple.TryStep(key, res, value, nk, nq, nc, history, conv, width, hc, kernel, dilation, slots, 1e-6f));
            for (int i = 0; i < full; i++) Assert.InRange(Math.Abs(res[i] - expected[i]), 0, 0.0001f);
            for (int i = 0; i < history.Length; i++) Assert.InRange(Math.Abs(history[i] - expectedHist[i]), 0, 0.0001f);
        }
    }

    [Fact]
    public void RouterMatchesCpuIncludingTies()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var router = new Qwen4VulkanRouter(gpu);
        const int experts = 256, top = 8, tokens = 5;
        var random = new Random(47);
        var logits = Enumerable.Range(0, experts * tokens).Select(_ => (float)(random.NextDouble() * 20 - 10)).ToArray();
        Array.Clear(logits, 0, experts);
        logits[experts] = logits[experts + 1] = 20;
        var indices = new int[tokens * top]; var weights = new float[tokens * top];
        var expectedI = new int[top]; var expectedW = new float[top];
        router.Route(logits, indices, weights, experts, top, tokens, 1.5f);
        for (int t = 0; t < tokens; t++)
        {
            Qwen4ExpMoeRouting.Route(logits.AsSpan(t * experts, experts), top, 1.5f, expectedI, expectedW);
            for (int k = 0; k < top; k++)
            {
                Assert.Equal(expectedI[k], indices[t * top + k]);
                Assert.InRange(Math.Abs(expectedW[k] - weights[t * top + k]), 0, 0.000001f);
            }
        }
    }

    [Fact]
    public void CheckpointCombinedVulkanGreedyComparison()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_GREEDY") == "1",
            "Opt in to the multi-prompt Vulkan checkpoint comparison.");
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
        using var output = new Qwen4VulkanProjection(gpu, tensors.Output);
        using var experts = new Qwen4VulkanExperts(gpu, deviceActivation:
            Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_DEVICE_ACT") == "1");
        using var mixers = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024, reuseRoutedUploads:
            Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_CPU_SINGLE") == "1" ||
            Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_PREFILL_SCRATCH") == "1");
        using var gdn = new Qwen4VulkanGdn(gpu, cacheStates: true);
        using var qsa = new Qwen4VulkanQsa(gpu, scoreIndexer: true, cacheKv: true);
        using var hc = new Qwen4VulkanHc(gpu, roundQ8Activations:
            Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_HC_ROUND") == "1");
        using var ple = new Qwen4VulkanPle(gpu);
        using var router = new Qwen4VulkanRouter(gpu);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        List<string> mismatches = [];
        foreach (string prompt in new[]
        {
            "Explain why the sky appears blue.",
            "Write a C# function that reverses a string.",
            "Return a JSON object with the keys name and count."
        })
        {
            using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
            using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
            hybrid.AttachVulkanProjection(output); hybrid.AttachVulkanExperts(experts); hybrid.AttachVulkanMixers(mixers);
            hybrid.AttachVulkanShared(mixers); hybrid.AttachVulkanSharedPrefill(mixers); hybrid.AttachVulkanExpertPrefill(mixers);
            hybrid.AttachVulkanGdn(gdn); hybrid.AttachVulkanQsa(qsa); hybrid.AttachVulkanHc(hc);
            hybrid.AttachVulkanPle(ple); hybrid.AttachVulkanRouter(router);
            var tokens = tokenizer.Encode(prompt).Take(96).ToArray();
            Assert.NotEmpty(tokens);
            static int ArgMax(ReadOnlySpan<float> logits)
            {
                int best = 0;
                for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
                return best;
            }
            int expected = ArgMax(cpu.Prefill(tokens)), actual = ArgMax(hybrid.Prefill(tokens));
            for (int step = 0; step < 8; step++)
            {
                Console.WriteLine($"Vulkan greedy prompt={prompt} step={step} CPU={expected} Vulkan={actual}");
                if (expected != actual) { mismatches.Add($"\'{prompt}\' step {step}: {expected} vs {actual}"); break; }
                if (step < 7)
                {
                    expected = ArgMax(cpu.Forward(expected, tokens.Length + step));
                    actual = ArgMax(hybrid.Forward(actual, tokens.Length + step));
                }
            }
        }
        Assert.True(mismatches.Count == 0, string.Join(Environment.NewLine, mismatches));
    }

    [Fact]
    public void CheckpointRoutedPrefillWorkspaceProfile()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_WORKSPACE_PROFILE") == "1",
            "Opt in to the single-pass checkpoint workspace profile.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var process = System.Diagnostics.Process.GetCurrentProcess();
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("The capital of France is Paris. The capital of Italy is Rome. "
            + "The capital of Spain is Madrid. The capital of Germany is Berlin.").Take(16).ToArray();
        Assert.Equal(16, tokens.Length);
        using var mixers = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024, reuseRoutedUploads: true);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        pass.AttachVulkanExpertPrefill(mixers);
        process.Refresh();
        long before = process.WorkingSet64;
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var logits = pass.Prefill(tokens);
        timer.Stop();
        process.Refresh();
        Assert.True(float.IsFinite(logits[0]));
        Assert.True(mixers.RoutedBatchCalls > 0);
        Assert.True(mixers.WorkspaceBytes > 0 && mixers.RoutedUploadStats.ResidentBytes > 0);
        Console.WriteLine($"Routed prefill: {timer.Elapsed.TotalMilliseconds:F1} ms, process working set {before / 1048576} -> " +
            $"{process.WorkingSet64 / 1048576} MiB, process peak {process.PeakWorkingSet64 / 1048576} MiB; " +
            $"logical resident weights {mixers.CacheStats.ResidentBytes + mixers.RoutedUploadStats.ResidentBytes} bytes, " +
            $"mixer workspace {mixers.WorkspaceBytes} bytes, uploaded {mixers.RoutedUploadStats.UploadedBytes} bytes. " +
            "Workspace excludes private projection buffers, host arrays and driver overhead.");
    }

    [Fact]
    public void CheckpointRoutedSingletonPrefillTiming()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_SINGLETON_TIMING") == "1",
            "Opt in to the bounded routed-prefill comparison.");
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
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("The capital of France is Paris. The capital of Italy is Rome. "
            + "The capital of Spain is Madrid. The capital of Germany is Berlin.").Take(16).ToArray();
        Assert.Equal(16, tokens.Length);
        using var fullCache = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024, reuseRoutedUploads: true);
        using var splitCache = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024, reuseRoutedUploads: true);
        using var sparseCache = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024, reuseRoutedUploads: true);

        (double Ms, int Top) Run(bool split, string phase, int maxRows = 1)
        {
            var cache = !split ? fullCache : maxRows > 1 ? sparseCache : splitCache;
            long before = cache.RoutedUploadStats.UploadedBytes;
            using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
            pass.VulkanRoutedCpuSingletonsEnabled = split;
            pass.VulkanRoutedCpuMaxRows = maxRows;
            pass.AttachVulkanExpertPrefill(cache);
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            ReadOnlySpan<float> logits = pass.Prefill(tokens);
            double ms = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            int top = 0;
            for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[top]) top = i;
            Assert.True(split ? pass.VulkanRoutedCpuSingletonGroups > 0 : cache.RoutedBatchCalls > 0);
            Console.WriteLine($"Routed prefill {phase} split={split} maxRows={maxRows} ms={ms:F1} uploadedBytes={cache.RoutedUploadStats.UploadedBytes - before} cpuGroups={pass.VulkanRoutedCpuSparseGroups} argmax={top}");
            return (ms, top);
        }

        if (Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_SPARSE_TIMING") == "1")
        {
            Run(true, "warmup", 1); Run(true, "warmup", 4);
            var one1 = Run(true, "timed", 1); var four1 = Run(true, "timed", 4);
            var four2 = Run(true, "timed", 4); var one2 = Run(true, "timed", 1);
            Assert.Equal(one1.Top, four1.Top); Assert.Equal(one1.Top, four2.Top); Assert.Equal(one1.Top, one2.Top);
            Console.WriteLine($"Routed prefill mean maxRows=1 {(one1.Ms + one2.Ms) / 2:F1} ms; maxRows=4 {(four1.Ms + four2.Ms) / 2:F1} ms.");
            return;
        }

        (double Ms, int Top) RunCpu(string phase)
        {
            using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            ReadOnlySpan<float> logits = pass.Prefill(tokens);
            double ms = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            int top = 0;
            for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[top]) top = i;
            Console.WriteLine($"Routed prefill {phase} CPU ms={ms:F1} argmax={top}");
            return (ms, top);
        }

        if (Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_SPARSE_CPU_BASELINE") == "1")
        {
            RunCpu("warmup"); Run(true, "warmup", 4);
            var cpu1 = RunCpu("timed"); var sparse1 = Run(true, "timed", 4);
            var sparse2 = Run(true, "timed", 4); var cpu2 = RunCpu("timed");
            Assert.Equal(cpu1.Top, sparse1.Top); Assert.Equal(cpu1.Top, sparse2.Top); Assert.Equal(cpu1.Top, cpu2.Top);
            Console.WriteLine($"Routed prefill mean CPU={(cpu1.Ms + cpu2.Ms) / 2:F1} ms sparse={(sparse1.Ms + sparse2.Ms) / 2:F1} ms.");
            return;
        }

        if (Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_SINGLETON_CPU_BASELINE") == "1")
        {
            RunCpu("warmup"); Run(true, "warmup");
            var cpu1 = RunCpu("timed"); var split1 = Run(true, "timed");
            var split2 = Run(true, "timed"); var cpu2 = RunCpu("timed");
            Assert.Equal(cpu1.Top, split1.Top); Assert.Equal(cpu1.Top, split2.Top); Assert.Equal(cpu1.Top, cpu2.Top);
            Console.WriteLine($"Routed prefill mean CPU={(cpu1.Ms + cpu2.Ms) / 2:F1} ms split={(split1.Ms + split2.Ms) / 2:F1} ms.");
            return;
        }
        Run(false, "warmup"); Run(true, "warmup");
        var a = Run(false, "timed"); var b = Run(true, "timed");
        var c = Run(true, "timed"); var d = Run(false, "timed");
        Assert.Equal(a.Top, b.Top); Assert.Equal(a.Top, c.Top); Assert.Equal(a.Top, d.Top);
        Console.WriteLine($"Routed prefill mean full={(a.Ms + d.Ms) / 2:F1} ms split={(b.Ms + c.Ms) / 2:F1} ms.");
    }

    [Fact]
    public void CheckpointCpuPicturePrefillVulkanDecodeComparison()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_CPU_PICTURE_PREFILL") == "1",
            "Opt in to the checkpoint picture-prefill handoff comparison.");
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
        using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        using var gdn = new Qwen4VulkanGdn(gpu, cacheStates: true);
        using var qsa = new Qwen4VulkanQsa(gpu, scoreIndexer: true, cacheKv: true);
        using var hc = new Qwen4VulkanHc(gpu, roundQ8Activations: true);
        hybrid.AttachVulkanGdn(gdn); hybrid.AttachVulkanQsa(qsa); hybrid.AttachVulkanHc(hc);
        hybrid.CpuPrefillWithVulkan = true;
        cpu.Prefill([10]); hybrid.Prefill([10]);
        float[] soft = Enumerable.Range(0, 4 * hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();
        int[] ids = [1, 1, 1, 1], t = [1, 1, 1, 1], y = [1, 1, 2, 2], x = [1, 2, 1, 2];
        Assert.Throws<ArgumentException>(() => hybrid.ForwardImageChunk(soft, ids, t, y, x[..3], hybrid.DefaultSequence));
        cpu.ForwardImageChunk(soft, ids, t, y, x, cpu.DefaultSequence);
        hybrid.ForwardImageChunk(soft, ids, t, y, x, hybrid.DefaultSequence);
        cpu.DefaultSequence.RopeDelta = hybrid.DefaultSequence.RopeDelta = -2;
        Assert.Equal(0, gdn.StateUploads);
        Assert.Equal(0L, qsa.KvRowsUploaded);
        float[] expected = cpu.Forward(11, 5).ToArray(), actual = hybrid.Forward(11, 5).ToArray();
        double dot = 0, xx = 0, yy = 0;
        for (int i = 0; i < expected.Length; i++)
        { dot += (double)expected[i] * actual[i]; xx += (double)expected[i] * expected[i]; yy += (double)actual[i] * actual[i]; }
        double cosine = dot / Math.Sqrt(xx * yy);
        Assert.True(double.IsFinite(cosine) && cosine > 0.98, $"Decode cosine {cosine:F6}");
        Assert.True(gdn.StateUploads > 0 && qsa.KvRowsUploaded > 0);
        Console.WriteLine($"CPU picture prefill, Vulkan decode cosine {cosine:F6}; state uploads={gdn.StateUploads}, KV rows={qsa.KvRowsUploaded}.");
    }

    [Fact]
    public void CheckpointCpuPrefillVulkanDecodeComparison()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_CPU_PREFILL") == "1",
            "Opt in to the checkpoint CPU-prefill/Vulkan-decode comparison.");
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
        var tokens = GgufTokenizer.FromGgufModel(model).Encode("Return a JSON object with the keys name and count.").Take(96).ToArray();
        Assert.NotEmpty(tokens);
        using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
        using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
        static int ArgMax(ReadOnlySpan<float> logits)
        {
            int best = 0;
            for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
            return best;
        }

        int expected = ArgMax(cpu.Prefill(tokens));
        hybrid.CpuPrefillWithVulkan = true;

        // Attach device paths before prefill to verify the opt-in routing and hydration.
        using var output = new Qwen4VulkanProjection(gpu, tensors.Output);
        using var experts = new Qwen4VulkanExperts(gpu);
        using var mixers = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024);
        using var gdn = new Qwen4VulkanGdn(gpu, cacheStates: true);
        using var qsa = new Qwen4VulkanQsa(gpu, scoreIndexer: true, cacheKv: true);
        using var hc = new Qwen4VulkanHc(gpu, roundQ8Activations: true);
        using var ple = new Qwen4VulkanPle(gpu);
        using var router = new Qwen4VulkanRouter(gpu);
        hybrid.AttachVulkanProjection(output); hybrid.AttachVulkanExperts(experts); hybrid.AttachVulkanMixers(mixers);
        hybrid.AttachVulkanShared(mixers); hybrid.AttachVulkanSharedPrefill(mixers); hybrid.AttachVulkanExpertPrefill(mixers);
        hybrid.AttachVulkanGdn(gdn); hybrid.AttachVulkanQsa(qsa); hybrid.AttachVulkanHc(hc);
        hybrid.AttachVulkanPle(ple); hybrid.AttachVulkanRouter(router);
        // Batched scoring must also use CPU prefill, while retaining device attachments for decode.
        using (var scoreCpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32))
        using (var scoreHybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32))
        {
            scoreHybrid.CpuPrefillWithVulkan = true;
            scoreHybrid.AttachVulkanGdn(gdn); scoreHybrid.AttachVulkanQsa(qsa);
            scoreHybrid.AttachVulkanHc(hc); scoreHybrid.AttachVulkanExpertPrefill(mixers);
            float[][] reference = new float[4][];
            for (int i = 0; i < reference.Length; i++) reference[i] = scoreCpu.Forward(tokens[i], i).ToArray();
            int seen = 0;
            scoreHybrid.PrefillWithPerPositionLogits(tokens[..4], 0, (i, logits) =>
            {
                Assert.Equal(reference[i], logits.ToArray());
                seen++;
            });
            Assert.Equal(4, seen);
            Assert.Equal(0, gdn.StateUploads);
            Assert.Equal(0L, qsa.KvRowsUploaded);
        }
        int actual = ArgMax(hybrid.Prefill(tokens));
        Assert.Equal(expected, actual);
        Assert.Equal(0, gdn.StateUploads);
        Assert.Equal(0L, qsa.KvRowsUploaded);
        for (int step = 0; step < 4; step++)
        {
            expected = ArgMax(cpu.Forward(expected, tokens.Length + step));
            actual = ArgMax(hybrid.Forward(actual, tokens.Length + step));
            Console.WriteLine($"CPU-prefill/Vulkan-decode step={step} CPU={expected} Vulkan={actual}");
            Assert.Equal(expected, actual);
        }
        Assert.True(gdn.StateUploads > 0 && qsa.KvRowsUploaded > 0);

        // Sequence-prefill also supports chunked continuation without logits.
        using var cpuSequence = cpu.CreateSequenceState();
        using var hybridSequence = hybrid.CreateSequenceState();
        int split = Math.Min(2, tokens.Length - 1);
        Assert.True(split > 0);
        var prefix = tokens[..split];
        var suffix = tokens[split..];
        Assert.True(cpu.PrefillSequence(prefix, 0, cpuSequence, wantLogits: false).IsEmpty);
        Assert.True(hybrid.PrefillSequence(prefix, 0, hybridSequence, wantLogits: false).IsEmpty);
        expected = ArgMax(cpu.PrefillSequence(suffix, split, cpuSequence, wantLogits: true));
        actual = ArgMax(hybrid.PrefillSequence(suffix, split, hybridSequence, wantLogits: true));
        Assert.Equal(expected, actual);
        expected = ArgMax(cpu.Forward(expected, tokens.Length, cpuSequence));
        actual = ArgMax(hybrid.Forward(actual, tokens.Length, hybridSequence));
        Assert.Equal(expected, actual);
        Console.WriteLine($"CPU-prefill/Vulkan-decode sequence CPU={expected} Vulkan={actual}");
    }

    [Fact]
    public void CheckpointVulkanJsonPrefillAblation()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_ABLATION") == "1",
            "Opt in to the checkpoint JSON prefill diagnostic.");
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
        var tokens = GgufTokenizer.FromGgufModel(model).Encode("Return a JSON object with the keys name and count.").Take(96).ToArray();
        Assert.NotEmpty(tokens);
        float[] reference;
        using (var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128))
            reference = cpu.Prefill(tokens).ToArray();
        using var output = new Qwen4VulkanProjection(gpu, tensors.Output);
        using var experts = new Qwen4VulkanExperts(gpu);
        using var mixers = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024);
        using var gdn = new Qwen4VulkanGdn(gpu, cacheStates: true);
        using var qsa = new Qwen4VulkanQsa(gpu, scoreIndexer: true, cacheKv: true);
        using var hc = new Qwen4VulkanHc(gpu);
        using var ple = new Qwen4VulkanPle(gpu);
        using var router = new Qwen4VulkanRouter(gpu);
        int cpuTop = Array.IndexOf(reference, reference.Max());
        using var roundedHc = new Qwen4VulkanHc(gpu, roundQ8Activations: true);
        foreach (string mode in new[] { "all", "rounded-hc", "output-only", "no-attention", "no-moe", "no-hc-ple", "no-hc", "no-ple" })
        {
            using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
            hybrid.AttachVulkanProjection(output);
            if (mode != "output-only")
            {
                hybrid.AttachVulkanMixers(mixers);
                if (mode != "no-moe")
                {
                    hybrid.AttachVulkanExperts(experts); hybrid.AttachVulkanShared(mixers);
                    hybrid.AttachVulkanSharedPrefill(mixers); hybrid.AttachVulkanExpertPrefill(mixers);
                    hybrid.AttachVulkanRouter(router);
                }
                if (mode != "no-attention") { hybrid.AttachVulkanGdn(gdn); hybrid.AttachVulkanQsa(qsa); }
                if (mode != "no-hc-ple" && mode != "no-hc") hybrid.AttachVulkanHc(mode == "rounded-hc" ? roundedHc : hc);
                if (mode != "no-hc-ple" && mode != "no-ple") hybrid.AttachVulkanPle(ple);
            }
            float[] actual = hybrid.Prefill(tokens).ToArray();
            double dot = 0, aa = 0, bb = 0;
            for (int i = 0; i < reference.Length; i++)
            { dot += (double)reference[i] * actual[i]; aa += (double)reference[i] * reference[i]; bb += (double)actual[i] * actual[i]; }
            double cosine = dot / Math.Sqrt(aa * bb);
            int gpuTop = Array.IndexOf(actual, actual.Max());
            Console.WriteLine($"JSON prefill mode={mode} cosine={cosine:F6} CPU={cpuTop} Vulkan={gpuTop} CPU-gap={reference[cpuTop] - reference[gpuTop]:F6} Vulkan-gap={actual[gpuTop] - actual[cpuTop]:F6}");
            Assert.True(double.IsFinite(cosine));
        }
    }

    [Fact]
    public void CheckpointCombinedVulkanSmokeTest()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_ALL") == "1", "Opt in to combined Vulkan execution.");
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
        using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        using var output = new Qwen4VulkanProjection(gpu, tensors.Output);
        using var experts = new Qwen4VulkanExperts(gpu);
        using var mixers = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024);
        using var gdn = new Qwen4VulkanGdn(gpu, cacheStates: true);
        using var qsa = new Qwen4VulkanQsa(gpu, scoreIndexer: true, cacheKv: true);
        using var hc = new Qwen4VulkanHc(gpu);
        using var ple = new Qwen4VulkanPle(gpu);
        using var router = new Qwen4VulkanRouter(gpu);
        hybrid.AttachVulkanProjection(output); hybrid.AttachVulkanExperts(experts); hybrid.AttachVulkanMixers(mixers);
        hybrid.AttachVulkanShared(mixers); hybrid.AttachVulkanSharedPrefill(mixers); hybrid.AttachVulkanExpertPrefill(mixers);
        hybrid.AttachVulkanGdn(gdn); hybrid.AttachVulkanQsa(qsa); hybrid.AttachVulkanHc(hc);
        hybrid.AttachVulkanPle(ple); hybrid.AttachVulkanRouter(router);
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("The capital of France is Paris. The capital of Italy is Rome.").Take(8).ToArray();
        Assert.Equal(8, tokens.Length);
        static void Compare(float[] a, float[] b, string stage)
        {
            double dot = 0, aa = 0, bb = 0;
            for (int i = 0; i < a.Length; i++) { dot += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
            double cosine = dot / Math.Sqrt(aa * bb);
            Console.WriteLine($"Combined Vulkan {stage} cosine={cosine:F6}, argmax={Array.IndexOf(a, a.Max())}/{Array.IndexOf(b, b.Max())}");
            Assert.True(double.IsFinite(cosine) && cosine > 0.80);
        }
        Compare(cpu.Prefill(tokens).ToArray(), hybrid.Prefill(tokens).ToArray(), "prefill");
        for (int i = 0; i < 2; i++)
            Compare(cpu.Forward(100 + i, 8 + i).ToArray(), hybrid.Forward(100 + i, 8 + i).ToArray(), $"decode {i}");
        Assert.True(mixers.RoutedBatchCalls > 0 && gdn.ScanCalls > gdn.StateUploads && gdn.StateUploads > 0
            && qsa.BatchCalls > 0 && qsa.IndexerCalls > 0 && qsa.KvRowsUploaded > 0 && qsa.IndexRowsUploaded > 0
            && hc.MixCalls > 0 && ple.StepCalls > 0 && ple.BatchCalls > 0 && router.Calls > 0);
    }

    [Fact]
    public void GdnPreparationAndScanMatchesCpu()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var scan = new Qwen4VulkanGdn(gpu);
        const int groups = 2, heads = 4, dim = 128, kernel = 4, tokens = 5;
        const int channels = (2 * groups + heads) * dim, width = heads * dim, kd = groups * dim;
        var random = new Random(53);
        float[] Data(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale).ToArray();
        var raw = Data(tokens * channels, 0.5f); var history = Data((kernel - 1) * channels, 0.1f);
        var conv = Data(kernel * channels, 0.5f); var alpha = Data(tokens * heads, 1); var beta = Data(tokens * heads, 1);
        var a = Enumerable.Repeat(-1f, heads).ToArray(); var dt = new float[heads]; var norm = Enumerable.Repeat(1f, dim).ToArray();
        var z = Data(tokens * width, 1); var state = Data(width * dim, 0.01f); var expectedState = (float[])state.Clone();
        var expectedHist = (float[])history.Clone(); var expected = new float[tokens * width]; var actual = new float[tokens * width];
        var post = new float[channels]; var q = new float[width]; var k = new float[width];
        for (int t = 0; t < tokens; t++)
        {
            OpenTail.Stingray.Cpu.GdnKernels.CausalDepthwiseConv1dDecode(raw.AsSpan(t * channels, channels), expectedHist, conv, post, channels, kernel);
            for (int i = 0; i < channels; i++) post[i] = post[i] / (1 + MathF.Exp(-post[i]));
            for (int g = 0; g < groups; g++)
            {
                var qh = post.AsSpan(g * dim, dim); var kh = post.AsSpan(kd + g * dim, dim);
                float qs = 0, ks = 0;
                for (int d = 0; d < dim; d++) { qs += qh[d] * qh[d]; ks += kh[d] * kh[d]; }
                for (int d = 0; d < dim; d++) { qh[d] /= MathF.Sqrt(qs + 1e-6f); kh[d] /= MathF.Sqrt(ks + 1e-6f); }
            }
            OpenTail.Stingray.Cpu.GdnKernels.TileHeads(post.AsSpan(0, kd), q, groups, heads / groups, dim);
            OpenTail.Stingray.Cpu.GdnKernels.TileHeads(post.AsSpan(kd, kd), k, groups, heads / groups, dim);
            OpenTail.Stingray.Cpu.GdnKernels.GdnRecurrenceDecode(q, k, post.AsSpan(2 * kd, width),
                alpha.AsSpan(t * heads, heads), beta.AsSpan(t * heads, heads), a, dt, norm, z.AsSpan(t * width, width),
                expectedState, expected.AsSpan(t * width, width), heads, dim, 1e-6f, useSigmoidGate: true);
        }
        Assert.True(scan.TryPrepareScan(raw, history, conv, alpha, beta, a, dt, norm, z, state, actual,
            tokens, groups, heads, dim, kernel, 1e-6f));
        for (int i = 0; i < actual.Length; i++) Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 0.00001f);
        for (int i = 0; i < state.Length; i++) Assert.InRange(Math.Abs(state[i] - expectedState[i]), 0, 0.00001f);
        Assert.Equal(expectedHist, history);
    }
}
