using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>Opt-in, resource-intensive comparison of the native checkpoint and quantized GGUF.</summary>
public sealed class Qwen4SafeTensorsExtendedParityTests
{
    [Fact]
    public void NativeCheckpointLoadFootprint()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_LOAD_PROFILE") == "1",
            "Checkpoint load profiling requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        using var process = Process.GetCurrentProcess();
        process.Refresh();
        long initialWorkingSet = process.WorkingSet64;
        long initialAllocated = GC.GetTotalAllocatedBytes(precise: true);
        var timer = Stopwatch.StartNew();
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        double sourceSeconds = timer.Elapsed.TotalSeconds;
        process.Refresh();
        long sourceWorkingSet = process.WorkingSet64;
        int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(native, hp, layers);
        double setupSeconds = timer.Elapsed.TotalSeconds - sourceSeconds;
        process.Refresh();
        Assert.Equal(layers, tensors.Layers.Count);
        Console.WriteLine($"Native source open: {sourceSeconds:F2}s, working set {sourceWorkingSet / 1048576} MiB");
        Console.WriteLine($"Tensor setup: {setupSeconds:F2}s, working set {process.WorkingSet64 / 1048576} MiB");
        var copies = native.TransformedWeightStats;
        Console.WriteLine($"Transformed native weights: {copies.Tensors} tensors, {copies.Bytes / 1048576.0:F2} MiB of native allocations");
        Console.WriteLine($"Initial working set {initialWorkingSet / 1048576} MiB, peak process working set {process.PeakWorkingSet64 / 1048576} MiB, " +
            $"managed allocations {(GC.GetTotalAllocatedBytes(precise: true) - initialAllocated) / 1048576} MiB, {layers} layers");
    }

    [Fact]
    public void ExtendedCheckpointTeacherForcedAndGreedyComparison()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_EXTENDED") == "1",
            "Extended checkpoint comparison requires explicit opt-in.");
        CompareCheckpoint(128, 8, enforceParity: true);
    }

    [Fact]
    public void DomainCheckpointDiagnostics()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_DOMAIN_SMOKE") == "1",
            "Bounded domain checkpoint comparison requires explicit opt-in.");
        CompareCheckpoint(8, 2, enforceParity: false);
    }

    [Fact]
    public void CodeCheckpointFirstTokenDiagnostics()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_TOP_TOKEN") == "1",
            "First-token checkpoint diagnostics require explicit opt-in.");
        CompareCheckpoint(0, 1, enforceParity: false, onlyCase: "code");
    }

    [Fact]
    public void NativeCheckpointPrefillAndSnapshotMatchSequentialDecode()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_PREFILL_PARITY") == "1",
            "Native prefill parity requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "GGUF tokenizer required.");
        using var gguf = GgufModel.Open(path!);
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, layers);
        using var pass = new Qwen4ExpForwardPass(native, hp, Qwen4ExpTensorSet.Load(native, hp, layers), maxContextLength: 512);
        var tokenizer = GgufTokenizer.FromGgufModel(gguf);
        int[] prompt = tokenizer.Encode("Produce a JSON report with a name and a count.").ToArray();
        int[] forced = tokenizer.Encode("""{"name":"sample","count":3}""").Take(2).ToArray();
        Assert.NotEmpty(prompt);
        Assert.Equal(2, forced.Length);
        var expected = new List<float[]> { pass.Prefill(prompt).ToArray() };
        using var saved = pass.SaveConversation();
        for (int i = 0; i < forced.Length; i++)
            expected.Add(pass.Forward(forced[i], prompt.Length + i).ToArray());
        // Mutate the PLE history and attention state along a different branch.
        pass.Forward(forced[1], prompt.Length);
        pass.RestoreConversation(saved);
        Compare(pass.Forward(forced[0], prompt.Length), expected[1], "restored decode 0");
        Compare(pass.Forward(forced[1], prompt.Length + 1), expected[2], "restored decode 1");
        pass.RestoreConversation(saved);
        Compare(pass.Forward(forced[0], prompt.Length), expected[1], "second restore");
        pass.ResetCache();
        ReadOnlySpan<float> last = default;
        for (int i = 0; i < prompt.Length; i++) last = pass.Forward(prompt[i], i);
        Compare(last, expected[0], "prefill");
        Compare(pass.Forward(forced[0], prompt.Length), expected[1], "decode 0");
        Compare(pass.Forward(forced[1], prompt.Length + 1), expected[2], "decode 1");

        static void Compare(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, string stage)
        {
            Assert.Equal(expected.Length, actual.Length);
            double dot = 0, xx = 0, yy = 0, error = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                double x = actual[i], y = expected[i];
                dot += x * y; xx += x * x; yy += y * y; error += (x - y) * (x - y);
            }
            double cosine = dot / Math.Sqrt(xx * yy);
            double relativeRms = Math.Sqrt(error / yy);
            Console.WriteLine($"{stage}: cosine {cosine:F8}, relative RMS {relativeRms:F8}");
            Assert.True(double.IsFinite(cosine) && cosine >= 0.99999, $"{stage}: cosine {cosine:F8}");
        }
    }

    [Fact]
    public void JsonNativeVsQuantizedFixedInputMoeDiagnostics()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_FIXED_MOE") == "1",
            "Fixed-input MoE diagnostics require explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var gguf = GgufModel.Open(path!);
        var tokenizer = GgufTokenizer.FromGgufModel(gguf);
        int[] prompt = tokenizer.Encode("Produce a JSON report with a name and a count.").ToArray();
        int forced = tokenizer.Encode("""{"name":"sample","count":3,"items":[1,2,3]} """).First();
        Assert.NotEmpty(prompt);
        var samples = CaptureNative();
        GC.Collect();
        var hp = Qwen4ExpHyperparams.FromMetadata(gguf.Metadata, Convert.ToInt32(gguf.Metadata["qwen4exp.block_count"]));
        var tensors = Qwen4ExpTensorSet.Load(gguf, hp, hp.NumLayer);
        using var pass = new Qwen4ExpForwardPass(gguf, hp, tensors, maxContextLength: 512);
        foreach (int layer in new[] { 0, 19, 29 })
        {
            var sample = samples[layer];
            int[]? experts = null;
            pass.ObserveDecodeRoutes = (index, input, logits, selected) =>
            {
                Assert.Equal(layer, index);
                experts = selected.ToArray();
            };
            var output = new float[sample.Output.Length];
            pass.ExecuteMoe(tensors.Layers[layer], sample.Input, output);
            Assert.NotNull(experts);
            int shared = sample.Experts.Intersect(experts!).Count();
            double dot = 0, xx = 0, yy = 0, error = 0;
            for (int i = 0; i < output.Length; i++)
            {
                double u = sample.Output[i], v = output[i];
                dot += u * v; xx += u * u; yy += v * v; error += (u - v) * (u - v);
            }
            double cosine = dot / Math.Sqrt(xx * yy), relativeRms = Math.Sqrt(error / xx);
            Assert.True(double.IsFinite(cosine) && double.IsFinite(relativeRms), $"Invalid MoE output at layer {layer}.");
            Console.WriteLine($"Layer {layer}, identical native input: expert overlap {shared}/{sample.Experts.Length}, cosine {cosine:F8}, relative RMS {relativeRms:F8}");
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        Dictionary<int, (float[] Input, float[] Output, int[] Experts)> CaptureNative()
        {
            using var native = Qwen4SafeTensorsSource.Open(directory!);
            var hp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, Convert.ToInt32(native.Metadata["qwen4exp.block_count"]));
            using var pass = new Qwen4ExpForwardPass(native, hp, Qwen4ExpTensorSet.Load(native, hp, hp.NumLayer), maxContextLength: 512);
            pass.Prefill(prompt);
            int[] layers = [0, 19, 29];
            var inputs = new Dictionary<int, float[]>();
            var outputs = new Dictionary<int, float[]>();
            var experts = new Dictionary<int, int[]>();
            pass.ObserveDecodeStages = (layer, stage, values) =>
            {
                if (!layers.Contains(layer)) return;
                if (stage == "ffn mix") inputs.Add(layer, values.ToArray());
                if (stage == "moe") outputs.Add(layer, values.ToArray());
            };
            pass.ObserveDecodeRoutes = (layer, input, logits, selected) =>
            {
                if (layers.Contains(layer)) experts.Add(layer, selected.ToArray());
            };
            pass.Forward(forced, prompt.Length);
            return layers.ToDictionary(layer => layer, layer => (inputs[layer], outputs[layer], experts[layer]));
        }
    }

    [Fact]
    public void JsonNativeVsQuantizedDecodeStageDiagnostics()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_STAGE_DIAGNOSTICS") == "1",
            "Checkpoint stage diagnostics require explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var gguf = GgufModel.Open(path!);
        var tokenizer = GgufTokenizer.FromGgufModel(gguf);
        int[] prompt = tokenizer.Encode("Produce a JSON report with a name and a count.").ToArray();
        int forced = tokenizer.Encode("""{"name":"sample","count":3,"items":[1,2,3]} """).First();
        Assert.NotEmpty(prompt);
        var ggufStages = Capture(gguf, Qwen4ExpHyperparams.FromMetadata(gguf.Metadata,
            Convert.ToInt32(gguf.Metadata["qwen4exp.block_count"])));
        GC.Collect();
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        var nativeStages = Capture(native, Qwen4ExpHyperparams.FromMetadata(native.Metadata,
            Convert.ToInt32(native.Metadata["qwen4exp.block_count"])));
        Assert.Equal(31, nativeStages.Count);
        Assert.Equal(nativeStages.Keys, ggufStages.Keys);
        foreach (var (key, x) in nativeStages)
        {
            var y = ggufStages[key];
            Assert.Equal(x.Length, y.Length);
            double dot = 0, xx = 0, yy = 0, error = 0;
            for (int i = 0; i < x.Length; i++)
            {
                double u = x[i], v = y[i];
                dot += u * v; xx += u * u; yy += v * v; error += (u - v) * (u - v);
            }
            double cosine = dot / Math.Sqrt(xx * yy);
            double relativeRms = Math.Sqrt(error / xx);
            Assert.True(double.IsFinite(cosine) && double.IsFinite(relativeRms), $"Invalid stage {key}.");
            Console.WriteLine($"Layer {key.Layer}, {key.Stage}: cosine {cosine:F8}, relative RMS {relativeRms:F8}");
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        Dictionary<(int Layer, string Stage), float[]> Capture(IModelTensorSource source, Qwen4ExpHyperparams hp)
        {
            using var pass = new Qwen4ExpForwardPass(source, hp, Qwen4ExpTensorSet.Load(source, hp, hp.NumLayer), maxContextLength: 512);
            pass.Prefill(prompt);
            var stages = new Dictionary<(int, string), float[]>();
            pass.ObserveDecodeStages = (layer, stage, values) => stages.Add((layer, stage), values.ToArray());
            pass.Forward(forced, prompt.Length);
            return stages;
        }
    }

    [Fact]
    public unsafe void NativeVsGgufExpertProjectionLayout()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_EXPERT_LAYOUT") == "1",
            "Checkpoint expert comparison requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        using var gguf = GgufModel.Open(path!);
        double worstCosine = 1, worstRelative = 0;
        int compared = 0;
        foreach (int layer in new[] { 0, 19, 29 })
        {
            var fused = native.FindTensor($"blk.{layer}.ffn_gate_up_exps.weight")!.Value;
            var down = native.FindTensor($"blk.{layer}.ffn_down_exps.weight")!.Value;
            Assert.Equal(3, fused.Dimensions.Length);
            Assert.Equal(3, down.Dimensions.Length);
            long inter = fused.Dimensions[1] / 2;
            Assert.Equal(inter * 2, fused.Dimensions[1]);
            Assert.Equal(inter, down.Dimensions[0]);
            Assert.Equal(fused.Dimensions[2], down.Dimensions[2]);
            foreach (string projection in new[] { "gate", "up", "down" })
            {
                var n = projection == "down" ? down : fused;
                var direct = gguf.FindTensor($"blk.{layer}.ffn_{projection}_exps.weight");
                var g = direct ?? (projection == "down" ? throw new InvalidDataException("Missing down experts.")
                    : gguf.FindTensor($"blk.{layer}.ffn_gate_up_exps.weight") ?? throw new InvalidDataException("Missing gate/up experts."));
                long nRows = n.Dimensions[1], gRows = g.Dimensions[1];
                long rows = projection == "down" ? nRows : inter;
                Assert.Equal(n.Dimensions[0], g.Dimensions[0]);
                Assert.Equal(n.Dimensions[2], g.Dimensions[2]);
                Assert.Equal(direct is null ? inter * 2 : rows, gRows);
                int cols = checked((int)n.Dimensions[0]);
                int ns = checked((int)DTypeInfo.ByteSize(cols, n.DType));
                int gs = checked((int)DTypeInfo.ByteSize(cols, g.DType));
                byte* np = native.GetTensorDataPtr(n), gp = gguf.GetTensorDataPtr(g);
                float[] x = new float[cols], y = new float[cols];
                foreach (long expert in new[] { 0L, 7L, 63L, 127L, n.Dimensions[2] - 1 })
                foreach (long row in new[] { 0L, rows / 2, rows - 1 })
                {
                    long nr = expert * nRows + row + (projection == "up" ? inter : 0);
                    long gr = expert * gRows + row + (projection == "up" && direct is null ? inter : 0);
                    Dequantize.ToFloat32(new ReadOnlySpan<byte>(np + nr * ns, ns), x, n.DType, cols);
                    Dequantize.ToFloat32(new ReadOnlySpan<byte>(gp + gr * gs, gs), y, g.DType, cols);
                    double dot = 0, xx = 0, yy = 0, error = 0;
                    for (int i = 0; i < cols; i++)
                    {
                        double u = x[i], v = y[i], d = u - v;
                        dot += u * v; xx += u * u; yy += v * v; error += d * d;
                    }
                    double cosine = dot / Math.Sqrt(xx * yy), relative = Math.Sqrt(error / xx);
                    Assert.True(double.IsFinite(cosine) && cosine >= 0.99 && double.IsFinite(relative) && relative <= 0.15,
                        $"Layer {layer} {projection}, expert {expert}, row {row}: cosine {cosine:G6}, relative RMS {relative:G6}.");
                    worstCosine = Math.Min(worstCosine, cosine);
                    worstRelative = Math.Max(worstRelative, relative);
                    compared++;
                }
            }
        }
        Console.WriteLine($"Compared {compared} expert rows: minimum cosine {worstCosine:G6}, maximum relative RMS {worstRelative:G6}.");
        Assert.Equal(135, compared);
    }

    [Fact]
    public void NativeVsGgufGdnProjectionLayout()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_GDN_LAYOUT") == "1",
            "Checkpoint GDN projection comparison requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        using var gguf = GgufModel.Open(path!);
        int compared = 0;
        double worstCosine = 1, worstRelative = 0;
        foreach (int layer in new[] { 0, 10, 20, 38 })
        foreach (string suffix in new[] { "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_beta.weight", "ssm_alpha.weight" })
        {
            string name = $"blk.{layer}.{suffix}";
            var n = native.FindTensor(name);
            if (n is null) continue;
            // The GGUF may combine QKV/gate and beta/alpha into contiguous row pairs.
            var direct = gguf.FindTensor(name);
            string mergedName = suffix switch
            {
                "attn_qkv.weight" or "attn_gate.weight" => $"blk.{layer}.attn_qkv_gate.weight",
                "ssm_beta.weight" or "ssm_alpha.weight" => $"blk.{layer}.ssm_beta_alpha.weight",
                _ => name
            };
            var g = direct ?? gguf.FindTensor(mergedName) ?? throw new InvalidDataException(name);
            long firstRow = 0;
            if (direct is null)
            {
                string firstName = suffix == "attn_gate.weight" ? $"blk.{layer}.attn_qkv.weight"
                    : $"blk.{layer}.ssm_beta.weight";
                if (suffix is "attn_gate.weight" or "ssm_alpha.weight")
                    firstRow = (native.FindTensor(firstName) ?? throw new InvalidDataException(firstName)).Dimensions[1];
            }
            Assert.Equal(n.Value.Dimensions[0], g.Dimensions[0]);
            Assert.True(firstRow + n.Value.Dimensions[1] <= g.Dimensions[1]);
            if (direct is not null) Assert.Equal(n.Value.Dimensions, g.Dimensions);
            Assert.Equal(2, n.Value.Dimensions.Length);
            int cols = checked((int)n.Value.Dimensions[0]);
            int rows = checked((int)n.Value.Dimensions[1]);
            int nativeStride = checked((int)DTypeInfo.ByteSize(cols, n.Value.DType));
            int ggufStride = checked((int)DTypeInfo.ByteSize(cols, g.DType));
            var nativeData = native.GetTensorData(n.Value);
            var ggufData = gguf.GetTensorData(g).Slice(checked((int)(firstRow * ggufStride)));
            float[] x = new float[cols], y = new float[cols];
            for (int sample = 0; sample < 8; sample++)
            {
                int row = (int)((long)sample * (rows - 1) / 7);
                Dequantize.ToFloat32(nativeData.Slice(checked(row * nativeStride), nativeStride), x, n.Value.DType, cols);
                Dequantize.ToFloat32(ggufData.Slice(checked(row * ggufStride), ggufStride), y, g.DType, cols);
                double dot = 0, xx = 0, yy = 0, error = 0;
                for (int i = 0; i < cols; i++)
                {
                    double u = x[i], v = y[i], d = u - v;
                    dot += u * v; xx += u * u; yy += v * v; error += d * d;
                }
                double cosine = dot / Math.Sqrt(xx * yy);
                double relative = Math.Sqrt(error / xx);
                Assert.True(double.IsFinite(cosine) && cosine >= 0.99 && double.IsFinite(relative) && relative <= 0.10,
                    $"{name} row {row} ({n.Value.DType}/{g.DType}): cosine {cosine:G6}, relative RMS {relative:G6}.");
                worstCosine = Math.Min(worstCosine, cosine);
                worstRelative = Math.Max(worstRelative, relative);
            }
            compared++;
        }
        Assert.True(compared >= 10, $"Only {compared} GDN projections compared.");
        Console.WriteLine($"Compared {compared} GDN projections, eight rows each: minimum cosine {worstCosine:G6}, maximum relative RMS {worstRelative:G6}.");
    }

    [Fact]
    public void NativeVsGgufControlTensorLayout()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_CONTROL_LAYOUT") == "1",
            "Checkpoint control tensor comparison requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        using var gguf = GgufModel.Open(path!);
        int compared = 0;
        double worstError = 0;
        foreach (int layer in Enumerable.Range(0, 40))
        foreach (string suffix in new[] { "ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_conv1d.weight", "hc_attn_norm.weight", "hc_ffn_norm.weight" })
        {
            string name = $"blk.{layer}.{suffix}";
            var n = native.FindTensor(name);
            if (n is null) continue; // Full-attention layers do not have GDN tensors.
            var g = gguf.FindTensor(name) ?? throw new InvalidDataException(name);
            Assert.Equal(n.Value.Dimensions, g.Dimensions);
            Assert.True(g.DType is DType.Float32 or DType.Float16 or DType.BFloat16,
                $"Expected an unquantized control tensor for {name}, got {g.DType}.");
            int count = checked((int)n.Value.ElementCount);
            float[] x = new float[count], y = new float[count];
            Dequantize.ToFloat32(native.GetTensorData(n.Value), x, n.Value.DType, count);
            Dequantize.ToFloat32(gguf.GetTensorData(g), y, g.DType, count);
            double maxError = 0;
            for (int i = 0; i < count; i++)
            {
                double delta = Math.Abs((double)x[i] - y[i]);
                if (!double.IsFinite(delta)) throw new InvalidDataException($"Nonfinite {name} at {i}.");
                maxError = Math.Max(maxError, delta);
            }
            Assert.True(maxError <= 0.00001, $"{name}: control tensor max absolute error {maxError:G6}.");
            worstError = Math.Max(worstError, maxError);
            compared++;
        }
        Assert.True(compared >= 160, $"Only {compared} control tensors compared.");
        Console.WriteLine($"Compared {compared} native/GGUF control tensors, maximum absolute error {worstError:G6}.");
    }

    [Fact]
    public unsafe void NativeVsGgufRouterWeightDiagnostics()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_ROUTER_WEIGHTS") == "1",
            "Checkpoint router weight comparison requires explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        using var gguf = GgufModel.Open(path!);
        foreach (int layer in new[] { 0, 10, 19, 31, 39 })
        {
            string name = $"blk.{layer}.ffn_gate_inp.weight";
            var n = native.FindTensor(name) ?? throw new InvalidDataException(name);
            var g = gguf.FindTensor(name) ?? throw new InvalidDataException(name);
            Assert.Equal(n.Dimensions, g.Dimensions);
            int count = checked((int)n.ElementCount);
            var x = new float[count];
            var y = new float[count];
            Dequantize.ToFloat32(native.GetTensorData(n), x, n.DType, count);
            Dequantize.ToFloat32(gguf.GetTensorData(g), y, g.DType, count);
            double xx = 0, error = 0, maxError = 0;
            int different = 0;
            for (int i = 0; i < count; i++)
            {
                double delta = (double)x[i] - y[i];
                if (!double.IsFinite(delta)) throw new InvalidDataException($"Nonfinite router weight at layer {layer}, index {i}.");
                xx += (double)x[i] * x[i];
                error += delta * delta;
                maxError = Math.Max(maxError, Math.Abs(delta));
                if (delta != 0) different++;
            }
            Assert.True(xx > 0);
            // These GGUF F32 routers preserve the native BF16 values exactly.
            if (n.DType == DType.BFloat16 && g.DType == DType.Float32)
                Assert.True(different == 0, $"Router values differ at layer {layer}: {different} elements, max error {maxError}.");
            Console.WriteLine($"Router layer {layer}: native {n.DType}, GGUF {g.DType}, " +
                $"different {different}/{count}, relative L2 {Math.Sqrt(error / xx):G6}, max abs {maxError:G6}");
        }
    }

    [Fact]
    public unsafe void JsonNativeVsQuantizedDecodeRoutingDiagnostics()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_ROUTING_DIAGNOSTICS") == "1",
            "Checkpoint routing diagnostics require explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var gguf = GgufModel.Open(path!);
        var tokenizer = GgufTokenizer.FromGgufModel(gguf);
        int[] prompt = tokenizer.Encode("Produce a JSON report with a name and a count.").ToArray();
        int forced = tokenizer.Encode("""{"name":"sample","count":3,"items":[1,2,3]} """).First();
        Assert.NotEmpty(prompt);
        var (ggufRoutes, ggufLayers) = CaptureGgufRoutes();
        // Release the first forward pass before loading the second checkpoint.
        GC.Collect();
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
        var nativeHp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, layers);
        var nativeTensors = Qwen4ExpTensorSet.Load(native, nativeHp, layers);
        using var a = new Qwen4ExpForwardPass(native, nativeHp, nativeTensors, maxContextLength: 512);
        Assert.Equal(a.NumLayers, ggufLayers);
        var nativeRoutes = new Dictionary<int, (float[] Input, float[] Logits, int[] Experts)>();
        a.ObserveDecodeRoutes = (layer, input, logits, experts) => nativeRoutes.Add(layer, (input.ToArray(), logits.ToArray(), experts.ToArray()));
        a.Prefill(prompt);
        a.Forward(forced, prompt.Length);
        Assert.Equal(a.NumLayers, nativeRoutes.Count);
        Assert.Equal(ggufLayers, ggufRoutes.Count);

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        (Dictionary<int, (float[] Input, float[] Logits, int[] Experts)> Routes, int Layers) CaptureGgufRoutes()
        {
            var hp = Qwen4ExpHyperparams.FromMetadata(gguf.Metadata, Convert.ToInt32(gguf.Metadata["qwen4exp.block_count"]));
            var tensors = Qwen4ExpTensorSet.Load(gguf, hp, hp.NumLayer);
            using var pass = new Qwen4ExpForwardPass(gguf, hp, tensors, maxContextLength: 512);
            var routes = new Dictionary<int, (float[] Input, float[] Logits, int[] Experts)>();
            pass.ObserveDecodeRoutes = (layer, input, logits, experts) => routes.Add(layer, (input.ToArray(), logits.ToArray(), experts.ToArray()));
            pass.Prefill(prompt);
            pass.Forward(forced, prompt.Length);
            return (routes, pass.NumLayers);
        }

        int changedLayers = 0;
        for (int layer = 0; layer < a.NumLayers; layer++)
        {
            var x = nativeRoutes[layer];
            var y = ggufRoutes[layer];
            Assert.Equal(x.Logits.Length, y.Logits.Length);
            Assert.Equal(x.Experts.Length, y.Experts.Length);
            Assert.NotEmpty(x.Experts);
            Assert.Equal(x.Experts.Length, x.Experts.Distinct().Count());
            Assert.Equal(y.Experts.Length, y.Experts.Distinct().Count());
            Assert.All(x.Experts.Concat(y.Experts), id => Assert.InRange(id, 0, x.Logits.Length - 1));
            double dot = 0, xx = 0, yy = 0;
            for (int i = 0; i < x.Logits.Length; i++)
            {
                double u = x.Logits[i], v = y.Logits[i];
                dot += u * v; xx += u * u; yy += v * v;
            }
            double cosine = dot / Math.Sqrt(xx * yy);
            Assert.True(double.IsFinite(cosine), $"Invalid router logits at layer {layer}.");
            int shared = x.Experts.Intersect(y.Experts).Count();
            if (shared != x.Experts.Length) changedLayers++;
            Console.WriteLine($"Layer {layer}: router cosine {cosine:F6}, shared experts {shared}/{x.Experts.Length}");
        }
        Console.WriteLine($"Different expert sets in {changedLayers}/{a.NumLayers} layers at decode step 0.");
        foreach (int layer in new[] { 10, 19, 29, 31, a.NumLayers - 1 })
        {
            var x = nativeRoutes[layer];
            var y = ggufRoutes[layer];
            var nr = nativeTensors.Layers[layer].FfnGateInp!.Value;
            var info = gguf.FindTensor($"blk.{layer}.ffn_gate_inp.weight")!.Value;
            var qr = new Qwen4ExpTensorRef(info.Name, info, gguf.GetTensorDataPtr(info));
            float[] nativeOwn = Project(nr, x.Input, x.Logits.Length);
            float[] ggufOwn = Project(qr, y.Input, y.Logits.Length);
            Assert.InRange(nativeOwn.Zip(x.Logits, (u, v) => Math.Abs(u - v)).Max(), 0, 0.0001f);
            Assert.InRange(ggufOwn.Zip(y.Logits, (u, v) => Math.Abs(u - v)).Max(), 0, 0.0001f);
            float[] cross = Project(qr, x.Input, y.Logits.Length);
            int[] crossExperts = new int[x.Experts.Length];
            Qwen4ExpMoeRouting.Route(cross, crossExperts.Length, 1, crossExperts, new float[crossExperts.Length]);
            Console.WriteLine($"Layer {layer}: native vs GGUF weights on native input share {x.Experts.Intersect(crossExperts).Count()}/{crossExperts.Length}; GGUF weights with native vs GGUF input share {crossExperts.Intersect(y.Experts).Count()}/{crossExperts.Length}.");
        }

        static float[] Project(Qwen4ExpTensorRef router, float[] input, int rows)
        {
            Assert.Equal((long)input.Length, router.Info.Dimensions[0]);
            Assert.Equal((long)rows, router.Info.Dimensions[1]);
            var output = new float[rows];
            fixed (float* pInput = input, pOutput = output)
                Qwen4ExpForwardPass.MatVecLlamaNumerics(pOutput, router.DataPtr, pInput, rows, input.Length, router.DType);
            return output;
        }
    }

    [Fact]
    public void JsonNativeVsQuantizedLayerDiagnostics()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS_LAYER_DIAGNOSTICS") == "1",
            "Layer checkpoint diagnostics require explicit opt-in.");
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var gguf = GgufModel.Open(path!);
        using var native = Qwen4SafeTensorsSource.Open(directory!);
        int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
        var nativeHp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, layers);
        var ggufHp = Qwen4ExpHyperparams.FromMetadata(gguf.Metadata, Convert.ToInt32(gguf.Metadata["qwen4exp.block_count"]));
        Assert.Equal(nativeHp.NumLayer - nativeHp.NumLayerNextn, ggufHp.NumLayer - ggufHp.NumLayerNextn);
        using var a = new Qwen4ExpForwardPass(native, nativeHp, Qwen4ExpTensorSet.Load(native, nativeHp, layers), maxContextLength: 512);
        using var b = new Qwen4ExpForwardPass(gguf, ggufHp, Qwen4ExpTensorSet.Load(gguf, ggufHp, layers), maxContextLength: 512);
        Assert.Equal(a.NumLayers, b.NumLayers);
        Assert.True(a.NumLayers > 30);
        int[] taps = [0, 1, 4, 9, 19, 29, a.NumLayers - 1];
        a.EnableHiddenTaps(taps);
        b.EnableHiddenTaps(taps);
        Assert.Equal(a.HiddenTapDim, b.HiddenTapDim);
        Assert.True(a.HiddenTapDim > 0 && a.HiddenTapDim % taps.Length == 0);
        int width = a.HiddenTapDim / taps.Length;
        var tokenizer = GgufTokenizer.FromGgufModel(gguf);
        int[] prompt = tokenizer.Encode("Produce a JSON report with a name and a count.").ToArray();
        int forced = tokenizer.Encode("""{"name":"sample","count":3,"items":[1,2,3]} """).First();
        Assert.NotEmpty(prompt);
        a.Prefill(prompt);
        b.Prefill(prompt);
        CompareRows(prompt.Length - 1, "prefill");
        a.Forward(forced, prompt.Length);
        b.Forward(forced, prompt.Length);
        CompareRows(prompt.Length, "decode 0");

        void CompareRows(int position, string stage)
        {
            var x = a.HiddenTapsAt(position);
            var y = b.HiddenTapsAt(position);
            Assert.Equal(a.HiddenTapDim, x.Length);
            Assert.Equal(x.Length, y.Length);
            for (int slot = 0; slot < taps.Length; slot++)
            {
                double dot = 0, xx = 0, yy = 0, error = 0;
                for (int i = slot * width; i < (slot + 1) * width; i++)
                {
                    double u = x[i], v = y[i];
                    dot += u * v; xx += u * u; yy += v * v; error += (u - v) * (u - v);
                }
                double cosine = dot / Math.Sqrt(xx * yy);
                double relativeRms = Math.Sqrt(error / xx);
                Assert.True(double.IsFinite(cosine) && double.IsFinite(relativeRms), $"{stage}, layer {taps[slot]}: invalid residual");
                Console.WriteLine($"{stage}, layer {taps[slot]}: cosine {cosine:F6}, relative RMS {relativeRms:F6}");
            }
        }
    }

    private void CompareCheckpoint(int targets, int greedyTokens, bool enforceParity, string? onlyCase = null)
    {
        string? directory = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_SAFETENSORS");
        Assert.SkipUnless(directory is not null && Qwen4SafeTensorsConfigTests.HasAllShards(directory),
            "Complete official SafeTensors checkpoint required.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        var timer = Stopwatch.StartNew();
        using var gguf = GgufModel.Open(path!);
        var tokenizer = GgufTokenizer.FromGgufModel(gguf);
        var cases = new (string Name, string Prompt, string Continuation)[]
        {
            ("code", "Review this C# function and explain its behavior.",
                "static int Sum(int[] values) { int result = 0; foreach (int value in values) result += value; return result; } "),
            ("json", "Produce a JSON report with a name and a count.",
                """{"name":"sample","count":3,"items":[1,2,3]} """),
            ("reasoning", "A train travels 60 km per hour for three hours. Explain the distance.",
                "The distance equals speed multiplied by time. Multiplying sixty by three gives one hundred eighty kilometers. ")
        };
        if (onlyCase is not null)
        {
            cases = cases.Where(item => item.Name == onlyCase).ToArray();
            Assert.Single(cases);
        }
        var inputs = cases.Select(item =>
        {
            int[] prompt = tokenizer.Encode(item.Prompt).ToArray();
            int[] forced = tokenizer.Encode(string.Concat(Enumerable.Repeat(item.Continuation, 24))).Take(targets).ToArray();
            Assert.NotEmpty(prompt);
            Assert.Equal(targets, forced.Length);
            return (item.Name, Prompt: prompt, Forced: forced);
        }).ToArray();

        // Keep only native logits and greedy token IDs while the GGUF checkpoint runs.
        // This avoids simultaneously faulting in both sets of model weights.
        var nativeResults = CaptureNative();
        GC.Collect();
        var ggufHp = Qwen4ExpHyperparams.FromMetadata(gguf.Metadata, Convert.ToInt32(gguf.Metadata["qwen4exp.block_count"]));
        var ggufTensors = Qwen4ExpTensorSet.Load(gguf, ggufHp, ggufHp.NumLayer);
        using var process = Process.GetCurrentProcess();
        for (int c = 0; c < inputs.Length; c++)
        {
            var item = inputs[c];
            var native = nativeResults[c];
            using var b = new Qwen4ExpForwardPass(gguf, ggufHp, ggufTensors, maxContextLength: 512);
            double minCosine = 1, sumCosine = 0;
            int matching = 0, comparisons = 0, belowTarget = 0;
            (int Native, int Gguf) Compare(ReadOnlySpan<float> x, ReadOnlySpan<float> y, string stage)
            {
                Assert.Equal(y.Length, x.Length);
                double dot = 0, xx = 0, yy = 0;
                int ix = 0, iy = 0;
                for (int i = 0; i < x.Length; i++)
                {
                    dot += (double)x[i] * y[i]; xx += (double)x[i] * x[i]; yy += (double)y[i] * y[i];
                    if (x[i] > x[ix]) ix = i;
                    if (y[i] > y[iy]) iy = i;
                }
                double cosine = dot / Math.Sqrt(xx * yy);
                Assert.True(double.IsFinite(cosine), $"{item.Name}: nonfinite logit cosine");
                if (stage == "prefill" && ix != iy)
                {
                    int nativeRankInGguf = 1, ggufRankInNative = 1;
                    float nativeSecond = float.NegativeInfinity, ggufSecond = float.NegativeInfinity;
                    for (int i = 0; i < x.Length; i++)
                    {
                        if (y[i] > y[ix]) nativeRankInGguf++;
                        if (x[i] > x[iy]) ggufRankInNative++;
                        if (i != ix) nativeSecond = Math.Max(nativeSecond, x[i]);
                        if (i != iy) ggufSecond = Math.Max(ggufSecond, y[i]);
                    }
                    Console.WriteLine($"{item.Name} prefill top tokens: native {ix}, GGUF {iy}; " +
                        $"cross ranks {nativeRankInGguf}/{ggufRankInNative}, " +
                        $"native logits {x[ix]:F5}/{x[iy]:F5}, GGUF logits {y[ix]:F5}/{y[iy]:F5}, " +
                        $"top-two margins {x[ix] - nativeSecond:F5}/{y[iy] - ggufSecond:F5}");
                }
                if (cosine <= 0.98)
                {
                    belowTarget++;
                    Console.WriteLine($"{item.Name} {stage}: cosine {cosine:F6}, native/GGUF argmax {ix}/{iy}");
                    if (enforceParity) Assert.Fail($"{item.Name} {stage}: logit cosine {cosine:F6}");
                }
                minCosine = Math.Min(minCosine, cosine); sumCosine += cosine; comparisons++;
                if (ix == iy) matching++;
                return (ix, iy);
            }
            var prefill = Compare(native.Logits[0], b.Prefill(item.Prompt), "prefill");
            for (int i = 0; i < item.Forced.Length; i++)
                Compare(native.Logits[i + 1], b.Forward(item.Forced[i], item.Prompt.Length + i), $"decode {i}");
            Console.WriteLine($"{item.Name}: {comparisons} teacher-forced comparisons, cosine min/mean {minCosine:F6}/{sumCosine / comparisons:F6}, matching argmax {matching}, below target {belowTarget}");
            b.ResetCache();
            var greedyStart = (native.Greedy[0], ArgMax(b.Prefill(item.Prompt)));
            Assert.Equal(prefill.Native, greedyStart.Item1);
            Assert.Equal(prefill.Gguf, greedyStart.Item2);
            var (greedyMatches, firstDifference) = CompareGreedy(greedyTokens, greedyStart, item.Prompt.Length,
                (token, pos) =>
                {
                    int step = pos - item.Prompt.Length;
                    Assert.Equal(native.Greedy[step], token);
                    return native.Greedy[step + 1];
                }, (token, pos) => ArgMax(b.Forward(token, pos)));
            Console.WriteLine($"{item.Name}: independent greedy tokens matching {greedyMatches}/{greedyTokens}, first difference {firstDifference}");
            RequireGreedyParity(item.Name, greedyTokens, greedyMatches, firstDifference, enforceParity);
        }
        process.Refresh();
        Console.WriteLine($"Total {timer.Elapsed.TotalSeconds:F2}s, peak process working set {process.PeakWorkingSet64 / 1048576} MiB");

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        (float[][] Logits, int[] Greedy)[] CaptureNative()
        {
            using var native = Qwen4SafeTensorsSource.Open(directory!);
            int layers = Convert.ToInt32(native.Metadata["qwen4exp.block_count"]);
            var hp = Qwen4ExpHyperparams.FromMetadata(native.Metadata, layers);
            var tensors = Qwen4ExpTensorSet.Load(native, hp, layers);
            var results = new (float[][] Logits, int[] Greedy)[inputs.Length];
            for (int c = 0; c < inputs.Length; c++)
            {
                var item = inputs[c];
                using var pass = new Qwen4ExpForwardPass(native, hp, tensors, maxContextLength: 512);
                var logits = new float[item.Forced.Length + 1][];
                logits[0] = pass.Prefill(item.Prompt).ToArray();
                for (int i = 0; i < item.Forced.Length; i++)
                    logits[i + 1] = pass.Forward(item.Forced[i], item.Prompt.Length + i).ToArray();
                pass.ResetCache();
                var greedy = new int[greedyTokens];
                greedy[0] = ArgMax(pass.Prefill(item.Prompt));
                for (int i = 1; i < greedy.Length; i++)
                    greedy[i] = ArgMax(pass.Forward(greedy[i - 1], item.Prompt.Length + i - 1));
                results[c] = (logits, greedy);
            }
            return results;
        }
    }

    private static void RequireGreedyParity(string name, int count, int matches, int firstDifference, bool enforce)
    {
        if (enforce && matches != count)
            Assert.Fail($"{name}: greedy token mismatch at {firstDifference}, matched {matches}/{count}.");
    }

    [Fact]
    public void StrictGreedyParityRejectsMismatchWhileDiagnosticsReportIt()
    {
        RequireGreedyParity("code", 2, 2, -1, enforce: true);
        RequireGreedyParity("code", 2, 0, 0, enforce: false);
        Assert.Throws<Xunit.Sdk.FailException>(() => RequireGreedyParity("code", 2, 0, 0, enforce: true));
    }

    private static (int Matches, int FirstDifference) CompareGreedy(int count, (int Native, int Gguf) next,
        int position, Func<int, int, int> nativeStep, Func<int, int, int> ggufStep)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);
        int matches = 0, firstDifference = -1;
        for (int i = 0; i < count; i++)
        {
            if (next.Native == next.Gguf) matches++;
            else if (firstDifference < 0) firstDifference = i;
            if (i + 1 < count)
                next = (nativeStep(next.Native, position + i), ggufStep(next.Gguf, position + i));
        }
        return (matches, firstDifference);
    }

    [Fact]
    public void GreedyComparisonAdvancesEachModelFromItsOwnTokens()
    {
        List<(int Token, int Position)> native = [], gguf = [];
        var result = CompareGreedy(4, (1, 5), 20,
            (token, pos) => { native.Add((token, pos)); return token + 1; },
            (token, pos) => { gguf.Add((token, pos)); return token + 2; });
        Assert.Equal((0, 0), result);
        Assert.Equal(new[] { (1, 20), (2, 21), (3, 22) }, native.ToArray());
        Assert.Equal(new[] { (5, 20), (7, 21), (9, 22) }, gguf.ToArray());
    }

    private static int ArgMax(ReadOnlySpan<float> logits)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
}
