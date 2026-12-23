using System.Diagnostics;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

// Vulkan dequant-in-shader GEMM (Shaders.SgemmQ3K to SgemmQ80) vs the CPU's exact
// PackedSgemmF32.GemmQuant, on REAL Qwen Image block-quantized tensors. Also times the kernel
// against SgemmF16 on the same weights (FP16 upload), for the record.
public sealed unsafe class VulkanSgemmQuantParityTests
{
    private readonly ITestOutputHelper _out;
    public VulkanSgemmQuantParityTests(ITestOutputHelper o) => _out = o;

    private static string RequireModel(string name)
    {
        string? path = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(name);
        Assert.SkipUnless(path != null, $"{name} not found");
        return path!;
    }

    // Picture-model products above 16 rows run in half precision where the device has it (about 1e-3), everything else in fp32.
    private static void AssertClose(VulkanBackend vk, int m, double rel)
        => Assert.True(rel < (m > 16 && vk.HasShaderFloat16Int8 ? 2e-3 : 1e-4), $"relErr {rel:E2}");

    private static double RelErr(float[] cpu, float[] gpu)
    {
        double num = 0, den = 0;
        for (int i = 0; i < cpu.Length; i++) { double d = gpu[i] - cpu[i]; num += d * d; den += (double)cpu[i] * cpu[i]; }
        return Math.Sqrt(num / den);
    }

    [Theory]
    [InlineData("qwen-image-Q3_K_S.gguf", "transformer_blocks.10.img_mlp.net.0.proj.weight", 271)] // Q3_K [12288 x 3072]
    [InlineData("qwen-image-Q3_K_S.gguf", "transformer_blocks.10.img_mlp.net.2.weight", 271)]      // Q3_K [3072 x 12288]
    [InlineData("qwen-image-Q3_K_S.gguf", "transformer_blocks.0.attn.to_q.weight", 271)]           // Q4_K [3072 x 3072]
    [InlineData("qwen-image-Q3_K_S.gguf", "transformer_blocks.10.img_mod.1.weight", 1)]            // M=1 modulation shape
    [InlineData("qwen-image-2.1-turbo-Q5_K_M.gguf", "transformer_blocks.0.attn.to_k.weight", 1024)]         // Q6_K [4096 x 4096]
    [InlineData("qwen-image-2.1-turbo-Q5_K_M.gguf", "transformer_blocks.1.img_mlp.out.weight", 1024)]       // Q6_K [4096 x 12288]
    [InlineData("qwen-image-2.1-turbo-Q5_K_M.gguf", "transformer_blocks.6.img_mlp.gate_up.weight", 1024)]   // Q6_K [24576 x 4096]
    [InlineData("qwen-image-2.1-turbo-Q5_K_M.gguf", "transformer_blocks.9.attn.to_v.weight", 1024)]         // Q8_0 [4096 x 4096]
    public void SgemmQuant_MatchesCpuExactDequant(string model, string tensor, int m)
    {
        using var w = GgufWeightLoader.Open(RequireModel(model));
        Assert.True(w.TryGetRaw(tensor, out nint data, out long byteLen, out var dt, out int n, out int k));

        var rng = new Random(9);
        var x = new float[m * k];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var cpu = new float[m * n];
        fixed (float* px = x, pc = cpu)
            PackedSgemmF32.GemmQuant(pc, px, (byte*)data, dt, m, n, k);

        using var vk = new VulkanBackend();
        var raw = new ReadOnlySpan<byte>((void*)data, checked((int)byteLen));
        var bq = vk.UploadRaw(raw, TensorShape.D2(n, k), dt);
        var a = vk.Upload(x, TensorShape.D2(m, k), exact: true);
        var c = vk.Upload(new float[m * n], TensorShape.D2(m, n), exact: true);

        vk.Sgemm(c, a, bq, m, k, n); // warm-up (pipeline compile)
        var gpu = new float[m * n];
        vk.Download(c, gpu);
        double best = 1e9;
        for (int rep = 0; rep < 3; rep++)
        {
            var sw = Stopwatch.StartNew();
            vk.Sgemm(c, a, bq, m, k, n);
            vk.Download(c, gpu);
            best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
        }

        double rel = RelErr(cpu, gpu);
        vk.SgemmQuant(c, a, bq, m, k, n);
        vk.Download(c, gpu);
        double relFull = RelErr(cpu, gpu);

        // Same weights as FP16 through SgemmF16, for timing context.
        var f32 = w.ReadF32(tensor);
        var half = new Half[f32.Length];
        for (int i = 0; i < f32.Length; i++) half[i] = (Half)f32[i];
        var bh = vk.UploadHalf(half, TensorShape.D2(n, k));
        vk.Sgemm(c, a, bh, m, k, n);
        vk.Download(c, new float[m * n]);
        double bestF16 = 1e9;
        for (int rep = 0; rep < 3; rep++)
        {
            var sw = Stopwatch.StartNew();
            vk.Sgemm(c, a, bh, m, k, n);
            vk.Download(c, new float[m * n]);
            bestF16 = Math.Min(bestF16, sw.Elapsed.TotalMilliseconds);
        }

        string msg = $"{tensor} {dt} [{n}x{k}] m={m}: relErr vs CPU {rel:E2} (SgemmQuant {relFull:E2}); quant {best:F1}ms ({byteLen / 1048576.0:F1} MiB) vs F16 {bestF16:F1}ms ({half.Length * 2 / 1048576.0:F1} MiB)";
        _out.WriteLine(msg);
        Console.WriteLine(msg);
        vk.Free(bq); vk.Free(bh); vk.Free(a); vk.Free(c);

        AssertClose(vk, m, rel);
        Assert.True(relFull < 1e-4, $"SgemmQuant relErr {relFull:E2}");
    }

    // Q5_K coverage from the two checkpoints that use it (SD3.5 medium, Wan2.2-A14B).
    [Theory]
    [InlineData("sd3.5_medium-Q4_K_M.gguf", "joint_blocks.0.x_block.attn.qkv.weight", 1100)]
    [InlineData("sd3.5_medium-Q4_K_M.gguf", "joint_blocks.0.x_block.attn.qkv.weight", 1)]
    [InlineData("wan2.2_t2v_low_noise_14B_Q4_K_S.gguf", "blocks.0.ffn.2.weight", 300)]
    public void Q5K_SgemmAndMatVec_MatchCpu(string model, string tensor, int m)
    {
        using var w = GgufWeightLoader.Open(RequireModel(model));
        Assert.True(w.TryGetRaw(tensor, out nint data, out long byteLen, out var dt, out int n, out int k));
        Assert.Equal(DType.Q5_K, dt);
        var rng = new Random(6);
        var x = new float[m * k];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var cpu = new float[m * n];
        fixed (float* px = x, pc = cpu)
            PackedSgemmF32.GemmQuant(pc, px, (byte*)data, dt, m, n, k);

        using var vk = new VulkanBackend();
        var bq = vk.UploadRaw(new ReadOnlySpan<byte>((void*)data, checked((int)byteLen)), TensorShape.D2(n, k), dt);
        var a = vk.Upload(x, TensorShape.D2(m, k), exact: true);
        var c = vk.Upload(new float[m * n], TensorShape.D2(m, n), exact: true);
        vk.Sgemm(c, a, bq, m, k, n);
        var gpu = new float[m * n];
        vk.Download(c, gpu);
        double rel = RelErr(cpu, gpu);
        string msg = $"Q5_K {tensor} [{n}x{k}] m={m}: relErr vs CPU {rel:E2}";
        _out.WriteLine(msg);
        Console.WriteLine(msg);
        vk.Free(bq); vk.Free(a); vk.Free(c);
        AssertClose(vk, m, rel);
    }

    // FLUX.2's MLP down-projection runs through the fused SgemmSiluGate: A is [M, 2K] (gate | value)
    // and the GEMM input is silu(gate) * value.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Flux2Q4K_SgemmAndSiluGate_MatchCpu(bool siluGate)
    {
        using var w = GgufWeightLoader.Open(RequireModel("flux2-dev-Q4_K_S.gguf"));
        string tensor = siluGate ? "double_blocks.0.img_mlp.2.weight" : "double_blocks.0.img_attn.qkv.weight";
        Assert.True(w.TryGetRaw(tensor, out nint data, out long byteLen, out var dt, out int n, out int k));
        Assert.Equal(DType.Q4_K, dt);
        const int m = 300;
        int aCols = siluGate ? 2 * k : k;
        var rng = new Random(4);
        var a = new float[m * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        var gemmIn = a;
        if (siluGate)
        {
            gemmIn = new float[m * k];
            for (int r = 0; r < m; r++)
                for (int j = 0; j < k; j++)
                {
                    float g = a[r * aCols + j], v = a[r * aCols + k + j];
                    gemmIn[r * k + j] = g / (1f + MathF.Exp(-g)) * v;
                }
        }
        var cpu = new float[m * n];
        fixed (float* px = gemmIn, pc = cpu)
            PackedSgemmF32.GemmQuant(pc, px, (byte*)data, dt, m, n, k);

        using var vk = new VulkanBackend();
        var bq = vk.UploadRaw(new ReadOnlySpan<byte>((void*)data, checked((int)byteLen)), TensorShape.D2(n, k), dt);
        var ag = vk.Upload(a, TensorShape.D2(m, aCols), exact: true);
        var c = vk.Upload(new float[m * n], TensorShape.D2(m, n), exact: true);
        if (siluGate) vk.SgemmSiluGate(c, ag, bq, m, k, n); else vk.Sgemm(c, ag, bq, m, k, n);
        var gpu = new float[m * n];
        vk.Download(c, gpu);
        double rel = RelErr(cpu, gpu);
        string msg = $"FLUX.2 {tensor} [{n}x{k}] m={m} siluGate={siluGate}: relErr vs CPU {rel:E2}";
        _out.WriteLine(msg);
        Console.WriteLine(msg);
        vk.Free(bq); vk.Free(ag); vk.Free(c);
        AssertClose(vk, m, rel);
    }
}
