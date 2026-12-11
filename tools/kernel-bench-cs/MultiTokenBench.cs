using System.Diagnostics;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

/// <summary>
/// Throughput of MultiTokenMatVec (the layer-major prefill matmul) at Qwen4-35B-A3B shapes, in multiply-adds per second.
/// Usage: mt-matvec [tokens=128]
/// </summary>
internal static unsafe class MultiTokenBench
{
    public static int Run(string[] args)
    {
        if (args.Length > 0 && args[0] == "sweep") return Sweep();
        int tokens = args.Length > 0 ? int.Parse(args[0], System.Globalization.CultureInfo.InvariantCulture) : 128;
        Console.WriteLine($"tokens={tokens} threads={SimdKernels.CpuThreads}");
        Bench(DType.Q8_0, 12288, 2048, tokens, "Q8_0 attn_qkv_gate 12288x2048");
        Bench(DType.Q8_0, 2048, 4096, tokens, "Q8_0 ssm_out 2048x4096");
        Bench(DType.Q4_K, 512, 2048, tokens, "Q4_K expert gate 512x2048");
        Bench(DType.Q4_K, 2048, 512, tokens, "Q4_K expert down 2048x512");
        Bench(DType.Q4_K, 512, 2048, 4, "Q4_K expert gate, 4 tokens");
        Bench(DType.Q4_K, 512, 2048, tokens, "Q4_K x Q8_K gate 512x2048", q8k: true);
        Bench(DType.Q4_K, 2048, 512, tokens, "Q4_K x Q8_K down 2048x512", q8k: true);
        Bench(DType.Q4_K, 512, 2048, 4, "Q4_K x Q8_K gate, 4 tokens", q8k: true);
        Bench(DType.Q4_K, 512, 2048, 1, "Q4_K x Q8KS gate, 1 token");
        Bench(DType.Q4_K, 512, 2048, 16, "Q4_K expert gate, 16 tokens");
        Bench(DType.Q6_K, 512, 2048, tokens, "Q6_K expert up 512x2048");
        BenchAllExperts(DType.Q6_K, 512, 2048, "Q6_K up, 256 experts x 16 tok (llama 14.8 ms)");
        BenchAllExperts(DType.Q6_K, 2048, 512, "Q6_K down, 256 experts x 16 tok (llama 15.5 ms)");
        BenchAllExperts(DType.Q4_K, 512, 2048, "Q4_K gate, 256 experts x 16 tok (llama 16.0 ms)");
        if (Environment.GetEnvironmentVariable("MT_COUNTS") is { } cs)
        {
            int[] real = cs.Split(',').Select(int.Parse).ToArray();
            BenchAllExperts(DType.Q4_K, 512, 2048, $"Q4_K gate, real counts ({real.Length} experts)", real);
            BenchAllExperts(DType.Q6_K, 512, 2048, $"Q6_K up, real counts ({real.Length} experts)", real);
            BenchAllExperts(DType.Q6_K, 2048, 512, $"Q6_K down, real counts ({real.Length} experts)", real);
            if (Environment.GetEnvironmentVariable("MT_GGUF") is { } path)
            {
                // The same calls on the model file's memory-mapped expert weights (blk.0), as the forward pass reads them.
                using var gguf = GgufModel.Open(path);
                byte* G(string n) => gguf.GetTensorDataPtr(gguf.FindTensor(n)!.Value);
                BenchAllExperts(DType.Q4_K, 512, 2048, "Q4_K gate, real counts, mmapped weights", real, G("blk.0.ffn_gate_exps.weight"));
                BenchAllExperts(DType.Q6_K, 512, 2048, "Q6_K up, real counts, mmapped weights", real, G("blk.0.ffn_up_exps.weight"));
                BenchAllExperts(DType.Q6_K, 2048, 512, "Q6_K down, real counts, mmapped weights", real, G("blk.0.ffn_down_exps.weight"));
            }
        }
        Bench(DType.Q6_K, 512, 2048, 16, "Q6_K up, 16 tok, single-dot tiles", single: true);
        Bench(DType.Q6_K, 512, 2048, tokens, "Q6_K up, single-dot tiles", single: true);
        Bench(DType.Q4_K, 512, 2048, 16, "Q4_K gate, 16 tok, single-dot tiles", single: true);
        Bench(DType.Q4_K, 512, 2048, tokens, "Q4_K gate, single-dot tiles", single: true);
        Bench(DType.Q6_K, 2048, 512, tokens, "Q6_K expert down 2048x512");
        Bench(DType.Q6_K, 512, 2048, 16, "Q6_K expert up, 16 tokens");
        Bench(DType.Q6_K, 2048, 512, 16, "Q6_K expert down, 16 tokens");
        Bench(DType.Q4_K, 512, 2048, 1, "Q4_K x Q8_K gate, 1 token", q8k: true);
        return 0;
    }

    /// <summary>
    /// mt-matvec sweep: the three expert projections with every expert given the same token count (1 to 32), on the model
    /// file's mmapped blk.0 weights when MT_GGUF is set, else synthetic. Shows how throughput falls with tokens per expert.
    /// </summary>
    private static int Sweep()
    {
        Console.WriteLine($"threads={SimdKernels.CpuThreads}");
        GgufModel? gguf = Environment.GetEnvironmentVariable("MT_GGUF") is { } path ? GgufModel.Open(path) : null;
        try
        {
            byte* G(string n) => gguf is null ? null : gguf.GetTensorDataPtr(gguf.FindTensor(n)!.Value);
            foreach (int t in new[] { 1, 2, 4, 8, 16, 32 })
            {
                int[] cnt = Enumerable.Repeat(t, 256).ToArray();
                BenchAllExperts(DType.Q4_K, 512, 2048, $"Q4_K gate, 256 experts x {t} tok", cnt, G("blk.0.ffn_gate_exps.weight"));
                BenchAllExperts(DType.Q4_K, 512, 2048, $"Q4_K gate Q8_K act, 256 x {t} tok", cnt, G("blk.0.ffn_gate_exps.weight"), q8k: true);
                BenchAllExperts(DType.Q6_K, 512, 2048, $"Q6_K up,   256 experts x {t} tok", cnt, G("blk.0.ffn_up_exps.weight"));
                BenchAllExperts(DType.Q6_K, 2048, 512, $"Q6_K down, 256 experts x {t} tok", cnt, G("blk.0.ffn_down_exps.weight"));
            }
        }
        finally { gguf?.Dispose(); }
        return 0;
    }

    /// <summary>A prefill chunk's MoE projection: 256 experts, 16 tokens each, one MatVecGroups call (as the forward pass).</summary>
    private static void BenchAllExperts(DType dt, int rows, int cols, string name, int[]? counts = null, byte* external = null, bool q8k = false)
    {
        const int experts = 256, tok = 16;
        int[] cnt = counts ?? Enumerable.Repeat(tok, experts).ToArray();
        int groups = cnt.Length;
        long rowBytes = dt == DType.Q6_K ? cols / 256 * 210 : cols / 256 * 144;
        long expBytes = rows * rowBytes;
        byte* w = (byte*)NativeMemory.AlignedAlloc((nuint)(experts * expBytes), 64);
        long totalTok = Math.Max((long)experts * tok, cnt.Sum());
        float* x = (float*)NativeMemory.AlignedAlloc((nuint)(totalTok * cols * 4), 64);
        float* o = (float*)NativeMemory.AlignedAlloc((nuint)(totalTok * rows * 4), 64);
        try
        {
            var rng = new Random(5);
            new Span<byte>(w, (int)Math.Min(int.MaxValue, experts * expBytes)).Clear();
            byte[] buf = new byte[expBytes];
            int blk = dt == DType.Q6_K ? 210 : 144;
            for (int e = 0; e < experts; e++)
            {
                rng.NextBytes(buf);
                for (long b = 0; b + blk <= expBytes; b += blk)
                {
                    ushort d = BitConverter.HalfToUInt16Bits((Half)0.004f);
                    if (dt == DType.Q6_K) { buf[b + 208] = (byte)d; buf[b + 209] = (byte)(d >> 8); }
                    else { buf[b] = (byte)d; buf[b + 1] = (byte)(d >> 8); buf[b + 2] = (byte)d; buf[b + 3] = (byte)(d >> 8); }
                }
                buf.AsSpan().CopyTo(new Span<byte>(w + e * expBytes, (int)expBytes));
            }
            for (long i = 0; i < totalTok * cols; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            if (external != null) { NativeMemory.AlignedFree(w); w = external; }
            float** outs = stackalloc float*[groups]; byte** ws = stackalloc byte*[groups]; float** ins = stackalloc float*[groups]; int* toks = stackalloc int[groups];
            long off = 0;
            for (int e = 0; e < groups; e++)
            {
                outs[e] = o + off * rows; ws[e] = w + e * expBytes; ins[e] = x + off * cols; toks[e] = cnt[e]; off += cnt[e];
            }
            MultiTokenMatVec.MatVecGroups(outs, ws, ins, toks, groups, rows, cols, dt, q4kQ8k: q8k);
            double best = double.MaxValue;
            for (int r = 0; r < 5; r++)
            {
                var sw = Stopwatch.StartNew();
                for (int i = 0; i < 5; i++) MultiTokenMatVec.MatVecGroups(outs, ws, ins, toks, groups, rows, cols, dt, q4kQ8k: q8k);
                best = Math.Min(best, sw.Elapsed.TotalSeconds / 5);
            }
            double macs = (double)cnt.Sum() * rows * cols;
            Console.WriteLine($"{name,-50} {best * 1000,8:F2} ms  {macs / best / 1e9,7:F1} GMAC/s");
        }
        finally { if (external == null) NativeMemory.AlignedFree(w); NativeMemory.AlignedFree(x); NativeMemory.AlignedFree(o); }
    }

    /// <summary>ggml's order: activations quantized once, then 16x16 (row, token) tiles in parallel, one single-token dot each.</summary>
    private static void SingleDotTiles(float* o, byte* w, float* x, int tokens, int rows, int cols, DType dt)
    {
        int stride = dt == DType.Q6_K ? SimdKernels.Q8KScratchBytes(cols) : SimdKernels.Q8KSScratchBytes(cols);
        long bpr = dt == DType.Q6_K ? cols / 256 * 210 : cols / 256 * 144;
        byte* s = (byte*)NativeMemory.AlignedAlloc((nuint)((long)tokens * stride), 64);
        try
        {
            System.Threading.Tasks.Parallel.For(0, tokens, t =>
            {
                if (dt == DType.Q6_K) SimdKernels.QuantizeRowToQ8K(x + (long)t * cols, cols, s + (long)t * stride);
                else SimdKernels.QuantizeRowToQ8KS(x + (long)t * cols, cols, s + (long)t * stride);
            });
            int rb = (rows + 15) / 16, tb = (tokens + 15) / 16;
            System.Threading.Tasks.Parallel.For(0, rb * tb, new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = SimdKernels.CpuThreads }, j =>
            {
                int r0 = (j % rb) * 16, t0 = (j / rb) * 16;
                int r1 = Math.Min(rows, r0 + 16), t1 = Math.Min(tokens, t0 + 16);
                for (int t = t0; t < t1; t++)
                {
                    byte* st = s + (long)t * stride;
                    for (int r = r0; r < r1; r++)
                        o[(long)t * rows + r] = dt == DType.Q6_K ? SimdKernels.DotQ6K_Q8K(w + r * bpr, st, cols) : SimdKernels.DotQ4K_Q8KS(w + r * bpr, st, cols);
                }
            });
        }
        finally { NativeMemory.AlignedFree(s); }
    }

    private static void Bench(DType dt, int rows, int cols, int tokens, string name, bool q8k = false, bool single = false)
    {
        long rowBytes = dt == DType.Q8_0 ? cols / 32 * 34 : dt == DType.Q6_K ? cols / 256 * 210 : cols / 256 * 144;
        byte* w = (byte*)NativeMemory.AlignedAlloc((nuint)(rows * rowBytes), 64);
        float* x = (float*)NativeMemory.AlignedAlloc((nuint)((long)tokens * cols * 4), 64);
        float* o = (float*)NativeMemory.AlignedAlloc((nuint)((long)tokens * rows * 4), 64);
        try
        {
            var rng = new Random(3);
            var span = new Span<byte>(w, (int)(rows * rowBytes));
            rng.NextBytes(span);
            int blk = dt == DType.Q8_0 ? 34 : dt == DType.Q6_K ? 210 : 144;
            for (long b = 0; b + blk <= rows * rowBytes; b += blk)
            {
                if (dt == DType.Q6_K)
                {
                    ushort d6 = BitConverter.HalfToUInt16Bits((Half)0.004f);
                    w[b + 208] = (byte)d6; w[b + 209] = (byte)(d6 >> 8);
                    continue;
                }
                ushort d = BitConverter.HalfToUInt16Bits((Half)0.004f);
                w[b] = (byte)d; w[b + 1] = (byte)(d >> 8);
                if (dt == DType.Q4_K) { w[b + 2] = (byte)d; w[b + 3] = (byte)(d >> 8); }
            }
            for (long i = 0; i < (long)tokens * cols; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);

            void Run() { if (single) SingleDotTiles(o, w, x, tokens, rows, cols, dt); else if (q8k) MultiTokenMatVec.MatVecQ4KQ8K(o, w, x, tokens, rows, cols); else MultiTokenMatVec.MatVec(o, w, x, tokens, rows, cols, dt); }
            Run();
            int reps = Math.Max(3, (int)(2e9 / ((double)rows * cols * tokens)));
            double best = double.MaxValue;
            for (int r = 0; r < 3; r++)
            {
                var sw = Stopwatch.StartNew();
                for (int i = 0; i < reps; i++) Run();
                best = Math.Min(best, sw.Elapsed.TotalSeconds / reps);
            }
            double macs = (double)rows * cols * tokens;
            Console.WriteLine($"{name,-34} {best * 1000,8:F3} ms  {macs / best / 1e9,7:F1} GMAC/s");
        }
        finally
        {
            NativeMemory.AlignedFree(w); NativeMemory.AlignedFree(x); NativeMemory.AlignedFree(o);
        }
    }
}
