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
        Bench(DType.Q6_K, 2048, 512, tokens, "Q6_K expert down 2048x512");
        Bench(DType.Q6_K, 512, 2048, 16, "Q6_K expert up, 16 tokens");
        Bench(DType.Q6_K, 2048, 512, 16, "Q6_K expert down, 16 tokens");
        Bench(DType.Q4_K, 512, 2048, 1, "Q4_K x Q8_K gate, 1 token", q8k: true);
        return 0;
    }

    private static void Bench(DType dt, int rows, int cols, int tokens, string name, bool q8k = false)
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

            void Run() { if (q8k) MultiTokenMatVec.MatVecQ4KQ8K(o, w, x, tokens, rows, cols); else MultiTokenMatVec.MatVec(o, w, x, tokens, rows, cols, dt); }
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
