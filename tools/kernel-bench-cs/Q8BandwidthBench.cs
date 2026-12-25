using System.Diagnostics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using OpenTail.Stingray.Cpu;

/// <summary>
/// How close the Q8_0 matrix kernel comes to the memory's own speed, on matrices of the shape of Qwen4's recurrent layers (12288 x 2048 and 2048 x 4096, 30 of each: 1.07 GB, more than any cache):
/// plain reading, the kernel as it is, and the kernel with one block of rows for each thread. Plan: docs/4-performance/2026-12-11-qwen4-remaining-levers-plan.md, E2.
/// </summary>
internal static unsafe class Q8BandwidthBench
{
    public static int Run(string[] args)
    {
        int[] threads = args.Length > 0 ? [.. args.Select(int.Parse)] : [8, 12, 16];
        (int Rows, int Cols)[] shapes = [.. Enumerable.Range(0, 60).Select(i => i % 2 == 0 ? (12288, 2048) : (2048, 4096))];
        long Bytes((int Rows, int Cols) s) => (long)s.Rows * (s.Cols / 32) * 34;
        long total = shapes.Sum(Bytes);
        byte* all = (byte*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)total, 64);
        Parallel.For(0, (int)(total / 34), b =>
        {
            byte* block = all + b * 34L;
            *(Half*)block = (Half)0.01f;
            for (int i = 0; i < 32; i++) block[2 + i] = (byte)(b * 7 + i * 13);
        });
        float[] input = new float[4096], output = new float[12288];
        var rng = new Random(1);
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);
        var modes = new (string Name, Action<int> Pass)[]
        {
            ("read only", t => Static(t, total / 64, (from, to) =>
            {
                var sum = Vector256<long>.Zero;
                for (long i = from; i < to; i++) sum ^= Vector256.Load((long*)(all + i * 64)) ^ Vector256.Load((long*)(all + i * 64 + 32));
                return sum[0];
            })),
            ("kernel", _ => ForEachMatrix((w, rows, cols) => { fixed (float* o = output, x = input) SimdKernels.MatVecQ8_0(o, w, x, rows, cols); })),
            ("kernel, one block a thread", t => ForEachMatrix((w, rows, cols) =>
            {
                byte[] scratch = new byte[SimdKernels.Q8_0ScratchBytes(cols)];
                fixed (float* o = output, x = input)
                fixed (byte* s = scratch)
                {
                    SimdKernels.QuantizeRowToQ8_0(x, cols, s);
                    nint po = (nint)o, ps = (nint)s;
                    int stride = cols / 32 * 34;
                    Static(t, rows, (from, to) => { for (long r = from; r < to; r++) ((float*)po)[r] = SimdKernels.DotQ8_0_Q8_0(w + r * stride, (byte*)ps, cols); return 0; });
                }
            })),
        };
        void ForEachMatrix(MatrixPass pass)
        {
            byte* at = all;
            foreach (var shape in shapes) { pass(at, shape.Rows, shape.Cols); at += Bytes(shape); }
        }

        Console.WriteLine($"{total / 1e9:F2} GB a pass, best and median of 9");
        foreach (int t in threads)
        {
            SimdKernels.CpuThreads = t;
            foreach (bool pool in new[] { false, true })
            {
                SimdKernels.SpinPoolEnabled = pool;
                foreach (var (name, pass) in modes)
                {
                    if (pool && name != "kernel") continue;
                    var times = new double[9];
                    for (int i = 0; i < times.Length; i++)
                    {
                        long start = Stopwatch.GetTimestamp();
                        pass(t);
                        times[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    }
                    Array.Sort(times);
                    Console.WriteLine($"{t,2} threads  {name + (pool ? ", spinning pool" : ""),-30} {times[0],6:F1} ms {total / times[0] / 1e6,5:F1} GB/s   {times[4],6:F1} ms {total / times[4] / 1e6,5:F1} GB/s");
                }
            }
        }
        System.Runtime.InteropServices.NativeMemory.AlignedFree(all);
        return 0;
    }

    private delegate void MatrixPass(byte* weights, int rows, int cols);

    /// <summary>One even part of the work for each thread.</summary>
    private static void Static(int threads, long count, Func<long, long, long> part)
    {
        long keep = 0;
        Parallel.For(0, threads, new ParallelOptions { MaxDegreeOfParallelism = threads }, t => Interlocked.Add(ref keep, part(count * t / threads, count * (t + 1) / threads)));
        GC.KeepAlive(keep);
    }
}
