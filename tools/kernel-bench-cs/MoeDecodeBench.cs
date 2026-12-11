using System.Diagnostics;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

/// <summary>
/// Decode-step MoE in isolation, at Qwen4-35B-A3B's shape: per layer, 8 of 256 experts, each a Q4_K gate and up
/// (512 x 2048) and a down (2048 x 512). Experts live in one large buffer (several layers, beyond cache), as in the
/// memory-mapped model. Reports ms per "token" (all layers) for the per-expert SimdKernels.MatVec loop the forward pass
/// uses, the Q8_K kernel, and one contiguous matvec over the same number of bytes (the bandwidth reference).
/// Usage: moe-decode [layers=8] [tokens=40] [threads from STINGRAY_CPU_THREADS]
/// </summary>
internal static unsafe class MoeDecodeBench
{
    private const int Experts = 256, TopK = 8, Embd = 2048, Inter = 512, RowBytes2048 = 2048 / 256 * 144, RowBytes512 = 512 / 256 * 144;

    public static int Run(string[] args)
    {
        int layers = args.Length > 0 ? int.Parse(args[0], System.Globalization.CultureInfo.InvariantCulture) : 8;
        int tokens = args.Length > 1 ? int.Parse(args[1], System.Globalization.CultureInfo.InvariantCulture) : 40;
        long gateBytes = (long)Inter * RowBytes2048;          // one expert's gate (or up)
        long downBytes = (long)Embd * RowBytes512;            // one expert's down
        long perLayer = Experts * (2 * gateBytes + downBytes);
        long total = layers * perLayer;
        Console.WriteLine($"layers={layers} tokens={tokens} threads={SimdKernels.CpuThreads} buffer={total / (1 << 20)} MiB; per token reads {(long)layers * TopK * (2 * gateBytes + downBytes) / (1 << 20)} MiB of experts");

        byte* w = (byte*)NativeMemory.AlignedAlloc((nuint)total, 4096);
        float* x = (float*)NativeMemory.AlignedAlloc(Embd * 4, 64);
        float* gate = (float*)NativeMemory.AlignedAlloc(Inter * 4, 64);
        float* up = (float*)NativeMemory.AlignedAlloc(Inter * 4, 64);
        float* down = (float*)NativeMemory.AlignedAlloc(Embd * 4, 64);
        float* big = (float*)NativeMemory.AlignedAlloc(1 << 22, 64);
        try
        {
            var rng = new Random(5);
            Fill(w, total, rng);
            for (int i = 0; i < Embd; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            var picks = new int[tokens * layers * TopK];
            for (int i = 0; i < picks.Length; i++) picks[i] = rng.Next(Experts);

            byte* Gate(int l, int e) => w + l * perLayer + (long)e * gateBytes;
            byte* Up(int l, int e) => w + l * perLayer + Experts * gateBytes + (long)e * gateBytes;
            byte* Down(int l, int e) => w + l * perLayer + 2L * Experts * gateBytes + (long)e * downBytes;

            void PerExpert(bool q8k)
            {
                for (int t = 0; t < tokens; t++)
                    for (int l = 0; l < layers; l++)
                        for (int k = 0; k < TopK; k++)
                        {
                            int e = picks[(t * layers + l) * TopK + k];
                            if (q8k)
                            {
                                Q4KQ8KKernels.MatVecQ4K_Q8K(gate, Gate(l, e), x, Inter, Embd);
                                Q4KQ8KKernels.MatVecQ4K_Q8K(up, Up(l, e), x, Inter, Embd);
                                Q4KQ8KKernels.MatVecQ4K_Q8K(down, Down(l, e), gate, Embd, Inter);
                            }
                            else
                            {
                                SimdKernels.MatVec(gate, Gate(l, e), x, Inter, Embd, DType.Q4_K);
                                SimdKernels.MatVec(up, Up(l, e), x, Inter, Embd, DType.Q4_K);
                                SimdKernels.MatVec(down, Down(l, e), gate, Embd, Inter, DType.Q4_K);
                            }
                        }
            }

            // Grouped: per layer, one parallel pass over the row blocks of all 8 gates and 8 ups, then one over the 8 downs.
            int sbytes = SimdKernels.Q8KSScratchBytes(Embd), sbytes2 = SimdKernels.Q8KSScratchBytes(Inter);
            byte* sx = (byte*)NativeMemory.AlignedAlloc((nuint)sbytes, 64);
            byte* sg = (byte*)NativeMemory.AlignedAlloc((nuint)(sbytes2 * TopK), 64);
            float* gAll = (float*)NativeMemory.AlignedAlloc(TopK * Inter * 4, 64);
            float* uAll = (float*)NativeMemory.AlignedAlloc(TopK * Inter * 4, 64);
            float* dAll = (float*)NativeMemory.AlignedAlloc(TopK * Embd * 4, 64);
            int blockRows = int.TryParse(Environment.GetEnvironmentVariable("MOE_BLOCK_ROWS"), out int br) ? br : 32;
            void Grouped()
            {
                int* ex = stackalloc int[TopK];
                for (int t = 0; t < tokens; t++)
                    for (int l = 0; l < layers; l++)
                    {
                        for (int k = 0; k < TopK; k++) ex[k] = picks[(t * layers + l) * TopK + k];
                        int ll = l;
                        int* exl = ex;
                        SimdKernels.QuantizeRowToQ8KS(x, Embd, sx);
                        int gb = Inter / blockRows;               // blocks per gate/up matrix
                        SimdKernels.KernelFor(0, 2 * TopK * gb, j =>
                        {
                            int m = j / gb, b = j - m * gb;        // m < TopK: gate of expert m, else up of expert m-TopK
                            int k = m % TopK;
                            byte* wm = m < TopK ? Gate(ll, exl[k]) : Up(ll, exl[k]);
                            float* o = (m < TopK ? gAll : uAll) + k * Inter;
                            for (int r = b * blockRows; r < (b + 1) * blockRows; r += 2)
                            {
                                SimdKernels.DotQ4K_Q8KS_2Row(wm + (long)r * RowBytes2048, wm + (long)(r + 1) * RowBytes2048, sx, Embd, out float o0, out float o1);
                                o[r] = o0; o[r + 1] = o1;
                            }
                        });
                        for (int k = 0; k < TopK; k++)
                        {
                            for (int i = 0; i < Inter; i++) { float g = gAll[k * Inter + i]; gAll[k * Inter + i] = g / (1f + MathF.Exp(-g)) * uAll[k * Inter + i]; }
                            SimdKernels.QuantizeRowToQ8KS(gAll + k * Inter, Inter, sg + k * sbytes2);
                        }
                        int db = Embd / blockRows;
                        SimdKernels.KernelFor(0, TopK * db, j =>
                        {
                            int k = j / db, b = j - k * db;
                            byte* wm = Down(ll, exl[k]);
                            float* o = dAll + k * Embd;
                            for (int r = b * blockRows; r < (b + 1) * blockRows; r += 2)
                            {
                                SimdKernels.DotQ4K_Q8KS_2Row(wm + (long)r * RowBytes512, wm + (long)(r + 1) * RowBytes512, sg + k * sbytes2, Inter, out float o0, out float o1);
                                o[r] = o0; o[r + 1] = o1;
                            }
                        });
                    }
            }

            // Bandwidth reference: the same bytes per token as one contiguous Q4_K matrix of 2048 columns.
            long bytesPerToken = (long)layers * TopK * (2 * gateBytes + downBytes);
            int bigRows = (int)(bytesPerToken / RowBytes2048);
            void Contiguous()
            {
                for (int t = 0; t < tokens; t++)
                {
                    byte* start = w + (long)(t % layers) * perLayer;
                    for (int r0 = 0; r0 < bigRows; r0 += 1 << 20 >> 2)
                    {
                        int rows = Math.Min(1 << 20 >> 2, bigRows - r0);
                        SimdKernels.MatVec(big, start + (long)r0 * RowBytes2048, x, rows, Embd, DType.Q4_K);
                    }
                }
            }

            void Time(string name, Action a)
            {
                a(); // warm-up (JIT, page-in)
                var best = double.MaxValue;
                for (int rep = 0; rep < 3; rep++)
                {
                    var sw = Stopwatch.StartNew();
                    a();
                    best = Math.Min(best, sw.Elapsed.TotalMilliseconds / tokens);
                }
                Console.WriteLine($"{name,-34} {best,8:F2} ms/token  {bytesPerToken / (best / 1000.0) / 1e9,6:F1} GB/s");
            }

            Time("per-expert MatVec (Q8_KS)", () => PerExpert(false));
            Time("per-expert MatVecQ4K_Q8K", () => PerExpert(true));
            Time($"grouped, {blockRows}-row blocks", Grouped);
            Time("contiguous MatVec, same bytes", Contiguous);
        }
        finally
        {
            NativeMemory.AlignedFree(w); NativeMemory.AlignedFree(x); NativeMemory.AlignedFree(gate);
            NativeMemory.AlignedFree(up); NativeMemory.AlignedFree(down); NativeMemory.AlignedFree(big);
        }
        return 0;
    }

    private static void Fill(byte* w, long n, Random rng)
    {
        const int chunk = 1 << 24;
        var buf = new byte[chunk];
        for (long off = 0; off < n; off += chunk)
        {
            int len = (int)Math.Min(chunk, n - off);
            rng.NextBytes(buf);
            new ReadOnlySpan<byte>(buf, 0, len).CopyTo(new Span<byte>(w + off, len));
        }
        for (long b = 0; b + 144 <= n; b += 144)
        {
            ushort d = BitConverter.HalfToUInt16Bits((Half)0.005f);
            ushort dm = BitConverter.HalfToUInt16Bits((Half)0.003f);
            w[b] = (byte)d; w[b + 1] = (byte)(d >> 8); w[b + 2] = (byte)dm; w[b + 3] = (byte)(dm >> 8);
        }
    }
}
