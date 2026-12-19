using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

/// <summary>Compare independent decode projections with shared-weight multi-token projections on GGUF tensors.</summary>
internal static unsafe class SequenceMatVecBench
{
    public static int Run(string[] args)
    {
        if (args.Length != 1) { Console.Error.WriteLine("sequence-matvec <model.gguf>"); return 1; }
        using var model = GgufModel.Open(args[0]);
        Console.WriteLine($"threads={SimdKernels.CpuThreads}");
        foreach (string kind in new[] { "attn_qkv_gate", "ssm_out", "ffn_gate_shexp", "output" })
        {
            var tensors = (kind == "output" ? new[] { "output.weight" }
                : Enumerable.Range(0, 40).Select(i => $"blk.{i}.{kind}.weight").ToArray())
                .Select(n => model.FindTensor(n)).Where(t => t.HasValue).Select(t => t!.Value).ToArray();
            if (tensors.Length == 0) { Console.WriteLine($"{kind}: absent"); continue; }
            // Compare only like-shaped Q8_0 tensors, whose single-token path uses the same numerics.
            var first = tensors[0];
            if (first.DType != DType.Q8_0) { Console.WriteLine($"{kind}: skipped {first.DType}"); continue; }
            tensors = tensors.Where(t => t.DType == first.DType && t.Dimensions.SequenceEqual(first.Dimensions)).ToArray();
            int cols = checked((int)first.Dimensions[0]), rows = checked((int)first.Dimensions[1]);
            nint[] weights = tensors.Select(t => (nint)model.GetTensorDataPtr(t)).ToArray();
            Console.WriteLine($"{kind}: {rows}x{cols} {first.DType}, matrices={weights.Length}");
            foreach (int sequences in new[] { 2, 4, 8 })
            {
                var rng = new Random(42);
                float[] input = new float[sequences * cols], expected = new float[sequences * rows], actual = new float[sequences * rows];
                for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);
                void Pass(bool grouped)
                {
                    fixed (float* x = input, a = actual, e = expected)
                    {
                        foreach (nint w in weights)
                        {
                            if (grouped) MultiTokenMatVec.MatVec(a, (byte*)w, x, sequences, rows, cols, first.DType);
                            else for (int s = 0; s < sequences; s++)
                                SimdKernels.MatVec(e + (long)s * rows, (byte*)w, x + (long)s * cols, rows, cols, first.DType);
                        }
                    }
                }
                // Check each matrix independently before timing.
                fixed (float* x = input, a = actual, e = expected)
                    foreach (nint w in weights)
                    {
                        for (int s = 0; s < sequences; s++) SimdKernels.MatVec(e + (long)s * rows, (byte*)w, x + (long)s * cols, rows, cols, first.DType);
                        MultiTokenMatVec.MatVec(a, (byte*)w, x, sequences, rows, cols, first.DType);
                        for (int i = 0; i < actual.Length; i++)
                            if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(e[i]))
                                throw new InvalidOperationException($"Mismatch {kind} sequences={sequences} index={i}: {a[i]} != {e[i]}");
                    }
                Pass(false); Pass(true);
                var independent = new List<double>(); var groupedTimes = new List<double>();
                for (int round = 0; round < 3; round++)
                    foreach (bool grouped in round % 2 == 0 ? new[] { false, true } : new[] { true, false })
                    {
                        long start = Stopwatch.GetTimestamp(); Pass(grouped);
                        (grouped ? groupedTimes : independent).Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                    }
                independent.Sort(); groupedTimes.Sort();
                Console.WriteLine($"  sequences={sequences} independent_ms={string.Join(',', independent.Select(v => v.ToString("F1")))} grouped_ms={string.Join(',', groupedTimes.Select(v => v.ToString("F1")))} median_speedup={independent[1] / groupedTimes[1]:F2}x parity=bitwise");
            }
        }
        return 0;
    }
}
