using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// Batched matrix-vector product for T tokens, <c>output[t] = W * input[t]</c>. Every output is
/// bit-identical to <see cref="SimdKernels.MatVec"/> called once per token, so batched prefill gives
/// the same result as the token-by-token path. Weight rows are processed in blocks, and each block is
/// dotted against all tokens while it is still in cache, so the weights are read once per call
/// instead of once per token.
/// </summary>
/// <remarks>Only Q8_0, Q4_K (AVX2 path) and BFloat16 are blocked. Every other dtype, and any call with
/// at most one token, falls back to the per-token <see cref="SimdKernels.MatVec"/> loop unchanged.</remarks>
public static unsafe class MultiTokenMatVec
{
    /// <summary>Weight rows per block. Even, so Q4_K row pairs start on even rows as in <c>SimdKernels.MatVecQ4K</c>.</summary>
    private const int RowBlock = 16;
    private const int MinRowsForParallel = 64;
    private const long ParallelQuantMinValues = 32 * 1024;

    [ThreadStatic] private static nint t_scratch;
    [ThreadStatic] private static long t_scratchBytes;

    /// <summary>
    /// The calling thread's activation scratch, grown when too small and otherwise reused. A prefill call needs several MB,
    /// and a fresh native allocation per call (about ten per layer) paid page faults on every one. A call uses its scratch
    /// only until it returns and never rents again inside, so one buffer per thread is enough; concurrent callers on
    /// other threads have their own.
    /// </summary>
    private static byte* RentScratch(long bytes)
    {
        if (bytes > t_scratchBytes)
        {
            if (t_scratch != 0) NativeMemory.AlignedFree((void*)t_scratch);
            t_scratch = 0; t_scratchBytes = 0;
            long size = Math.Max(bytes, 1L << 20);
            byte* p = (byte*)NativeMemory.AlignedAlloc((nuint)size, 64);
            if (p == null) throw new OutOfMemoryException("MultiTokenMatVec activation scratch");
            t_scratch = (nint)p; t_scratchBytes = size;
        }
        return (byte*)t_scratch;
    }

    /// <summary>
    /// Computes <c>output[t * rows + r] = dot(weights row r, input row t)</c> for every token <paramref name="tokens"/>.
    /// <paramref name="output"/> is [tokens][rows] row-major; <paramref name="input"/> is [tokens][cols].
    /// </summary>
    /// <param name="parallel">False runs every row block on the calling thread, for callers that parallelise across
    /// calls (one MoE expert per worker). The results do not depend on it.</param>
    public static void MatVec(float* output, byte* weights, float* input, int tokens, int rows, int cols, DType dtype, bool parallel = true)
    {
        if ((tokens <= 1 && parallel) || !Blockable(dtype, cols))
        {
            // The same per-token call either way; with several tokens they run concurrently (results do not depend on it).
            if (parallel && tokens > 1)
                Parallel.For(0, tokens, t =>
                    SimdKernels.MatVec(output + (long)t * rows, weights, input + (long)t * cols, rows, cols, dtype));
            else
                for (int t = 0; t < tokens; t++)
                    SimdKernels.MatVec(output + (long)t * rows, weights, input + (long)t * cols, rows, cols, dtype);
            return;
        }

        int scratchPerToken = dtype switch
        {
            DType.Q8_0 => SimdKernels.Q8_0ScratchBytes(cols),
            DType.Q4_K => SimdKernels.Q8KSScratchBytes(cols),
            DType.Q6_K => SimdKernels.Q8KScratchBytes(cols),
            _ => 0,
        };
        byte* scratch = null;
        if (scratchPerToken > 0)
        {
            scratch = RentScratch((long)tokens * scratchPerToken);
            if (scratch == null) throw new OutOfMemoryException("MultiTokenMatVec activation scratch");
        }

        try
        {
            // Quantize each token's activations once, exactly as the per-token kernel does. Tokens are independent, so a
            // large batch quantizes in parallel (a 512-token chunk is millions of values per call).
            if (scratch != null) RoundAll(input, tokens, cols, scratch, scratchPerToken, dtype, q8k: false, parallel);

            // MatVecQ4K's parallel branch adds bias 0f to an unpaired last row, which maps -0 to +0; the
            // serial branch does not. Mirror whichever branch the per-token call would take.
            bool q4ParallelBranch = SplitsRows(rows);
            int blocks = (rows + RowBlock - 1) / RowBlock;

            // Few row blocks (a 260-row HC projection is 17) leave threads idle behind large items, so tokens are split
            // too. Each (row, token) output is the same per-token dot whichever token group it falls in.
            int threads = SimdKernels.ParallelOpts.MaxDegreeOfParallelism;
            int tokenBlock = tokens;
            if (parallel && blocks < 4 * threads && tokens >= 32)
            {
                int splits = Math.Min((4 * threads + blocks - 1) / blocks, tokens / 16);
                tokenBlock = ((tokens + splits - 1) / splits + 7) & ~7;
            }
            int tokenBlocks = (tokens + tokenBlock - 1) / tokenBlock;
            int scratchStride = scratchPerToken;

            if (parallel && rows >= MinRowsForParallel && tokenBlocks > 1)
                SimdKernels.KernelPieces(blocks * tokenBlocks, j =>
                {
                    int b = j % blocks, t0 = (j / blocks) * tokenBlock;
                    int tc = Math.Min(tokenBlock, tokens - t0);
                    RunBlock(dtype, output + (long)t0 * rows, weights, scratch == null ? null : scratch + (long)t0 * scratchStride,
                        input + (long)t0 * cols, tc, rows, cols, b, q4ParallelBranch);
                });
            else if (parallel && rows >= MinRowsForParallel)
                SimdKernels.KernelPieces(blocks, b =>
                    RunBlock(dtype, output, weights, scratch, input, tokens, rows, cols, b, q4ParallelBranch));
            else
                for (int b = 0; b < blocks; b++)
                    RunBlock(dtype, output, weights, scratch, input, tokens, rows, cols, b, q4ParallelBranch);
        }
        finally
        {
            // scratch is the calling thread's reused buffer (RentScratch); nothing to free.
        }
    }

    /// <summary>
    /// Q4_K weights times activations quantized to ggml's Q8_K (<see cref="Q4KQ8KKernels"/>), for T tokens, each output
    /// bit-identical to <see cref="Q4KQ8KKernels.MatVecQ4K_Q8K"/> per token. Same blocking and threading as <see cref="MatVec"/>.
    /// </summary>
    public static void MatVecQ4KQ8K(float* output, byte* weights, float* input, int tokens, int rows, int cols, bool parallel = true)
    {
        if (tokens <= 1 && parallel)
        {
            for (int t = 0; t < tokens; t++)
                Q4KQ8KKernels.MatVecQ4K_Q8K(output + (long)t * rows, weights, input + (long)t * cols, rows, cols);
            return;
        }

        int stride = SimdKernels.Q8KScratchBytes(cols);
        byte* scratch = RentScratch((long)tokens * stride);
        if (scratch == null) throw new OutOfMemoryException("MultiTokenMatVec activation scratch");
        try
        {
            if (parallel && (long)tokens * cols >= ParallelQuantMinValues)
                SimdKernels.KernelFor(0, tokens, t => SimdKernels.QuantizeRowToQ8K(input + (long)t * cols, cols, scratch + (long)t * stride));
            else
                for (int t = 0; t < tokens; t++)
                    SimdKernels.QuantizeRowToQ8K(input + (long)t * cols, cols, scratch + (long)t * stride);

            int bpr = (cols / 256) * 144;
            int blocks = (rows + RowBlock - 1) / RowBlock;
            void Block(int b)
            {
                int r0 = b * RowBlock, r1 = Math.Min(rows, r0 + RowBlock);
                int t = 0;
                for (; t + 4 <= tokens; t += 4)
                {
                    byte* s = scratch + (long)t * stride;
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                        Q4KQ8KKernels.DotQ4K_Q8K_4In(weights + (long)r * bpr, s, s + stride, s + 2L * stride, s + 3L * stride, cols,
                            out o[r], out o[rows + r], out o[2L * rows + r], out o[3L * rows + r]);
                }
                for (; t < tokens; t++)
                {
                    byte* s = scratch + (long)t * stride;
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                        o[r] = Q4KQ8KKernels.DotQ4K_Q8K(weights + (long)r * bpr, s, cols);
                }
            }
            if (parallel && rows >= MinRowsForParallel)
                SimdKernels.KernelPieces(blocks, Block);
            else
                for (int b = 0; b < blocks; b++) Block(b);
        }
        finally
        {
            // scratch is the calling thread's reused buffer (RentScratch); nothing to free.
        }
    }

    /// <summary>
    /// <c>outputs[i] = weights[i] * inputs[i]</c> for <paramref name="count"/> matrices of one shape and type, with the row
    /// blocks of all of them in one parallel pass. Each output is bit-identical to <see cref="SimdKernels.MatVec"/> on that
    /// matrix. A decode step's MoE experts are many 0.6 MB matvecs: in isolation (tools/kernel-bench-cs moe-decode) one pass
    /// over all of them read 33.5 GB/s against 22 GB/s for one matvec at a time; 32-row blocks beat 16 and 64.
    /// </summary>
    public static void MatVecMany(float** outputs, byte** weights, float** inputs, int count, int rows, int cols, DType dtype, int rowBlock = 32)
    {
        if (count <= 0) return;
        if (!Blockable(dtype, cols) || (rowBlock & 1) != 0)
        {
            for (int i = 0; i < count; i++)
                SimdKernels.MatVec(outputs[i], weights[i], inputs[i], rows, cols, dtype);
            return;
        }

        int scratchPerItem = dtype switch
        {
            DType.Q8_0 => SimdKernels.Q8_0ScratchBytes(cols),
            DType.Q4_K => SimdKernels.Q8KSScratchBytes(cols),
            DType.Q6_K => SimdKernels.Q8KScratchBytes(cols),
            _ => 0,
        };
        byte* scratch = null;
        if (scratchPerItem > 0)
        {
            scratch = RentScratch((long)count * scratchPerItem);
            if (scratch == null) throw new OutOfMemoryException("MultiTokenMatVec activation scratch");
        }
        try
        {
            for (int i = 0; i < count; i++)
            {
                byte* s = scratch + (long)i * scratchPerItem;
                // A decode step's gate and up matvecs of every expert share one input: quantize it once and copy the
                // bytes (the same deterministic quantization, so outputs are unchanged).
                int same = -1;
                for (int j = 0; j < i; j++) if (inputs[j] == inputs[i]) { same = j; break; }
                if (same >= 0) { Buffer.MemoryCopy(scratch + (long)same * scratchPerItem, s, scratchPerItem, scratchPerItem); continue; }
                if (dtype == DType.Q8_0) SimdKernels.QuantizeRowToQ8_0(inputs[i], cols, s);
                else if (dtype == DType.Q4_K) SimdKernels.QuantizeRowToQ8KS(inputs[i], cols, s);
                else if (dtype == DType.Q6_K) SimdKernels.QuantizeRowToQ8K(inputs[i], cols, s);
            }
            bool q4ParallelBranch = rows >= MinRowsForParallel
                && Math.Min(SimdKernels.ParallelOpts.MaxDegreeOfParallelism, (rows + 63) / 64) > 1;
            int blocks = (rows + rowBlock - 1) / rowBlock;
            SimdKernels.KernelPieces(count * blocks, j =>
            {
                int i = j / blocks;
                RunBlock(dtype, outputs[i], weights[i], scratch + (long)i * scratchPerItem, inputs[i], 1, rows, cols,
                    j - i * blocks, q4ParallelBranch, rowBlock);
            });
        }
        finally
        {
            // scratch is the calling thread's reused buffer (RentScratch); nothing to free.
        }
    }

    /// <summary>
    /// <c>outputs[i] = weights[i] * inputs[i]</c> for <paramref name="count"/> groups of one shape and type, group i with
    /// <c>tokens[i]</c> tokens ([tokens][rows] out, [tokens][cols] in), with the row blocks of every group in one parallel
    /// pass. Each output is bit-identical to <see cref="MatVec"/> on that group with <c>parallel: false</c>: the same
    /// activation quantization and the same <see cref="RunBlock"/> per row block, only scheduled together. A prefill
    /// chunk's MoE experts get uneven token counts; one expert per worker left threads idle behind the busiest expert.
    /// </summary>
    public static void MatVecGroups(float** outputs, byte** weights, float** inputs, int* tokens, int count, int rows, int cols,
        DType dtype, int rowBlock = RowBlock, bool q4kQ8k = false)
    {
        if (count <= 0) return;
        if (!Blockable(dtype, cols) || (rowBlock & 1) != 0)
        {
            for (int i = 0; i < count; i++)
                if (q4kQ8k && dtype == DType.Q4_K)
                    MatVecQ4KQ8K(outputs[i], weights[i], inputs[i], tokens[i], rows, cols, parallel: false);
                else
                    MatVec(outputs[i], weights[i], inputs[i], tokens[i], rows, cols, dtype, parallel: false);
            return;
        }
        // Q4_K with ggml's Q8_K activation (opt-in; see MatVecQ4KQ8K): each output equals that kernel's per token.
        bool q8k = q4kQ8k && dtype == DType.Q4_K;
        int stride = RoundedBytes(dtype, cols, q8k);
        var offsets = new long[count + 1];
        for (int i = 0; i < count; i++) offsets[i + 1] = offsets[i] + (long)tokens[i] * stride;
        byte* scratch = stride > 0 && offsets[count] > 0 ? RentScratch(offsets[count]) : null;
        if (scratch != null)
            SimdKernels.KernelFor(0, count, i =>
            {
                for (int t = 0; t < tokens[i]; t++) Round(inputs[i] + (long)t * cols, cols, scratch + offsets[i] + (long)t * stride, dtype, q8k);
            });
        bool q4ParallelBranch = SplitsRows(rows);
        int blocks = (rows + rowBlock - 1) / rowBlock;
        SimdKernels.KernelPieces(count * blocks, j =>
        {
            int i = j / blocks;
            RunBlock(dtype, outputs[i], weights[i], scratch == null ? null : scratch + offsets[i], inputs[i], tokens[i], rows, cols,
                j - i * blocks, q4ParallelBranch, rowBlock, q8k: q8k);
        });
    }

    /// <summary>
    /// <see cref="MatVecGroups"/> where the groups choose their tokens from one shared input: token j of group i is row <c>picks[i][j]</c> of
    /// <paramref name="input"/> ([<paramref name="inputTokens"/>][cols]). Each token's input is rounded once, however many groups choose it, and
    /// nothing is copied together first. The experts of a mixture read a chunk this way: eight experts, gate and up, read each token. Every output is
    /// bit-identical to <see cref="MatVec"/> on the chosen rows with <c>parallel: false</c>.
    /// </summary>
    public static void MatVecPicked(float** outputs, byte** weights, float* input, int inputTokens, int** picks, int* tokens, int count, int rows, int cols,
        DType dtype, bool q4kQ8k = false)
    {
        if (count <= 0) return;
        if (!Blockable(dtype, cols))
        {
            for (int i = 0; i < count; i++)
            {
                float* chosen = (float*)NativeMemory.Alloc((nuint)tokens[i] * (nuint)cols, sizeof(float));
                try
                {
                    for (int t = 0; t < tokens[i]; t++) new ReadOnlySpan<float>(input + (long)picks[i][t] * cols, cols).CopyTo(new Span<float>(chosen + (long)t * cols, cols));
                    if (q4kQ8k && dtype == DType.Q4_K)
                        MatVecQ4KQ8K(outputs[i], weights[i], chosen, tokens[i], rows, cols, parallel: false);
                    else
                        MatVec(outputs[i], weights[i], chosen, tokens[i], rows, cols, dtype, parallel: false);
                }
                finally { NativeMemory.Free(chosen); }
            }
            return;
        }
        bool q8k = q4kQ8k && dtype == DType.Q4_K;
        int stride = RoundedBytes(dtype, cols, q8k);
        byte* scratch = stride > 0 && inputTokens > 0 ? RentScratch((long)inputTokens * stride) : null;
        if (scratch != null) RoundAll(input, inputTokens, cols, scratch, stride, dtype, q8k, parallel: true);
        bool q4ParallelBranch = SplitsRows(rows);
        int blocks = (rows + RowBlock - 1) / RowBlock;
        SimdKernels.KernelPieces(count * blocks, j =>
        {
            int i = j / blocks;
            RunBlock(dtype, outputs[i], weights[i], scratch, input, tokens[i], rows, cols, j - i * blocks, q4ParallelBranch, pick: picks[i], q8k: q8k);
        });
    }

    /// <summary>Bytes of one token's rounded input, or 0 where the weights take it in float.</summary>
    private static int RoundedBytes(DType dtype, int cols, bool q8k) => dtype switch
    {
        DType.Q8_0 => SimdKernels.Q8_0ScratchBytes(cols),
        DType.Q4_K => q8k ? SimdKernels.Q8KScratchBytes(cols) : SimdKernels.Q8KSScratchBytes(cols),
        DType.Q6_K => SimdKernels.Q8KScratchBytes(cols),
        _ => 0,
    };

    private static void Round(float* x, int cols, byte* rounded, DType dtype, bool q8k)
    {
        if (dtype == DType.Q8_0) SimdKernels.QuantizeRowToQ8_0(x, cols, rounded);
        else if (dtype == DType.Q4_K && !q8k) SimdKernels.QuantizeRowToQ8KS(x, cols, rounded);
        else SimdKernels.QuantizeRowToQ8K(x, cols, rounded);
    }

    private static void RoundAll(float* input, int tokens, int cols, byte* scratch, int stride, DType dtype, bool q8k, bool parallel)
    {
        if (parallel && (long)tokens * cols >= ParallelQuantMinValues)
            SimdKernels.KernelFor(0, tokens, t => Round(input + (long)t * cols, cols, scratch + (long)t * stride, dtype, q8k));
        else
            for (int t = 0; t < tokens; t++) Round(input + (long)t * cols, cols, scratch + (long)t * stride, dtype, q8k);
    }

    /// <summary>Whether a single-token product over this many rows runs on several threads, which decides a detail of the last row's sum.</summary>
    private static bool SplitsRows(int rows) =>
        rows >= MinRowsForParallel && Math.Min(SimdKernels.ParallelOpts.MaxDegreeOfParallelism, (rows + 63) / 64) > 1;

    private static bool Blockable(DType dtype, int cols) => dtype switch
    {
        DType.Q8_0 => true,
        DType.BFloat16 => true,
        DType.Q6_K => cols % 256 == 0,
        DType.Q4_K => Avx2.IsSupported && Fma.IsSupported && cols >= 256 && !SimdKernels.LegacyDotQ4K,
        _ => false,
    };

    /// <summary>The rounded input of a block's token <paramref name="t"/>: that row, or the row it chose.</summary>
    private static byte* At(byte* scratch, int stride, int* pick, int t) => scratch + (long)(pick == null ? t : pick[t]) * stride;

    /// <summary>One row block of Q4_K x Q8_K for <paramref name="tokens"/> tokens, as in <see cref="MatVecQ4KQ8K"/>.</summary>
    private static void RunBlockQ4KQ8K(float* output, byte* weights, byte* scratch, int tokens, int rows, int cols, int block, int rowBlock, int* pick)
    {
        int stride = SimdKernels.Q8KScratchBytes(cols);
        int bpr = (cols / 256) * 144;
        int r0 = block * rowBlock, r1 = Math.Min(rows, r0 + rowBlock);
        int t = 0;
        for (; t + 4 <= tokens; t += 4)
        {
            byte* s0 = At(scratch, stride, pick, t), s1 = At(scratch, stride, pick, t + 1), s2 = At(scratch, stride, pick, t + 2), s3 = At(scratch, stride, pick, t + 3);
            float* o = output + (long)t * rows;
            for (int r = r0; r < r1; r++)
                Q4KQ8KKernels.DotQ4K_Q8K_4In(weights + (long)r * bpr, s0, s1, s2, s3, cols,
                    out o[r], out o[rows + r], out o[2L * rows + r], out o[3L * rows + r]);
        }
        for (; t < tokens; t++)
        {
            byte* s = At(scratch, stride, pick, t);
            float* o = output + (long)t * rows;
            for (int r = r0; r < r1; r++)
                o[r] = Q4KQ8KKernels.DotQ4K_Q8K(weights + (long)r * bpr, s, cols);
        }
    }

    private static void RunBlock(DType dtype, float* output, byte* weights, byte* scratch, float* input,
        int tokens, int rows, int cols, int block, bool q4ParallelBranch, int rowBlock = RowBlock, int* pick = null, bool q8k = false)
    {
        if (q8k)
        {
            RunBlockQ4KQ8K(output, weights, scratch, tokens, rows, cols, block, rowBlock, pick);
            return;
        }
        int r0 = block * rowBlock;
        int r1 = Math.Min(rows, r0 + rowBlock);
        switch (dtype)
        {
            case DType.Q8_0:
            {
                int bpr = (cols / 32) * 34;
                int stride = SimdKernels.Q8_0ScratchBytes(cols);
                int t = 0;
                // Four tokens per pass over a row: DotQ8_0_Q8_0_4In decodes each weight block once and is bit-identical
                // to DotQ8_0_Q8_0 for every token.
                for (; t + 4 <= tokens; t += 4)
                {
                    byte* s0 = At(scratch, stride, pick, t), s1 = At(scratch, stride, pick, t + 1), s2 = At(scratch, stride, pick, t + 2), s3 = At(scratch, stride, pick, t + 3);
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                    {
                        SimdKernels.DotQ8_0_Q8_0_4In(weights + (long)r * bpr, s0, s1, s2, s3, cols,
                            out o[r], out o[rows + r], out o[2L * rows + r], out o[3L * rows + r]);
                    }
                }
                // Two tokens per pass (a speculative-verify block): DotQ8_0_Q8_0_2In_Avx2 is bit-identical to the single dot.
                if (Avx2.IsSupported && Fma.IsSupported)
                    for (; t + 2 <= tokens; t += 2)
                    {
                        byte* s0 = At(scratch, stride, pick, t), s1 = At(scratch, stride, pick, t + 1);
                        float* o = output + (long)t * rows;
                        for (int r = r0; r < r1; r++)
                            SimdKernels.DotQ8_0_Q8_0_2In_Avx2(weights + (long)r * bpr, s0, s1, cols / 32, out o[r], out o[rows + r]);
                    }
                for (; t < tokens; t++)
                {
                    byte* s = At(scratch, stride, pick, t);
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                        o[r] = SimdKernels.DotQ8_0_Q8_0(weights + (long)r * bpr, s, cols);
                }
                break;
            }
            case DType.Q4_K:
            {
                int bpr = (cols / 256) * 144;
                int stride = SimdKernels.Q8KSScratchBytes(cols);
                int t = 0;
                bool oddLastZeroFix = q4ParallelBranch && (rows & 1) == 1;
                // Eight, then four tokens per pass over a row: DotQ4K_Q8KS_8In/_4In are bit-identical to DotQ4K_Q8KS for
                // every token (the unit tests pin it), and so is DotQ4K_Q8KS_2Row, which MatVecQ4K uses on row pairs.
                for (; t + 8 <= tokens; t += 8)
                {
                    byte* s0 = At(scratch, stride, pick, t), s1 = At(scratch, stride, pick, t + 1), s2 = At(scratch, stride, pick, t + 2), s3 = At(scratch, stride, pick, t + 3);
                    byte* s4 = At(scratch, stride, pick, t + 4), s5 = At(scratch, stride, pick, t + 5), s6 = At(scratch, stride, pick, t + 6), s7 = At(scratch, stride, pick, t + 7);
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                    {
                        SimdKernels.DotQ4K_Q8KS_8In(weights + (long)r * bpr,
                            s0, s1, s2, s3, s4, s5, s6, s7, cols,
                            out float v0, out float v1, out float v2, out float v3, out float v4, out float v5, out float v6, out float v7);
                        if (oddLastZeroFix && r == rows - 1)
                        {
                            v0 += 0f; v1 += 0f; v2 += 0f; v3 += 0f; v4 += 0f; v5 += 0f; v6 += 0f; v7 += 0f;
                        }
                        o[r] = v0; o[rows + r] = v1; o[2L * rows + r] = v2; o[3L * rows + r] = v3;
                        o[4L * rows + r] = v4; o[5L * rows + r] = v5; o[6L * rows + r] = v6; o[7L * rows + r] = v7;
                    }
                }
                for (; t + 4 <= tokens; t += 4)
                {
                    byte* s0 = At(scratch, stride, pick, t), s1 = At(scratch, stride, pick, t + 1), s2 = At(scratch, stride, pick, t + 2), s3 = At(scratch, stride, pick, t + 3);
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                    {
                        SimdKernels.DotQ4K_Q8KS_4In(weights + (long)r * bpr, s0, s1, s2, s3, cols,
                            out float v0, out float v1, out float v2, out float v3);
                        if (q4ParallelBranch && (rows & 1) == 1 && r == rows - 1)
                        {
                            v0 += 0f; v1 += 0f; v2 += 0f; v3 += 0f;
                        }
                        o[r] = v0; o[rows + r] = v1; o[2L * rows + r] = v2; o[3L * rows + r] = v3;
                    }
                }
                // Two tokens per pass: DotQ4K_Q8KS_2In is bit-identical to DotQ4K_Q8KS per token (same -0 fix as above).
                for (; t + 2 <= tokens; t += 2)
                {
                    byte* s0 = At(scratch, stride, pick, t), s1 = At(scratch, stride, pick, t + 1);
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                    {
                        SimdKernels.DotQ4K_Q8KS_2In(weights + (long)r * bpr, s0, s1, cols, out float v0, out float v1);
                        if (q4ParallelBranch && (rows & 1) == 1 && r == rows - 1)
                        {
                            v0 += 0f; v1 += 0f;
                        }
                        o[r] = v0; o[rows + r] = v1;
                    }
                }
                for (; t < tokens; t++)
                {
                    byte* s = At(scratch, stride, pick, t);
                    float* o = output + (long)t * rows;
                    // r0 is a multiple of RowBlock, so pairs start on even rows as in MatVecQ4K.
                    for (int r = r0; r < r1; r += 2)
                    {
                        if (r + 1 < rows)
                        {
                            SimdKernels.DotQ4K_Q8KS_2Row(weights + (long)r * bpr, weights + (long)(r + 1) * bpr,
                                s, cols, out float o0, out float o1);
                            o[r] = o0;
                            o[r + 1] = o1;
                        }
                        else
                        {
                            float v = SimdKernels.DotQ4K_Q8KS(weights + (long)r * bpr, s, cols);
                            o[r] = q4ParallelBranch ? v + 0f : v;
                        }
                    }
                }
                break;
            }
            case DType.Q6_K:
            {
                // MatVecQ6K: QuantizeRowToQ8K once, then DotQ6K_Q8K per row (no row pairing, no bias).
                int bpr = (cols / 256) * 210;
                int stride = SimdKernels.Q8KScratchBytes(cols);
                int t = 0;
                for (; t + 8 <= tokens; t += 8)
                {
                    byte* s0 = At(scratch, stride, pick, t), s1 = At(scratch, stride, pick, t + 1), s2 = At(scratch, stride, pick, t + 2), s3 = At(scratch, stride, pick, t + 3);
                    byte* s4 = At(scratch, stride, pick, t + 4), s5 = At(scratch, stride, pick, t + 5), s6 = At(scratch, stride, pick, t + 6), s7 = At(scratch, stride, pick, t + 7);
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                    {
                        SimdKernels.DotQ6K_Q8K_8In(weights + (long)r * bpr,
                            s0, s1, s2, s3, s4, s5, s6, s7, cols,
                            out o[r], out o[rows + r], out o[2L * rows + r], out o[3L * rows + r],
                            out o[4L * rows + r], out o[5L * rows + r], out o[6L * rows + r], out o[7L * rows + r]);
                    }
                }
                for (; t + 4 <= tokens; t += 4)
                {
                    byte* s0 = At(scratch, stride, pick, t), s1 = At(scratch, stride, pick, t + 1), s2 = At(scratch, stride, pick, t + 2), s3 = At(scratch, stride, pick, t + 3);
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                    {
                        SimdKernels.DotQ6K_Q8K_4In(weights + (long)r * bpr, s0, s1, s2, s3, cols,
                            out o[r], out o[rows + r], out o[2L * rows + r], out o[3L * rows + r]);
                    }
                }
                // Two tokens per pass: DotQ6K_Q8K_2In is bit-identical to DotQ6K_Q8K per token.
                for (; t + 2 <= tokens; t += 2)
                {
                    byte* s0 = At(scratch, stride, pick, t), s1 = At(scratch, stride, pick, t + 1);
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                        SimdKernels.DotQ6K_Q8K_2In(weights + (long)r * bpr, s0, s1, cols, out o[r], out o[rows + r]);
                }
                for (; t < tokens; t++)
                {
                    byte* s = At(scratch, stride, pick, t);
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                        o[r] = SimdKernels.DotQ6K_Q8K(weights + (long)r * bpr, s, cols);
                }
                break;
            }
            case DType.BFloat16:
            {
                for (int t = 0; t < tokens; t++)
                {
                    float* x = input + (long)(pick == null ? t : pick[t]) * cols;
                    float* o = output + (long)t * rows;
                    for (int r = r0; r < r1; r++)
                        o[r] = SimdKernels.DotBF16((ushort*)(weights + (long)r * cols * 2), x, cols);
                }
                break;
            }
            default:
                throw new ArgumentOutOfRangeException(nameof(dtype), dtype, "Not a blocked dtype.");
        }
    }
}
