// OpenBLAS: never use it. It must not be loaded, run, measured or enabled in OpenTail.Stingray (owner directive 2026-11-25; see CLAUDE.md). The opt-in gate in BlasInterop.cs stays as a guard.

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// AVX2-optimized compute kernels with fused dequantization and multi-threading.
/// All methods expect properly sized, non-null inputs. No bounds checking.
/// </summary>
public static unsafe class SimdKernels
{
    private const int MinRowsForParallel = 64;
    private static readonly ParallelOptions s_parallelOpts = new()
    {
        MaxDegreeOfParallelism = ResolveCpuThreads()
    };

    /// <summary>The one thread limit (<see cref="CpuThreads"/>) as options. <see cref="LimitedParallel"/> applies it to every plain loop.</summary>
    internal static ParallelOptions ParallelOpts => s_parallelOpts;

    /// <summary>
    /// When true, the kernels' row-parallel loops (<see cref="KernelFor"/>) run on the persistent
    /// spin-then-park <see cref="SpinParkWorkerPool"/> instead of <see cref="Parallel.For(int,int,ParallelOptions,Action{int})"/>.
    /// <c>STINGRAY_CPU_POOL=spin</c> at process start; settable for tests and A/B runs. Only the
    /// scheduling changes: every block computes exactly what it did, so outputs are bit-identical
    /// either way. Experiment from docs/2-coverage/2026-10-02-tensorsharp-takeaways-plan.md §1.
    /// </summary>
    public static bool SpinPoolEnabled { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_CPU_POOL") == "spin";

    /// <summary>False with <c>STINGRAY_CPU_POOL=off</c>: <see cref="ForWriting"/> then changes nothing. Settable for tests and A/B runs.</summary>
    public static bool PoolForWriting { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_CPU_POOL") != "off";

    private const int AloneForMs = 1000;
    [ThreadStatic] private static bool t_inWriting, t_writing;   // inside ForWriting; and with the pool to itself when it began
    private static int s_writers;                                // threads inside ForWriting
    private static long s_sharedUntil;                           // Environment.TickCount64

    /// <summary>True where plain loops go to the pool too: inside <see cref="ForWriting"/>, and inside a job of the pool, where they run on the thread they are on.</summary>
    internal static bool LoopsOnPool => (t_writing && Volatile.Read(ref s_writers) == 1) || SpinParkWorkerPool.InJob;

    /// <summary>
    /// Until it is disposed, every loop that this thread starts runs on the pool. For the steps that write a word or two, which start and end a few hundred loops of some ten microseconds each;
    /// not for reading a prompt, whose long loops are faster on all logical processors. What is computed does not change.
    /// While two models write at the same time, and for a second after, neither uses the pool: there is one, and its waiting threads would take the processors from the other model.
    /// </summary>
    /// <param name="when">False opens a scope that changes nothing.</param>
    public static WritingScope ForWriting(bool when = true) => new(when && PoolForWriting);

    /// <summary>See <see cref="ForWriting"/>.</summary>
    public readonly ref struct WritingScope
    {
        private readonly bool _entered;

        internal WritingScope(bool on)
        {
            _entered = on && !t_inWriting;
            if (!_entered) return;
            t_inWriting = true;
            long now = Environment.TickCount64;
            if (Interlocked.Increment(ref s_writers) > 1) Volatile.Write(ref s_sharedUntil, now + AloneForMs);
            t_writing = now >= Volatile.Read(ref s_sharedUntil);
        }

        public void Dispose()
        {
            if (!_entered) return;
            t_inWriting = t_writing = false;
            Interlocked.Decrement(ref s_writers);
        }
    }

    private static SpinParkWorkerPool? s_spinPool;
    private static readonly object s_spinPoolLock = new();

    /// <summary>The spin pool, created on first use at the then-current <see cref="CpuThreads"/>
    /// width (recreated if that width has changed since), but at most one thread per physical core: spinning
    /// siblings take each other's time (Q8_0 products at 35 GB/s with 8 threads, 8 GB/s with 16, 2026-12-25).</summary>
    private static SpinParkWorkerPool SpinPool
    {
        get
        {
            int width = Math.Min(CpuThreads, CpuTopology.PhysicalCores);
            var p = Volatile.Read(ref s_spinPool);
            if (p != null && p.ThreadCount == width) return p;
            lock (s_spinPoolLock)
            {
                p = s_spinPool;
                if (p == null || p.ThreadCount != width)
                {
                    var old = p;
                    p = new SpinParkWorkerPool(width);
                    Volatile.Write(ref s_spinPool, p);
                    old?.Dispose();
                }
                return p;
            }
        }
    }

    /// <summary>Blocks per pool thread for <see cref="KernelFor"/> on the spin pool
    /// (<c>STINGRAY_CPU_POOL_BLOCKS</c>, default 4; 0 = one block per index).</summary>
    internal static int SpinPoolBlocksPerThread =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_CPU_POOL_BLOCKS"), out int bpt) && bpt >= 0 ? bpt : 4;

    /// <summary>Times <see cref="KernelFor"/> dispatched to the spin pool (dispatch proof for A/B runs).</summary>
    public static long SpinPoolDispatches;

    /// <summary>Times the spin pool was busy with another thread's job and <see cref="KernelFor"/> fell
    /// back to <see cref="Parallel.For(int,int,ParallelOptions,Action{int})"/>.</summary>
    public static long SpinPoolBusyFallbacks;

    /// <summary>
    /// Row-parallel loop over [<paramref name="fromInclusive"/>, <paramref name="toExclusive"/>) for the
    /// kernels: <see cref="Parallel.For(int,int,ParallelOptions,Action{int})"/> capped at
    /// <see cref="CpuThreads"/>, or the spin pool when <see cref="SpinPoolEnabled"/>.
    /// </summary>
    internal static void KernelFor(int fromInclusive, int toExclusive, Action<int> body)
    {
        if (SpinPoolEnabled || LoopsOnPool)
        {
            int n = toExclusive - fromInclusive;
            if (n <= 0) return; // Parallel.For treats an empty range as a no-op
            Interlocked.Increment(ref SpinPoolDispatches);
            var pool = SpinPool;
            // Coarse blocks (~4 per thread), as TensorSharp's kernels hand its pool: one block per
            // index costs an interlocked claim on a shared counter per row pair.
            int blocks = SpinPoolBlocksPerThread == 0 ? n : Math.Min(n, Math.Max(1, pool.ThreadCount * SpinPoolBlocksPerThread));
            int chunk = (n + blocks - 1) / blocks;
            blocks = (n + chunk - 1) / chunk;
            int from = fromInclusive;
            // A second thread's matvec while the pool is busy (concurrent requests) takes the
            // ThreadPool instead of running serialized on its own thread.
            if (!pool.TryFor(blocks, b =>
                {
                    int start = from + b * chunk, end = Math.Min(toExclusive, start + chunk);
                    for (int i = start; i < end; i++) body(i);
                }))
            {
                Interlocked.Increment(ref SpinPoolBusyFallbacks);
                Parallel.For(fromInclusive, toExclusive, s_parallelOpts, body);
            }
        }
        else
        {
            Parallel.For(fromInclusive, toExclusive, s_parallelOpts, body);
        }
    }

    /// <summary>
    /// <see cref="KernelFor"/> for the row blocks of a product: where there are few of them for each thread, the threads take them in turn. More of them, up to the
    /// thousands of a mixture of experts, stay with <see cref="Parallel.For(int,int,ParallelOptions,Action{int})"/>, whose runs of neighbours keep a thread on one matrix.
    /// Medians of two runs with Q8_0 and 512 tokens: 260 rows 16 and 12% faster in turn, 2,048 rows 3 and 16%, 12,288 rows 6% slower; Qwen4's experts took 36% longer.
    /// </summary>
    internal static void KernelPieces(int count, Action<int> body)
    {
        if (SpinPoolEnabled || LoopsOnPool || count > 8 * CpuThreads) KernelFor(0, count, body);
        else TakeTurns(count, body);
    }

    /// <summary>
    /// Runs <paramref name="body"/> for 0 up to <paramref name="count"/> on at most <see cref="CpuThreads"/> threads; each thread takes the next number that is left when it is
    /// done with one. For few, large pieces of work: <see cref="Parallel.For(int,int,Action{int})"/> hands out ever longer runs of numbers, so that some threads
    /// still have several pieces to do when the others have none.
    /// </summary>
    internal static void TakeTurns(int count, Action<int> body) => TakeTurns(count, static () => 0, (i, _) => body(i), static _ => { });

    /// <summary>The same, with something each thread makes before its first piece and gives back after its last, such as a buffer.</summary>
    internal static void TakeTurns<T>(int count, Func<T> begin, Action<int, T> body, Action<T> end)
    {
        int next = 0;
        Parallel.For(0, Math.Min(count, CpuThreads), _ =>
        {
            int i = Interlocked.Increment(ref next) - 1;
            if (i >= count) return;
            T own = begin();
            for (; i < count; i = Interlocked.Increment(ref next) - 1) body(i, own);
            end(own);
        });
    }

    /// <summary>
    /// <see cref="KernelFor"/> for decode-path loops outside this class (MoE decode sweeps, hybrid
    /// decode MoE) and attention heads: a plain loop when the spin pool is off, on the pool when it is on
    /// (a spinning pool next to ThreadPool work starves that work, so per-token loops share one scheduler).
    /// Prefill/batched loops deliberately stay on <see cref="Parallel.For(int,int,ParallelOptions,Action{int})"/>:
    /// measured 2026-10-02, the pool loses there (it starves OpenBLAS's threads and runs nested loops inline).
    /// </summary>
    public static void ParallelForCapped(int fromInclusive, int toExclusive, Action<int> body) =>
        KernelFor(fromInclusive, toExclusive, body);

    /// <summary>
    /// Most threads that any loop on the processor uses: all logical processors, unless <c>STINGRAY_CPU_THREADS</c>, <c>--threads</c> or the server's option says otherwise
    /// (the last two set it here, before a model is loaded). A smaller number helps when another heavy program shares the PC.
    /// </summary>
    /// <remarks>
    /// Measured on 2026-12-25 (Ryzen 7 5700G, 8 cores with 16 threads): with 16 threads instead of 8, prompts are read 1.4 to 1.5 times as fast (Qwen4 35B, Qwen3 4B, SmolLM2 1.7B) and
    /// writing is level. In October 8 had been as fast; the kernels for prompts have changed much since.
    /// </remarks>
    public static int CpuThreads
    {
        get => s_parallelOpts.MaxDegreeOfParallelism;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);
            s_parallelOpts.MaxDegreeOfParallelism = value;
        }
    }

    private static int ResolveCpuThreads() =>
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_CPU_THREADS"), out int threads) && threads > 0 ? threads : Environment.ProcessorCount;

    // ================================================================
    //  Batched GEMM (for prefill)
    // ================================================================

    // Reusable dequant buffer for GEMM (one weight matrix at a time)
    [ThreadStatic] private static nint t_dequantBuf;
    [ThreadStatic] private static int t_dequantBufSize;

    private static bool s_blasLogged;

    /// <summary>
    /// Minimum batch size to engage OpenBLAS SGEMM in MatMulBatched.
    /// Below this threshold, sequential fused MatVec (dequant in registers) is used.
    /// Default 16 is the empirical crossover where SGEMM amortizes F32 dequantization cost
    /// over the per-token compute (measured on Ryzen 9 7900X with Q4_K_M 8192×2048 weights).
    /// Override via STINGRAY_MIN_BATCH_BLAS environment variable.
    /// </summary>
    public static int MinBatchForBlas { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_MIN_BATCH_BLAS"), out var v) && v >= 1
            ? v
            : 16;

    /// <summary>
    /// Batched matrix multiply: output[batchSize, rows] = input[batchSize, cols] × W[rows, cols]^T
    /// Uses OpenBLAS sgemm when available (dequant weights to F32 temp buffer, then GEMM).
    /// Falls back to sequential MatVec per batch element.
    /// </summary>
    /// <param name="allowQ8">
    /// Whether this call may take the int8 activation-quantized path (subject to
    /// <see cref="Q8PrefillEnabled"/>). <b>Defaults to false, and that default is load-bearing.</b>
    ///
    /// <para>The rows of a batch mean different things at different call sites. In <i>prefill</i>
    /// they are positions within one prompt, so quantizing them together is sound: the whole
    /// prompt takes one consistent path. In <i>batched decode</i> (multi-user
    /// <c>BatchForwardMulti</c>, speculative <c>BatchVerify</c>) each row is an independent
    /// sequence, and single-sequence decode goes through <see cref="MatVec"/> in F32 — so taking
    /// the int8 path here would make a user's logits depend on who else happened to be batched
    /// alongside them, and would break spec-decode's bit-exact verify guarantee.</para>
    ///
    /// <para>Batch size cannot distinguish those cases (a 5-user decode batch and a 5-token
    /// prefill chunk are both "5"), so the caller states its intent instead. Defaulting to false
    /// means a call site that is never audited stays on the safe F32 path.</para>
    /// </param>
    /// <param name="allowBlas">
    /// Whether this call may take the OpenBLAS SGEMM path once <c>batchSize &gt;= MinBatchForBlas</c>.
    /// <b>Defaults to true.</b> A packed batch whose rows span MULTIPLE INDEPENDENT prompts (not
    /// positions within one prompt -- see <see cref="Engine.ForwardPass.PrefillPackedMulti"/>) must
    /// pass <c>false</c>: BLAS SGEMM's summation order is not bit-identical to the dot-product/
    /// tiered fallback, so whether a session's own prefill takes BLAS would otherwise depend on how
    /// many OTHER, unrelated sessions happened to be packed alongside it in the same call --
    /// producing output that is silently sensitive to unrelated concurrent traffic (found via a
    /// real-model concurrency stress test, docs/031-concurrent-decode-batch-tier-divergence-bug.md).
    /// </param>
    /// <param name="floatActivations">
    /// Keep activations in F32 on the per-token MatVec paths (Q2_K, Q3_K, Q4_K, Q6_K and Q8_0 otherwise
    /// quantize each input row to int8, exactly like single-token decode). Separate from <paramref name="allowQ8"/> on
    /// purpose: batched LLM decode passes <c>allowQ8: false</c> (no Q8 prefill GEMM tier) but must
    /// stay bit-identical to single-token <see cref="MatVec"/> — 8195547 conflated the two and
    /// broke that. Diffusion callers that need F32-exact linears (SD3.5) set this instead.
    /// </param>
    public static void MatMulBatched(float* output, byte* weights, float* input,
        int batchSize, int rows, int cols, DType dtype, bool allowQ8 = false, bool allowBlas = true,
        bool floatActivations = false)
    {
        // OpenBLAS is opt-in only (STINGRAY_USE_OPENBLAS=1) -- measured materially worse than the
        // sequential/MicroGemm fallback more often than not, so it is never auto-loaded even when
        // libopenblas.dll is sitting on disk (owner directive, 2026-11-07; see BlasInterop.cs).
        if (!s_blasLogged)
        {
            Console.Error.WriteLine($"[OpenTail.Stingray] OpenBLAS: {(BlasInterop.IsAvailable ? "LOADED" : "not found (fallback to sequential)")}");
            s_blasLogged = true;
        }
        // For small batches, fused MatVec is faster (no dequant overhead)
        // BLAS only wins when N is large enough to amortize F32 dequantization

        // Checked BEFORE the BLAS availability gate below, not after: MicroGemm and the Q8
        // activation-quantized path (measured +47% over the old baseline, see Q8PrefillEnabled)
        // are faster than OpenBLAS's dequant-to-F32-then-sgemm route for the dtypes they support
        // (Q6_K's ffn_down/attn_v tensors on a Q4_K_M model, e.g.), and "BLAS happens to be
        // available" is not evidence it is faster for a given call. Previously these were only
        // tried once BLAS was ruled out, so merely having libopenblas.dll on disk silently routed
        // every large-enough batch straight to the slower BLAS path -- the same class of bug fixed
        // in ForwardPass.MatMulBatchedCached for the Q4_K repacked-x8 path (see its comment and
        // docs/done/cpu-performance-baseline.md). Only actually falls through to BLAS when these
        // decline (wrong dtype, disabled, or batch below MinBatchForQ8Prefill).
        if (MicroGemmConfig.IsEnabled && dtype == DType.Q4_K &&
            MicroGemmQ4K.TryMatMulQ4K(output, input, (byte*)weights, batchSize, rows, cols))
            return;

        if (allowQ8 && Q8PrefillEnabled && batchSize >= MinBatchForQ8Prefill &&
            TryMatMulBatchedQ8(output, weights, input, batchSize, rows, cols, dtype))
            return;

        {
            // Sequential fused MatVec (dequant in registers, no temp buffer). Tried
            // UNCONDITIONALLY here, before ever checking BLAS availability -- not gated behind
            // "BLAS unavailable" the way it used to be. That gate was the exact bug this method
            // opened with: allowQ8=false callers (batched DECODE -- BatchForwardMulti,
            // speculative verify) used to skip straight past this whole tiered/fused block to
            // OpenBLAS whenever BLAS was available and batchSize >= MinBatchForBlas, even though
            // this is the path measured (below) to fix batched-decode throughput, and BLAS is
            // measured (docs/done/openblas-elimination-findings-2026-08-20.md) to never win a
            // single case tested against the kernels in this file. `allowBlas`/`MinBatchForBlas`
            // are kept as parameters/fields for anyone re-measuring this later, but nothing here
            // should special-case "route around this block toward BLAS" again without new
            // evidence -- see that doc before reintroducing any such gate.
            //
            // MEASURED DEAD END: a weight-stationary variant of this loop (rows outermost,
            // tokens tiled 32-inner, so each weight row is fetched once and reused across the
            // tile) is ~4x SLOWER, not faster: 32.5 -> 8.4 t/s on a 903-token prefill of
            // SmolLM2-1.7B-Q4_K_M. The reasoning that prefill is weight-bandwidth-bound is
            // right, but tiling is the wrong lever: this loop keeps the single activation
            // vector pinned in L1 and walks weights as one long sequential stream that the
            // hardware prefetcher hides almost entirely, whereas tiling swaps that for a
            // ~256 KB activation working set re-read once per row. The lost input locality
            // costs more than the saved weight traffic. Fixing prefill needs a data-layout
            // change (repacked/SoA weights, or activations quantised to int8 once up front so
            // several tokens share one weight read), not a loop reorder.
            // MatMulBatchedEquivalenceTests pins the output contract for any such attempt.
            //
            // docs/cpu-prefill-plan.md §6 step 3: the int8 (_4In) dots below ARE that
            // data-layout change -- weight reuse happens at register level inside one kernel
            // call, not via a re-ordered loop, so the failure mode above doesn't apply to it.
            // MicroGemm and Q8Prefill are tried above, before this gate, now -- see this method's
            // opening comment.

            // fp32 multi-input tiering (session runtime plan §3.4.6). One weight row read, dotted
            // against 4 (then 2, then 1) activation vectors -- the SAME amortisation the int8 path
            // above gets, but in fp32 and therefore with no numerics question at all.
            //
            // Why this matters: without it, batched DECODE (which passes allowQ8: false, and must
            // -- see the parameter doc) degrades to N sequential MatVec calls with zero weight
            // reuse. Measured on the session harness: 1, 2 and 4 concurrent sessions aggregate
            // 27.1 / 27.7 / 29.6 tok/s. Flat. BatchForwardMulti's claim to "amortize weight reads
            // N x across concurrent users" was simply not happening.
            //
            // MatVec4In/MatVec2In are bit-identical per output slot to single MatVec calls --
            // asserted by SimdKernelsQ8KSTests.MatVec4In_BitwiseMatchesSingleMatVec across
            // Q4_K/Q5_K/Q6_K/F32/Q8_0 including the Parallel.For path, under exactly the contract
            // this needs: "a token's logits must not depend on whether it shared a weight read
            // with one other token ... or three". That contract was established for MTP draft
            // tokens (issue #209); concurrent users need the identical guarantee.
            //
            // Default ON — see BatchedMatVecTierEnabled below for the measurement that promoted it.
            // (This comment used to say "Default OFF until measured end to end", which stayed after
            // the flag was flipped and cost a later investigation an iteration chasing a switch that
            // was already on.)
            //
            // Do not expect this to amortise weight reads N x, and do not reach for it to speed up
            // batched decode or speculative verify. Measured on Qwen3-8B Q4_K_M, best-of-5 over
            // 1.35 GiB of real tensors: MatVec2In gains 1.06x and MatVec4In 1.11x over separate
            // calls. Fitting T(n) = M + n*C gives M = 7 ms, C = 45 ms — the kernel is ~87% dequant/
            // dot COMPUTE and only ~13% weight streaming, and that 13% is the entire ceiling for any
            // scheme that reuses a weight read. The model predicted T(2) = 97 ms against an actual
            // 98 ms, so this is a validated bound rather than a single observation. Making batched
            // decode faster requires a cheaper dot (e.g. VNNI), not better data movement.
            if (dtype == DType.Float32 && batchSize > 1)
            {
                MatMulBatchedF32(output, (float*)weights, input, batchSize, rows, cols);
                return;
            }

            if (floatActivations && dtype is (DType.Q2_K or DType.Q3_K or DType.Q6_K or DType.Q8_0))
            {
                MatMulFloatInputs(output, weights, input, batchSize, rows, cols, dtype);
                return;
            }

            if (BatchedMatVecTierEnabled)
            {
                Interlocked.Increment(ref BatchedMatVecTierCalls);
                int t = 0;
                for (; t + 4 <= batchSize; t += 4)
                    MatVec4In(output + (long)t * rows, output + (long)(t + 1) * rows,
                              output + (long)(t + 2) * rows, output + (long)(t + 3) * rows,
                              weights,
                              input + (long)t * cols, input + (long)(t + 1) * cols,
                              input + (long)(t + 2) * cols, input + (long)(t + 3) * cols,
                              rows, cols, dtype, !floatActivations);
                for (; t + 2 <= batchSize; t += 2)
                    MatVec2In(output + (long)t * rows, output + (long)(t + 1) * rows,
                              weights,
                              input + (long)t * cols, input + (long)(t + 1) * cols,
                              rows, cols, dtype, !floatActivations);
                for (; t < batchSize; t++)
                    MatVec(output + (long)t * rows, weights, input + (long)t * cols, rows, cols, dtype, !floatActivations);
                return;
            }

            for (int n = 0; n < batchSize; n++)
                MatVec(output + (long)n * rows, weights, input + (long)n * cols, rows, cols, dtype, !floatActivations);
            return;
        }

        // --- Everything below this line is OpenBLAS. It is UNREACHABLE under any shipped
        // default configuration: the block above always returns first (BatchedMatVecTierEnabled
        // or the plain MatVec loop, both unconditional, neither can decline). That is
        // intentional, not a bug to "fix" by moving BLAS earlier or by gating the block above
        // again -- see docs/done/openblas-elimination-findings-2026-08-20.md for the measurements
        // (every shape/dtype/batch-size tested, OpenBLAS lost) and the pain of re-discovering
        // this after two separate ordering regressions shipped it back to the front of the race.
        // Kept in source, genuinely last-resort, for anyone who wants to re-measure on different
        // hardware or an untested shape -- not deleted, per explicit instruction. If you are
        // tempted to route a call here ahead of the block above: don't, without new measurements
        // to justify it, written up the same way.

#pragma warning disable CS0162 // unreachable -- see the comment above this line
        // OpenBLAS GEMM path for large batches: dequant weights to F32, then sgemm
        if (dtype != DType.Float32)
        {
            int weightElements = rows * cols;

            // Ensure thread-local dequant buffer is large enough
            if (t_dequantBufSize < weightElements)
            {
                if (t_dequantBuf != 0) NativeMemory.Free((void*)t_dequantBuf);
                t_dequantBuf = (nint)NativeMemory.AllocZeroed((nuint)(weightElements * sizeof(float)));
                t_dequantBufSize = weightElements;
            }
            var wf32 = (float*)t_dequantBuf;

            // Dequantize full weight matrix to F32
            long totalBytes = DTypeInfo.ByteSize(weightElements, dtype);
            Dequantize.ToFloat32(
                new ReadOnlySpan<byte>(weights, (int)totalBytes),
                new Span<float>(wf32, weightElements),
                dtype, weightElements);

            // sgemm: C[M,N] = A[M,K] * B[K,N]
            // We want: output[batchSize, rows] = input[batchSize, cols] * W[rows, cols]^T
            // In row-major: C = input * W^T
            // sgemm(RowMajor, NoTrans, Trans, M=batchSize, N=rows, K=cols,
            //        alpha=1, A=input, lda=cols, B=W, ldb=cols, beta=0, C=output, ldc=rows)
            if (MicroGemmConfig.IsEnabled && MicroGemmKernel.TryMatMulF32(input, wf32, output, batchSize, cols, rows))
                return;

            BlasInterop.Sgemm(
                BlasInterop.RowMajor, BlasInterop.NoTrans, BlasInterop.Trans,
                batchSize, rows, cols,
                1.0f, input, cols,
                wf32, cols,
                0.0f, output, rows);
            return;
        }

        // F32 weights with BLAS
        if (BlasInterop.IsAvailable && dtype == DType.Float32)
        {
            if (MicroGemmConfig.IsEnabled && MicroGemmKernel.TryMatMulF32(input, (float*)weights, output, batchSize, cols, rows))
                return;

            BlasInterop.Sgemm(
                BlasInterop.RowMajor, BlasInterop.NoTrans, BlasInterop.Trans,
                batchSize, rows, cols,
                1.0f, input, cols,
                (float*)weights, cols,
                0.0f, output, rows);
            return;
        }
#pragma warning restore CS0162

    }

    /// <summary>Whether OpenBLAS was found, i.e. whether the SGEMM batched-prefill path is live.
    /// Opt-in only (STINGRAY_USE_OPENBLAS=1) -- measured materially worse than the fallback on
    /// every shape/dtype/batch-size tested (docs/done/openblas-elimination-findings-2026-08-20.md).</summary>
    public static bool BlasAvailable => BlasInterop.IsAvailable;

    /// <summary>
    /// How many times the tiered fallback actually executed. Exists because a performance result
    /// — positive or negative — is only meaningful if the changed code ran. Without it "no effect"
    /// and "never invoked" are indistinguishable, and the second masquerading as the first is how
    /// a real optimisation gets wrongly abandoned. It earned its keep immediately: the first A/B
    /// of this switch was run against a stale binary and looked like a clean null result.
    /// </summary>
    public static long BatchedMatVecTierCalls;

    /// <summary>
    /// Whether <see cref="MatMulBatched"/>'s non-BLAS fallback consumes the batch in quads/pairs
    /// via <see cref="MatVec4In"/>/<see cref="MatVec2In"/> instead of N sequential
    /// <see cref="MatVec"/> calls. Bit-identical either way; this is purely a weight-reuse switch.
    /// <c>STINGRAY_BATCHED_MATVEC_TIER=0</c> disables it.
    /// <para>Default ON as of the measurement in the session runtime plan §3.4.9: 4-way concurrent
    /// decode 28.90 -> 30.28 tok/s aggregate, 4 interleaved samples per arm with NO overlap between
    /// the arms' ranges. Small — and deliberately NOT described as amortising weight reads "N x",
    /// because it demonstrably does not. Single-session decode is unchanged, as expected: a batch
    /// of 1 takes the single-MatVec remainder.</para>
    /// </summary>
    public static bool BatchedMatVecTierEnabled { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_BATCHED_MATVEC_TIER") != "0";

    /// <summary>
    /// Whether the int8 (Q8_KS) batched-prefill path in <see cref="MatMulBatched"/> is live.
    ///
    /// <para><b>Default on (owner decision 2026-11-26).</b> This is the exact row-major int8 path: every
    /// token's activations are quantised to Q8_KS exactly as the per-token decode matvec quantises them,
    /// and the <c>_8In</c>/<c>_4In</c> kernels reproduce the decode dot bit for bit (pinned by
    /// <c>MatMulBatchedQ8EquivalenceTests</c>). A weight row is read once per 8 or 4 tokens instead of once
    /// per token. Measured 2026-11-26 on SmolLM2-1.7B Q4_K_M, 516-token prompt: prefill 88.7 -&gt; 122 t/s
    /// (median of interleaved rounds) with identical greedy text on two prompts. See
    /// PerformanceLeague.md (repo root), section "CPU prefill kernel arms".</para>
    ///
    /// <para>Opt out with <c>STINGRAY_CPU_PREFILL_Q8=0</c> to run the per-token MatVec tier for every batch.</para>
    ///
    /// <para><b>Not on this path, opt-in only:</b> the repacked Q4_K x8 GEMM and the Q6_K group GEMM, enabled
    /// by <see cref="Q8PrefillFastGemm"/>. The repacked GEMM quantises activations per 256 values
    /// (llama.cpp's Q8_K, the coarser format the 2026-10-02 numerics note rejected) and changes greedy text;
    /// the Q6_K GEMM differs from decode in float summation order and also changed greedy text.</para>
    ///
    /// <para>Routed MoE experts are NOT covered by this gate: they also need <c>STINGRAY_MOE_PREFILL_Q8=1</c>
    /// (default off; docs/done/13-granite4-h-small-moe-ppl-parity-plan.md). All-control-token prompts still
    /// use the sequential F32 path (ForwardPass detects that input).</para>
    ///
    /// <para><b>History.</b> The default was off from 2026-11-18 (commit 7bfcebcf, ADR-0003) because the
    /// batched path of that time was not bit-identical to decode. The perplexity figures recorded in older
    /// notes (SmolLM2-1.7B 6.9437 -&gt; 6.9891; Granite-4-H-Small 26.42 vs 26.55 vs llama.cpp 26.11) were taken on
    /// that batched form, before the exact row-major split; they are history and should be re-measured for
    /// the current default before being cited.</para>
    /// </summary>
    public static bool Q8PrefillEnabled { get; set; } =
        ResolveQ8PrefillDefault(Environment.GetEnvironmentVariable("STINGRAY_CPU_PREFILL_Q8"));

    /// <summary>
    /// Opt-in (<c>STINGRAY_CPU_PREFILL_FAST_GEMM=1</c>): route Q4_K through the repacked x8 GEMM and Q6_K
    /// through the group GEMM when <see cref="Q8PrefillEnabled"/> is on. Faster (about 1.5x to 2.5x on the
    /// measured shapes) but NOT bit-identical to decode; see the note on <see cref="Q8PrefillEnabled"/>.
    /// </summary>
    public static bool Q8PrefillFastGemm { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_CPU_PREFILL_FAST_GEMM") == "1";

    /// <summary>
    /// Opt-in (<c>STINGRAY_CPU_PREFILL_FLOAT=1</c>): dense chat models and Qwen4 read prompts with weights unpacked to float a block at a
    /// time and inputs left in float. Not bit-identical to decode. Where <see cref="Q8PrefillFastGemm"/> also covers a format, that
    /// one is used. Embedding and reranking models always read this way.
    /// </summary>
    public static bool FloatPrefillEnabled { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_CPU_PREFILL_FLOAT") == "1";

    /// <summary>Anything but an explicit <c>0</c> turns the exact int8 prefill on.</summary>
    internal static bool ResolveQ8PrefillDefault(string? setting) => setting != "0";

    /// <summary>
    /// Experiment (2026-10-03, TensorSharp ManagedQuantGemm idea): run the dense CPU decode's
    /// projections through the SAME batched GEMM that prefill uses (<c>ForwardPass.MatMulBatchedCached</c>
    /// at N = 1), so a token's result is independent of whether it was decoded, prefilled, chunked or
    /// verified in a batch. Changes decode numerics (ggml Q8_K activations instead of Q8_KS), so it is
    /// opt-in (<c>STINGRAY_CPU_DECODE_VIA_GEMM=1</c>) until measured and decided. Needs
    /// <see cref="Q8PrefillEnabled"/>. Settable for tests and A/B runs.
    /// </summary>
    public static bool DecodeViaGemm { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_CPU_DECODE_VIA_GEMM") == "1";

    /// <summary>
    /// Whether CPU decode runs its projections through the prefill GEMM (Q8_K activations, the repacked Q4_K kernel):
    /// when <see cref="DecodeViaGemm"/> is set, or automatically when decode has exactly one thread
    /// (<see cref="CpuThreads"/> = 1). Measured 2026-10-30 (PerformanceLeague, "Decode activation format"): with one thread
    /// it is 2.3-3x faster than the Q8_KS dots (Mistral-7B 1.7 -> 5.1 t/s, Qwen3-4B 3.6 -> 8.1, level with or above
    /// llama.cpp) at llama.cpp-level perplexity (+0.9% on Qwen3-4B, +0.35% Mistral-7B, none on SmolLM2). With more threads the
    /// default stays Q8_KS. Consequence: one-thread decode numerics differ slightly from multi-thread decode.
    /// </summary>
    public static bool DecodeUsesGemm => DecodeViaGemm || CpuThreads == 1;

    /// <summary>
    /// Use Q8_K activations (as ggml_vec_dot_q5_K_q8_K does) for every Q5_K matvec in the CPU decode path:
    /// single, dual, 2-input and 4-input dispatch plus the decode attention-output call site, and for Q5_1 matvecs
    /// (Q8_1 activations, <c>ggml_vec_dot_q5_1_q8_1</c>) and the folded MoE expert dot.
    /// Default off: measured 2026-10-01 to improve paired-NLL fidelity vs llama.cpp on 5 of 6 Q5_K models but to cost
    /// decode speed (SmolLM2 -37%, phi-2 -16%); see docs/103 item 19.
    /// </summary>
    public static bool Q5KDecodeQ8KActivations { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_Q5K_DECODE_Q8K") == "1";

    /// <summary>
    /// Smallest batch that takes the int8 path when <see cref="Q8PrefillEnabled"/> is on.
    ///
    /// <para>This is a <b>numerics boundary, not just a performance knob</b>: batches below it run
    /// the F32 per-token loop instead, so a prompt admitted in chunks straddling this value would
    /// have some positions computed in int8 and others in F32. Chunked and unchunked prefill of the
    /// same prompt must agree, so the threshold is 1 — every batch takes the same path.
    /// <see cref="TryMatMulBatchedQ8"/> already handles any batch size (it dots whatever tokens
    /// remain through the single-input Q8 dot), so a small batch is correct here, merely
    /// unamortized — and an unamortized quantize costs ~0.05 ms, far below the cost of being
    /// inconsistent.</para>
    /// </summary>
    public static int MinBatchForQ8Prefill { get; set; } = 1;

    /// <summary>Per-dtype quantizer/dot mapping the int8 batched path is defined for.</summary>
    private delegate void QuantizeRow(float* input, int cols, byte* scratch);
    private delegate void FourInDot(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float o0, out float o1, out float o2, out float o3);
    private delegate void EightInDot(byte* row, byte* s0, byte* s1, byte* s2, byte* s3,
        byte* s4, byte* s5, byte* s6, byte* s7, int cols,
        out float o0, out float o1, out float o2, out float o3,
        out float o4, out float o5, out float o6, out float o7);
    private delegate float OneInDot(byte* row, byte* scratch, int cols);

    /// <summary>
    /// Resolve the exact quantizer, scratch size, and dot family for one dtype. Q8_K and
    /// Q8_KS are different scratch layouts and are NOT interchangeable (see docs §4) — this is
    /// the single place that mapping is made, once per <see cref="MatMulBatched"/> call, never
    /// per element, so a per-dtype mismatch is impossible by construction rather than by
    /// per-call-site care.
    /// </summary>
    private static bool TryResolveQ8Dispatch(DType dtype, int cols,
        out QuantizeRow quantize, out EightInDot? dot8, out FourInDot dot4, out OneInDot dot1,
        out int scratchBytesPerToken, out int bytesPerRow)
    {
        switch (dtype)
        {
            case DType.Q4_K:
                quantize = QuantizeRowToQ8KS;
                dot8 = DotQ4K_Q8KS_8In;
                dot4 = DotQ4K_Q8KS_4In;
                dot1 = DotQ4K_Q8KS;
                scratchBytesPerToken = Q8KSScratchBytes(cols);
                bytesPerRow = (cols / 256) * 144;
                return true;
            case DType.Q3_K:
                quantize = QuantizeRowToQ8KS;
                dot8 = DotQ3K_Q8KS_8In;
                dot4 = DotQ3K_Q8KS_4In;
                dot1 = DotQ3K_Q8KS;
                scratchBytesPerToken = Q8KSScratchBytes(cols);
                bytesPerRow = (cols / 256) * 110;
                return true;
            case DType.Q6_K:
                quantize = QuantizeRowToQ8K;
                dot8 = DotQ6K_Q8K_8In;
                dot4 = DotQ6K_Q8K_4In;
                dot1 = DotQ6K_Q8K;
                scratchBytesPerToken = Q8KScratchBytes(cols);
                bytesPerRow = (cols / 256) * 210;
                return true;
            case DType.Q4_0:
                // 32-element blocks, not 256 — Q4_0 pairs with Q8_0, not with the K-quant
                // superblock activation formats. No _8In yet: dot8 is optional and the batched
                // loop falls to _4In, which already carries the weight-reuse win.
                quantize = QuantizeRowToQ8_0;
                dot8 = null;
                dot4 = DotQ4_0_Q8_0_4In;
                dot1 = DotQ4_0_Q8_0;
                scratchBytesPerToken = Q8_0ScratchBytes(cols);
                bytesPerRow = (cols / 32) * 18;
                return true;
            case DType.Q5_0:
                // Pairs with Q8_0 like Q4_0. Without this, Q5_0 prefill took the F32 dequant cache
                // (a one-off full-matrix dequantize on the first prompt plus 4 bytes per weight of RAM).
                quantize = QuantizeRowToQ8_0;
                dot8 = null;
                dot4 = DotQ5_0_Q8_0_4In;
                dot1 = DotQ5_0_Q8_0;
                scratchBytesPerToken = Q8_0ScratchBytes(cols);
                bytesPerRow = (cols / 32) * 22;
                return true;
            case DType.Q8_0:
                // Same quantizer and dots as the fp32-tier Q8_0 MatVec4In (QuantizeRowToQ8_0, then
                // DotQ8_0_Q8_0_4In_Avx2 / DotQ8_0_Q8_0), so every output is bit-identical to it. What
                // this adds is the row-block x token-group schedule: that tier dispatched one pass over
                // ALL rows per four tokens, re-streaming the whole weight matrix N/4 times per prefill.
                quantize = QuantizeRowToQ8_0;
                dot8 = null;
                dot4 = DotQ8_0_Q8_0_4In;
                dot1 = DotQ8_0_Q8_0;
                scratchBytesPerToken = Q8_0ScratchBytes(cols);
                bytesPerRow = (cols / 32) * 34;
                return true;
            case DType.TQ2_0:
                quantize = QuantizeRowToQ8K;
                dot8 = null;
                dot4 = DotTq2_0_Q8K_4In;
                dot1 = DotTq2_0_Q8K;
                scratchBytesPerToken = Q8KScratchBytes(cols);
                bytesPerRow = (cols / 256) * 66;
                return true;
            default:
                // Q5_K, Q2_K and Float32 have no int8 dot at all: they fall back to the existing
                // per-token loop.
                quantize = null!; dot8 = null; dot4 = null!; dot1 = null!;
                scratchBytesPerToken = 0; bytesPerRow = 0;
                return false;
        }
    }

    /// <summary>
    /// Int8 batched prefill: quantize every token's activation row to Q8 once, then for each
    /// weight row read it once and dot it against eight or four tokens per call via the existing
    /// register-level <c>_8In</c>/<c>_4In</c> kernels, falling back to the single-input Q8 dot for the
    /// leftover tokens. Bound to 512-token L2-cache chunks for large prompts. Not byte-exact with the F32 path -- see <see cref="Q8PrefillEnabled"/>.
    /// </summary>
    internal static bool TryMatMulBatchedQ8(float* output, byte* weights, float* input,
        int batchSize, int rows, int cols, DType dtype)
    {
        const int MaxPrefillChunkTokens = 512;
        if (batchSize > MaxPrefillChunkTokens)
        {
            // BUG (found in review, fixed here): the original version discarded each chunk's
            // return value and always returned true. For a dtype TryResolveQ8Dispatch doesn't
            // support (Q5_K, Q2_K, Float32, Q8_0), every recursive call correctly returns false
            // WITHOUT writing any output -- but the caller (MatMulBatched, below) only checks
            // this wrapper's own return value before deciding whether to run its per-token
            // MatVec fallback. Unconditionally returning true here meant that fallback never
            // ran, silently leaving the entire `output` buffer uncomputed for any >512-token
            // batch of an unsupported dtype with the Q8 gate on -- confirmed via a targeted
            // repro (Q5_K, batchSize=600: 9600/9600 output values never written).
            bool allSucceeded = true;
            for (int chunkStart = 0; chunkStart < batchSize; chunkStart += MaxPrefillChunkTokens)
            {
                int chunkSize = Math.Min(MaxPrefillChunkTokens, batchSize - chunkStart);
                float* chunkOutput = output + (long)chunkStart * rows;
                float* chunkInput = input + (long)chunkStart * cols;
                allSucceeded &= TryMatMulBatchedQ8(chunkOutput, weights, chunkInput, chunkSize, rows, cols, dtype);
            }
            return allSucceeded;
        }

        if (!TryResolveQ8Dispatch(dtype, cols, out var quantize, out var dot8, out var dot4, out var dot1,
                out int scratchPerToken, out int bytesPerRow))
            return false;

        nuint scratchTotal = (nuint)((long)scratchPerToken * batchSize);
        byte* scratchBase = (byte*)NativeMemory.Alloc(scratchTotal);
        try
        {
            // Quantize every token's activations once up front in parallel if batchSize >= 4.
            if (batchSize >= 4)
            {
                Parallel.For(0, batchSize, n =>
                {
                    quantize(input + (long)n * cols, cols, scratchBase + (long)n * scratchPerToken);
                });
            }
            else
            {
                for (int n = 0; n < batchSize; n++)
                    quantize(input + (long)n * cols, cols, scratchBase + (long)n * scratchPerToken);
            }

            int groupsOf8 = (dot8 != null && batchSize >= 8) ? batchSize / 8 : 0;
            int remAfter8 = batchSize - (groupsOf8 * 8);
            int groupsOf4 = remAfter8 / 4;
            int offset4 = groupsOf8 * 8;

            // PERF (2026-09-26): row-block x token-group tiling. The old loop ran every token of the
            // chunk (up to 512) against ONE weight row before moving on, so each row re-streamed the
            // whole quantized activation chunk (~4.5 MB at cols = 8192) from L3 — ~8x the activation
            // traffic of the repacked Q4Kx8 GEMM, which covers 8 rows per pass. Now a block of
            // RowBlock rows is walked token-group-outer / row-inner, so one 8-token activation slice
            // (~66 KB at cols = 8192) stays in L2 while every row of the block consumes it. Each
            // output is the same dot call on the same operands, so results are bit-identical.
            const int RowBlock = 16;
            void ProcessRowBlock(int blk)
            {
                int r0 = blk * RowBlock;
                int r1 = Math.Min(rows, r0 + RowBlock);

                for (int g = 0; g < groupsOf8; g++)
                {
                    int n = g * 8;
                    byte* s0 = scratchBase + (long)n * scratchPerToken;
                    byte* s1 = scratchBase + (long)(n + 1) * scratchPerToken;
                    byte* s2 = scratchBase + (long)(n + 2) * scratchPerToken;
                    byte* s3 = scratchBase + (long)(n + 3) * scratchPerToken;
                    byte* s4 = scratchBase + (long)(n + 4) * scratchPerToken;
                    byte* s5 = scratchBase + (long)(n + 5) * scratchPerToken;
                    byte* s6 = scratchBase + (long)(n + 6) * scratchPerToken;
                    byte* s7 = scratchBase + (long)(n + 7) * scratchPerToken;
                    for (int r = r0; r < r1; r++)
                    {
                        float* o = output + r; // output is [token, row]; stride between tokens is `rows`
                        dot8!(weights + (long)r * bytesPerRow, s0, s1, s2, s3, s4, s5, s6, s7, cols,
                            out float v0, out float v1, out float v2, out float v3,
                            out float v4, out float v5, out float v6, out float v7);
                        o[(long)n * rows] = v0;
                        o[(long)(n + 1) * rows] = v1;
                        o[(long)(n + 2) * rows] = v2;
                        o[(long)(n + 3) * rows] = v3;
                        o[(long)(n + 4) * rows] = v4;
                        o[(long)(n + 5) * rows] = v5;
                        o[(long)(n + 6) * rows] = v6;
                        o[(long)(n + 7) * rows] = v7;
                    }
                }

                for (int g = 0; g < groupsOf4; g++)
                {
                    int n = offset4 + g * 4;
                    byte* s0 = scratchBase + (long)n * scratchPerToken;
                    byte* s1 = scratchBase + (long)(n + 1) * scratchPerToken;
                    byte* s2 = scratchBase + (long)(n + 2) * scratchPerToken;
                    byte* s3 = scratchBase + (long)(n + 3) * scratchPerToken;
                    for (int r = r0; r < r1; r++)
                    {
                        float* o = output + r;
                        dot4(weights + (long)r * bytesPerRow, s0, s1, s2, s3, cols,
                            out float v0, out float v1, out float v2, out float v3);
                        o[(long)n * rows] = v0;
                        o[(long)(n + 1) * rows] = v1;
                        o[(long)(n + 2) * rows] = v2;
                        o[(long)(n + 3) * rows] = v3;
                    }
                }

                for (int n = offset4 + groupsOf4 * 4; n < batchSize; n++)
                    for (int r = r0; r < r1; r++)
                        output[(long)n * rows + r] = dot1(weights + (long)r * bytesPerRow,
                            scratchBase + (long)n * scratchPerToken, cols);
            }

            int rowBlocks = (rows + RowBlock - 1) / RowBlock;
            if (rows >= MinRowsForParallel)
                Parallel.For(0, rowBlocks, ProcessRowBlock);
            else
                for (int b = 0; b < rowBlocks; b++) ProcessRowBlock(b);

            return true;
        }
        finally
        {
            NativeMemory.Free(scratchBase);
        }
    }

    /// <summary>
    /// Perf-loop iteration 13 (docs/perf-loop-progress.md): dual-weight sibling of
    /// <see cref="TryMatMulBatchedQ8"/>, mirroring what <see cref="MatVecDual"/> already does
    /// for decode's Q4_K gate+up matvecs -- for two weight matrices sharing the SAME activation
    /// input (the FFN gate/up projections read the same normalized hidden state), quantize the
    /// activation panel to Q8 ONCE and reuse it for both, instead of <c>PrefillCore</c> currently
    /// calling <see cref="TryMatMulBatchedQ8"/> twice (via two separate <c>MatMulBatchedCached</c>
    /// calls), which redundantly re-quantizes the identical activation panel a second time and
    /// pays a second `Parallel.For` dispatch. Both weight matrices must share dtype/rows/cols
    /// (true for gate/up in every architecture this dispatches for). Same correctness contract as
    /// <see cref="TryMatMulBatchedQ8"/>: returns false (writing nothing) for a dtype with no Q8
    /// dot support, same as the caller already handles for the single-weight path.
    /// </summary>
    public static bool TryMatMulBatchedDualQ8(
        float* output1, byte* weights1, float* output2, byte* weights2, float* input,
        int batchSize, int rows, int cols, DType dtype)
    {
        const int MaxPrefillChunkTokens = 512;
        if (batchSize > MaxPrefillChunkTokens)
        {
            bool allSucceeded = true;
            for (int chunkStart = 0; chunkStart < batchSize; chunkStart += MaxPrefillChunkTokens)
            {
                int chunkSize = Math.Min(MaxPrefillChunkTokens, batchSize - chunkStart);
                float* chunkOutput1 = output1 + (long)chunkStart * rows;
                float* chunkOutput2 = output2 + (long)chunkStart * rows;
                float* chunkInput = input + (long)chunkStart * cols;
                allSucceeded &= TryMatMulBatchedDualQ8(chunkOutput1, weights1, chunkOutput2, weights2,
                    chunkInput, chunkSize, rows, cols, dtype);
            }
            return allSucceeded;
        }

        if (!TryResolveQ8Dispatch(dtype, cols, out var quantize, out var dot8, out var dot4, out var dot1,
                out int scratchPerToken, out int bytesPerRow))
            return false;

        nuint scratchTotal = (nuint)((long)scratchPerToken * batchSize);
        byte* scratchBase = (byte*)NativeMemory.Alloc(scratchTotal);
        try
        {
            // Quantized ONCE for both weight matrices -- the one change from calling
            // TryMatMulBatchedQ8 twice.
            if (batchSize >= 4)
            {
                Parallel.For(0, batchSize, n =>
                {
                    quantize(input + (long)n * cols, cols, scratchBase + (long)n * scratchPerToken);
                });
            }
            else
            {
                for (int n = 0; n < batchSize; n++)
                    quantize(input + (long)n * cols, cols, scratchBase + (long)n * scratchPerToken);
            }

            int groupsOf8 = (dot8 != null && batchSize >= 8) ? batchSize / 8 : 0;
            int remAfter8 = batchSize - (groupsOf8 * 8);
            int groupsOf4 = remAfter8 / 4;
            int offset4 = groupsOf8 * 8;

            void ProcessRowBoth(int r)
            {
                byte* row1 = weights1 + (long)r * bytesPerRow;
                byte* row2 = weights2 + (long)r * bytesPerRow;
                float* o1 = output1 + r;
                float* o2 = output2 + r;

                if (Sse.IsSupported && r + 1 < rows)
                {
                    byte* nextRow1 = weights1 + (long)(r + 1) * bytesPerRow;
                    byte* nextRow2 = weights2 + (long)(r + 1) * bytesPerRow;
                    Sse.Prefetch0(nextRow1);
                    Sse.Prefetch0(nextRow1 + 64);
                    Sse.Prefetch0(nextRow2);
                    Sse.Prefetch0(nextRow2 + 64);
                }

                for (int g = 0; g < groupsOf8; g++)
                {
                    int n = g * 8;
                    byte* s0 = scratchBase + (long)n * scratchPerToken;
                    byte* s1 = scratchBase + (long)(n + 1) * scratchPerToken;
                    byte* s2 = scratchBase + (long)(n + 2) * scratchPerToken;
                    byte* s3 = scratchBase + (long)(n + 3) * scratchPerToken;
                    byte* s4 = scratchBase + (long)(n + 4) * scratchPerToken;
                    byte* s5 = scratchBase + (long)(n + 5) * scratchPerToken;
                    byte* s6 = scratchBase + (long)(n + 6) * scratchPerToken;
                    byte* s7 = scratchBase + (long)(n + 7) * scratchPerToken;

                    dot8!(row1, s0, s1, s2, s3, s4, s5, s6, s7, cols,
                        out float a0, out float a1, out float a2, out float a3,
                        out float a4, out float a5, out float a6, out float a7);
                    o1[(long)n * rows] = a0; o1[(long)(n + 1) * rows] = a1;
                    o1[(long)(n + 2) * rows] = a2; o1[(long)(n + 3) * rows] = a3;
                    o1[(long)(n + 4) * rows] = a4; o1[(long)(n + 5) * rows] = a5;
                    o1[(long)(n + 6) * rows] = a6; o1[(long)(n + 7) * rows] = a7;

                    dot8(row2, s0, s1, s2, s3, s4, s5, s6, s7, cols,
                        out float b0, out float b1, out float b2, out float b3,
                        out float b4, out float b5, out float b6, out float b7);
                    o2[(long)n * rows] = b0; o2[(long)(n + 1) * rows] = b1;
                    o2[(long)(n + 2) * rows] = b2; o2[(long)(n + 3) * rows] = b3;
                    o2[(long)(n + 4) * rows] = b4; o2[(long)(n + 5) * rows] = b5;
                    o2[(long)(n + 6) * rows] = b6; o2[(long)(n + 7) * rows] = b7;
                }

                for (int g = 0; g < groupsOf4; g++)
                {
                    int n = offset4 + g * 4;
                    byte* s0 = scratchBase + (long)n * scratchPerToken;
                    byte* s1 = scratchBase + (long)(n + 1) * scratchPerToken;
                    byte* s2 = scratchBase + (long)(n + 2) * scratchPerToken;
                    byte* s3 = scratchBase + (long)(n + 3) * scratchPerToken;

                    dot4(row1, s0, s1, s2, s3, cols, out float a0, out float a1, out float a2, out float a3);
                    o1[(long)n * rows] = a0; o1[(long)(n + 1) * rows] = a1;
                    o1[(long)(n + 2) * rows] = a2; o1[(long)(n + 3) * rows] = a3;

                    dot4(row2, s0, s1, s2, s3, cols, out float b0, out float b1, out float b2, out float b3);
                    o2[(long)n * rows] = b0; o2[(long)(n + 1) * rows] = b1;
                    o2[(long)(n + 2) * rows] = b2; o2[(long)(n + 3) * rows] = b3;
                }

                for (int n = offset4 + groupsOf4 * 4; n < batchSize; n++)
                {
                    byte* s = scratchBase + (long)n * scratchPerToken;
                    o1[(long)n * rows] = dot1(row1, s, cols);
                    o2[(long)n * rows] = dot1(row2, s, cols);
                }
            }

            if (rows >= MinRowsForParallel)
                Parallel.For(0, rows, ProcessRowBoth);
            else
                for (int r = 0; r < rows; r++) ProcessRowBoth(r);

            return true;
        }
        finally
        {
            NativeMemory.Free(scratchBase);
        }
    }

    /// <summary>
    /// Batched matrix multiply against an <b>already-dequantized F32</b> weight matrix —
    /// the dequant-free twin of <see cref="MatMulBatched"/>. Issue #189: chunked prompt
    /// admission re-walks the same layer weights every chunk, so <see cref="MatMulBatched"/>
    /// re-pays the full Q→F32 dequant on every call. When a caller (ForwardPass) holds the
    /// F32 dequant of a weight in a reuse cache, it routes here to skip dequant entirely.
    /// Bit-identical to <see cref="MatMulBatched"/>'s BLAS path: same F32 weights, same SGEMM.
    /// </summary>
    public static void MatMulBatchedF32(float* output, float* weightsF32, float* input,
        int batchSize, int rows, int cols, float* bias = null)
    {
        if (batchSize <= 0) return;
        if (batchSize == 1)
        {
            MatVecF32(output, weightsF32, bias, input, rows, cols);
            return;
        }

        if (Fma.IsSupported && cols >= 8)
        {
            if ((long)rows * batchSize < 512 || s_parallelOpts.MaxDegreeOfParallelism <= 1)
            {
                RunF32GemmRowTile(output, weightsF32, input, bias, batchSize, rows, cols, 0, rows);
                return;
            }

            int numThreads = s_parallelOpts.MaxDegreeOfParallelism;
            int targetChunks = numThreads * 2;
            int chunkSize = (rows + targetChunks - 1) / targetChunks;
            chunkSize = Math.Max(16, (chunkSize + 3) & ~3);
            int numChunks = (rows + chunkSize - 1) / chunkSize;

            nint outPtr = (nint)output;
            nint wPtr = (nint)weightsF32;
            nint inPtr = (nint)input;
            nint bPtr = (nint)bias;

            Parallel.For(0, numChunks, c =>
            {
                int rStart = c * chunkSize;
                int rEnd = Math.Min(rows, rStart + chunkSize);
                RunF32GemmRowTile((float*)outPtr, (float*)wPtr, (float*)inPtr, (float*)bPtr,
                    batchSize, rows, cols, rStart, rEnd);
            });
            return;
        }

        FallbackMatMulF32(output, weightsF32, input, bias, batchSize, rows, cols);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RunF32GemmRowTile(
        float* output, float* weightsF32, float* input, float* bias,
        int batchSize, int rows, int cols,
        int rStart, int rEnd)
    {
        int r = rStart;
        for (; r + 4 <= rEnd; r += 4)
        {
            float* w0 = weightsF32 + (long)r * cols;
            float* w1 = weightsF32 + (long)(r + 1) * cols;
            float* w2 = weightsF32 + (long)(r + 2) * cols;
            float* w3 = weightsF32 + (long)(r + 3) * cols;

            float b0 = bias != null ? bias[r] : 0f;
            float b1 = bias != null ? bias[r + 1] : 0f;
            float b2 = bias != null ? bias[r + 2] : 0f;
            float b3 = bias != null ? bias[r + 3] : 0f;

            int p = 0;
            for (; p + 1 < batchSize; p += 2)
            {
                float* a0 = input + (long)p * cols;
                float* a1 = input + (long)(p + 1) * cols;

                Gemm2x4_AvxFma(a0, a1, w0, w1, w2, w3, cols,
                    out float r00, out float r01, out float r02, out float r03,
                    out float r10, out float r11, out float r12, out float r13);

                float* o0 = output + (long)p * rows;
                float* o1 = output + (long)(p + 1) * rows;

                o0[r]     = r00 + b0;
                o0[r + 1] = r01 + b1;
                o0[r + 2] = r02 + b2;
                o0[r + 3] = r03 + b3;

                o1[r]     = r10 + b0;
                o1[r + 1] = r11 + b1;
                o1[r + 2] = r12 + b2;
                o1[r + 3] = r13 + b3;
            }

            if (p < batchSize)
            {
                float* a0 = input + (long)p * cols;
                MatVecF32_4Row(w0, w1, w2, w3, a0, cols,
                    out float r0, out float r1, out float r2, out float r3);

                float* o0 = output + (long)p * rows;
                o0[r]     = r0 + b0;
                o0[r + 1] = r1 + b1;
                o0[r + 2] = r2 + b2;
                o0[r + 3] = r3 + b3;
            }
        }

        for (; r < rEnd; r++)
        {
            float* w = weightsF32 + (long)r * cols;
            float b = bias != null ? bias[r] : 0f;
            for (int tIdx = 0; tIdx < batchSize; tIdx++)
            {
                output[(long)tIdx * rows + r] = DotF32(input + (long)tIdx * cols, w, cols) + b;
            }
        }
    }

    private static void FallbackMatMulF32(
        float* output, float* weightsF32, float* input, float* bias,
        int batchSize, int rows, int cols)
    {
        for (int t = 0; t < batchSize; t++)
        {
            float* inT = input + (long)t * cols;
            float* outT = output + (long)t * rows;
            for (int r = 0; r < rows; r++)
            {
                float b = bias != null ? bias[r] : 0f;
                outT[r] = DotF32(inT, weightsF32 + (long)r * cols, cols) + b;
            }
        }
    }

    /// <summary>Up to this many tokens go through Q8_0 weights without unpacking the rows first: a third less time for 1 and 2, an eighth for 4 (2026-12-27).</summary>
    private const int FusedFloatInputs = 4;

    /// <summary>A few tokens through weights whose <see cref="MatVec"/> rounds the input to int8, with the input kept in F32. Each weight row is unpacked once.</summary>
    public static void MatMulFloatInputs(float* output, byte* weights, float* input, int batchSize, int rows, int cols, DType dtype)
    {
        int bytesPerRow = (int)DTypeInfo.ByteSize(cols, dtype);
        bool fused = dtype == DType.Q8_0 && batchSize <= FusedFloatInputs && cols % 32 == 0;
        void Row(int r)
        {
            if (fused)
            {
                byte* q = weights + (long)r * bytesPerRow;
                int t = 0;
                for (; t + 1 < batchSize; t += 2) DotQ8_0_2In(q, input + (long)t * cols, input + (long)(t + 1) * cols, cols, out output[(long)t * rows + r], out output[(long)(t + 1) * rows + r]);
                if (t < batchSize) output[(long)t * rows + r] = DotQ8_0(q, input + (long)t * cols, cols);
                return;
            }
            float[] rented = System.Buffers.ArrayPool<float>.Shared.Rent(cols);
            var row = rented.AsSpan(0, cols);
            Dequantize.ToFloat32(new ReadOnlySpan<byte>(weights + (long)r * bytesPerRow, bytesPerRow), row, dtype, cols);
            for (int t = 0; t < batchSize; t++)
                output[(long)t * rows + r] = System.Numerics.Tensors.TensorPrimitives.Dot(row, new ReadOnlySpan<float>(input + (long)t * cols, cols));
            System.Buffers.ArrayPool<float>.Shared.Return(rented);
        }

        if (rows >= MinRowsForParallel) KernelFor(0, rows, Row);
        else
            for (int r = 0; r < rows; r++) Row(r);
    }

    // ================================================================
    //  Dispatchers
    // ================================================================

    /// <summary>
    /// Fused matrix-vector multiply. For quantized dtypes, dequantization
    /// happens in registers — no intermediate F32 buffer is allocated.
    /// </summary>
    public static void MatVec(float* output, byte* weights, float* input,
        int rows, int cols, DType dtype, bool allowQ8 = true)
    {
        switch (dtype)
        {
            case DType.Float32:
                MatVecF32(output, (float*)weights, input, rows, cols);
                break;
            case DType.Q4_K:
                MatVecQ4K(output, weights, input, rows, cols, allowQ8);
                break;
            case DType.Q6_K:
                MatVecQ6K(output, weights, input, rows, cols);
                break;
            case DType.Q5_K:
                MatVecQ5K(output, weights, input, rows, cols);
                break;
            case DType.Q2_K:
                MatVecQ2K(output, weights, input, rows, cols);
                break;
            case DType.Q3_K:
                MatVecQ3K(output, weights, input, rows, cols);
                break;
            case DType.Q8_0:
                MatVecQ8_0(output, weights, input, rows, cols);
                break;
            case DType.Q4_0:
                MatVecQ4_0(output, weights, input, rows, cols);
                break;
            case DType.IQ4_NL:
                MatVecIq4Nl(output, weights, input, rows, cols);
                break;
            case DType.IQ4_XS:
                MatVecIq4Xs(output, weights, input, rows, cols);
                break;
            case DType.IQ2_XS:
                MatVecIq2Xs(output, weights, input, rows, cols);
                break;
            case DType.IQ2_S:
                MatVecIq2S(output, weights, input, rows, cols);
                break;
            case DType.IQ3_XXS:
                MatVecIq3Xxs(output, weights, input, rows, cols);
                break;
            case DType.IQ2_XXS:
                MatVecIq2Xxs(output, weights, input, rows, cols);
                break;
            case DType.IQ3_S:
                MatVecIq3S(output, weights, input, rows, cols);
                break;
            case DType.TQ2_0:
                MatVecTq2_0(output, weights, input, rows, cols);
                break;
            // DType.TQ1_0 is not wired: only a scalar kernel exists, as a check on the dequantizer. It
            // falls through to MatVecDequantFallback via `default`.
            // DType.IQ1_S deliberately NOT wired here: measured ~0.80-0.86x vs
            // MatVecDequantFallback (min of 7 trials, rows=17408/cols=5120, 3 stable repeated
            // runs) — consistently slower, not noise. The dequantizer/allowlist admission is the
            // real deliverable (IQ1_S GGUFs can now load and run at all, which they could not
            // before this session), and that stays; only the dedicated fast matvec path isn't
            // dispatched to. Likely cause: the 2048-entry grid (16KB, 4x the largest IQ2/IQ3 grid
            // already handled) plus the extra scalar gbuf write-then-read round trip and the
            // bsums/delta bookkeeping this format needs (see MatVecIq1S/DotIq1S_Q8K's remarks)
            // add more per-element overhead than the vectorized reduction recovers — the same
            // class of result as Q5_0/Q5_1 below, not chased further here. Falls through to
            // MatVecDequantFallback via `default`.
            // Q5_0: wired 2026-09-28 after DotQ5_0_Q8_0_Avx2 was rewritten as a port of ggml's
            // kernel (vectorised fifth-bit expansion). The earlier scalar-unpack version measured
            // ~0.95x of MatVecDequantFallback and was left unwired. Qwen2.5 GGUFs (896/1536-wide,
            // not a multiple of 256) are mostly Q5_0 even in their "Q4_K_M" files. allowQ8: false
            // (callers that need F32 activations) keeps the dequantize fallback, as before.
            case DType.Q5_0 when allowQ8:
                MatVecQ5_0(output, weights, input, rows, cols);
                break;
            case DType.Q1_0:
                MatVecQ1_0(output, weights, input, rows, cols);
                break;
            case DType.Q2_0:
                MatVecQ2_0(output, weights, input, rows, cols);
                break;
            case DType.MXFP4:
                MatVecMxfp4(output, weights, input, rows, cols);
                break;
            case DType.Q4_1:
                MatVecQ4_1(output, weights, input, rows, cols);
                break;
            // Q5_1 with Q8_1 activations (ggml parity, ggml_vec_dot_q5_1_q8_1) is wired only behind
            // Q5KDecodeQ8KActivations, because the speed result below means it is not worth the default.
            case DType.Q5_1 when Q5KDecodeQ8KActivations:
                MatVecQ5_1(output, weights, input, rows, cols);
                break;
            // DType.Q5_1 deliberately NOT wired here: same honest negative result as Q5_0 above
            // (~0.84-1.03x vs MatVecDequantFallback across 4 runs, essentially a wash — both are
            // 5-bit-split formats needing a qh side-channel bit per element). The kernel
            // (MatVecQ5_1/DotQ5_1_Q8_1) is correct and equivalence-tested but not dispatched to.
            // Falls through to MatVecDequantFallback via `default`.
            case DType.BFloat16:
                MatVecBF16(output, weights, input, rows, cols);
                break;
            case DType.Float16 when GgmlF16DotEnabled:
                MatVecF16GgmlCompat(output, weights, input, rows, cols);
                break;
            default:
                MatVecDequantFallback(output, weights, input, rows, cols, dtype);
                break;
        }
    }

    /// <summary>
    /// Compute two matrix-vector products sharing the same input in a single Parallel.For,
    /// halving thread-dispatch overhead for fused gate+up FFN projections.
    /// Both weight matrices must have the same dtype, rows, and cols.
    /// Falls back to two sequential MatVec calls if dtypes differ.
    /// </summary>
    public static void MatVecDual(
        float* output1, byte* weights1,
        float* output2, byte* weights2,
        float* input, int rows, int cols, DType dtype1, DType dtype2)
    {
        if (rows >= MinRowsForParallel && TryIqQ8KKernel(dtype1, cols, out int bpr1, out var dot1)
            && TryIqQ8KKernel(dtype2, cols, out int bpr2, out var dot2))
        {
            MatVecDualQ8K(output1, weights1, bpr1, dot1, output2, weights2, bpr2, dot2, input, rows, cols);
            return;
        }

        if (dtype1 != dtype2)
        {
            MatVec(output1, weights1, input, rows, cols, dtype1);
            MatVec(output2, weights2, input, rows, cols, dtype2);
            return;
        }

        switch (dtype1)
        {
            case DType.Q4_K:
            {
                int bpr = (cols / 256) * 144;
                if (Avx2.IsSupported && Fma.IsSupported && cols >= 256 && !LegacyDotQ4K)
                {
                    int scratchBytes = Q8KSScratchBytes(cols);
                    byte* scratch = stackalloc byte[scratchBytes];
                    QuantizeRowToQ8KS(input, cols, scratch);

                    int numThreads = Math.Min(s_parallelOpts.MaxDegreeOfParallelism, (rows + 63) / 64);
                    if (rows >= MinRowsForParallel && numThreads > 1)
                    {
                        // Dynamically balanced 2-row chunks; see MatVecQ4K. Gate+up on Mistral-7B
                        // (32 layers, real weights): 57.5-62.9 ms static vs 53.3-53.7 ms here.
                        var w1 = weights1; var w2 = weights2; var s = scratch;
                        var o1 = output1; var o2 = output2; int c = cols;
                        KernelFor(0, (rows + 1) / 2, p =>
                        {
                            int end = Math.Min(rows, 2 * p + 2);
                            for (int r = 2 * p; r < end; r++)
                            {
                                DotQ4K_Q8KS_2Row(w1 + (long)r * bpr, w2 + (long)r * bpr, s, c, out o1[r], out o2[r]);
                            }
                        });
                    }
                    else
                    {
                        for (int r = 0; r < rows; r++)
                        {
                            DotQ4K_Q8KS_2Row(weights1 + (long)r * bpr, weights2 + (long)r * bpr, scratch, cols, out output1[r], out output2[r]);
                        }
                    }
                    break;
                }

                if (rows >= MinRowsForParallel)
                {
                    var w1 = weights1; var w2 = weights2; var inp = input;
                    var o1 = output1; var o2 = output2; int c = cols;
                    if (UseWide8)
                        KernelFor(0, rows, r =>
                        {
                            o1[r] = DotQ4K_Wide8(w1 + (long)r * bpr, inp, c);
                            o2[r] = DotQ4K_Wide8(w2 + (long)r * bpr, inp, c);
                        });
                    else
                        KernelFor(0, rows, r =>
                        {
                            o1[r] = DotQ4K(w1 + (long)r * bpr, inp, c);
                            o2[r] = DotQ4K(w2 + (long)r * bpr, inp, c);
                        });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        output1[r] = DotQ4K(weights1 + (long)r * bpr, input, cols);
                        output2[r] = DotQ4K(weights2 + (long)r * bpr, input, cols);
                    }
                }
                break;
            }
            case DType.Q6_K:
            {
                int bpr = (cols / 256) * 210;
                int scratchBytes = Q8KScratchBytes(cols);
                byte* scratch = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input, cols, scratch);

                if (rows >= MinRowsForParallel)
                {
                    var w1 = weights1; var w2 = weights2; var s = scratch;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        o1[r] = DotQ6K_Q8K(w1 + (long)r * bpr, s, c);
                        o2[r] = DotQ6K_Q8K(w2 + (long)r * bpr, s, c);
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        output1[r] = DotQ6K_Q8K(weights1 + (long)r * bpr, scratch, cols);
                        output2[r] = DotQ6K_Q8K(weights2 + (long)r * bpr, scratch, cols);
                    }
                }
                break;
            }
            case DType.Q5_K:
            {
                if (Q5KDecodeQ8KActivations)
                {
                    MatVecQ5K_Q8K(output1, weights1, input, rows, cols);
                    MatVecQ5K_Q8K(output2, weights2, input, rows, cols);
                    break;
                }
                int bpr = (cols / 256) * 176;
                if (rows >= MinRowsForParallel)
                {
                    var w1 = weights1; var w2 = weights2; var inp = input;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        o1[r] = DotQ5K(w1 + (long)r * bpr, inp, c);
                        o2[r] = DotQ5K(w2 + (long)r * bpr, inp, c);
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        output1[r] = DotQ5K(weights1 + (long)r * bpr, input, cols);
                        output2[r] = DotQ5K(weights2 + (long)r * bpr, input, cols);
                    }
                }
                break;
            }
            case DType.Q3_K:
            {
                int bpr = (cols / 256) * 110;
                int scratchBytes = Q8KScratchBytes(cols);
                byte* scratch = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input, cols, scratch);

                if (rows >= MinRowsForParallel)
                {
                    var w1 = weights1; var w2 = weights2; var s = scratch;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        o1[r] = DotQ3K_Q8K(w1 + (long)r * bpr, s, c);
                        o2[r] = DotQ3K_Q8K(w2 + (long)r * bpr, s, c);
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        output1[r] = DotQ3K_Q8K(weights1 + (long)r * bpr, scratch, cols);
                        output2[r] = DotQ3K_Q8K(weights2 + (long)r * bpr, scratch, cols);
                    }
                }
                break;
            }
            case DType.Q2_K:
            {
                int bpr = (cols / 256) * 84;
                int scratchBytes = Q8KScratchBytes(cols);
                byte* scratch = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input, cols, scratch);

                if (rows >= MinRowsForParallel)
                {
                    var w1 = weights1; var w2 = weights2; var s = scratch;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        o1[r] = DotQ2K_Q8K(w1 + (long)r * bpr, s, c);
                        o2[r] = DotQ2K_Q8K(w2 + (long)r * bpr, s, c);
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        output1[r] = DotQ2K_Q8K(weights1 + (long)r * bpr, scratch, cols);
                        output2[r] = DotQ2K_Q8K(weights2 + (long)r * bpr, scratch, cols);
                    }
                }
                break;
            }
            case DType.Q8_0:
            {
                int bpr = (cols / 32) * 34;
                int scratchBytes = Q8_0ScratchBytes(cols);
                byte* scratch = stackalloc byte[scratchBytes];
                QuantizeRowToQ8_0(input, cols, scratch);

                if (rows >= MinRowsForParallel)
                {
                    var w1 = weights1; var w2 = weights2; var s = scratch;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        o1[r] = DotQ8_0_Q8_0(w1 + (long)r * bpr, s, c);
                        o2[r] = DotQ8_0_Q8_0(w2 + (long)r * bpr, s, c);
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        output1[r] = DotQ8_0_Q8_0(weights1 + (long)r * bpr, scratch, cols);
                        output2[r] = DotQ8_0_Q8_0(weights2 + (long)r * bpr, scratch, cols);
                    }
                }
                break;
            }
            case DType.MXFP4:
            {
                int scratchBytes = Q8_0ScratchBytes(cols);
                byte* scratch = stackalloc byte[scratchBytes];
                QuantizeRowToQ8_0(input, cols, scratch);
                MatVecDualMxfp4(output1, weights1, output2, weights2, scratch, rows, cols);
                break;
            }
            case DType.Float32:
            {
                if (rows >= MinRowsForParallel)
                {
                    var m1 = (float*)weights1; var m2 = (float*)weights2; var inp = input;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        o1[r] = DotF32(m1 + (long)r * c, inp, c);
                        o2[r] = DotF32(m2 + (long)r * c, inp, c);
                    });
                }
                else
                {
                    var m1 = (float*)weights1; var m2 = (float*)weights2;
                    for (int r = 0; r < rows; r++)
                    {
                        output1[r] = DotF32(m1 + (long)r * cols, input, cols);
                        output2[r] = DotF32(m2 + (long)r * cols, input, cols);
                    }
                }
                break;
            }
            default:
                MatVec(output1, weights1, input, rows, cols, dtype1);
                MatVec(output2, weights2, input, rows, cols, dtype2);
                break;
        }
    }

    /// <summary>
    /// Compute two matrix-vector products sharing the same weight matrix against
    /// two distinct inputs in a single Parallel.For sweep:
    /// <c>output1 = weights @ input1</c> and <c>output2 = weights @ input2</c>.
    /// Each weight row is touched once per row iteration; the second dot reads the
    /// just-loaded row from L1, halving the effective weight-bandwidth cost of the
    /// pair vs two sequential <see cref="MatVec"/> calls. Used by the MTP batched
    /// verify path (issue #30) where both tokens share the same FFN weights.
    /// </summary>
    public static void MatVec2In(
        float* output1, float* output2,
        byte* weights, float* input1, float* input2,
        int rows, int cols, DType dtype, bool allowQ8 = true)
    {
        switch (dtype)
        {
            case DType.Q4_K:
            {
                // allowQ8: false -- give up the 2-input amortization and fall back to two
                // independent legacy (fully-F32) single-vector dots. See MatVecQ4K's allowQ8 doc.
                if (!allowQ8)
                {
                    MatVecQ4K(output1, weights, input1, rows, cols, allowQ8: false);
                    MatVecQ4K(output2, weights, input2, rows, cols, allowQ8: false);
                    break;
                }

                int bpr = (cols / 256) * 144;
                int scratchBytes = Q8KSScratchBytes(cols);
                // Two Q8KS scratches (one per input); pre-quantize activation once,
                // then use DotQ4K_Q8KS_2In for integer-domain dot products.
                // This matches the DotQ4K_Q8KS path used by MatVecQ4K/MatVec.
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8KS(input1, cols, sc1);
                QuantizeRowToQ8KS(input2, cols, sc2);

                if (rows >= MinRowsForParallel)
                {
                    var w = weights; var s1 = sc1; var s2 = sc2;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        byte* row = w + (long)r * bpr;
                        DotQ4K_Q8KS_2In(row, s1, s2, c, out float v1, out float v2);
                        o1[r] = v1; o2[r] = v2;
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        byte* row = weights + (long)r * bpr;
                        DotQ4K_Q8KS_2In(row, sc1, sc2, cols, out float v1, out float v2);
                        output1[r] = v1; output2[r] = v2;
                    }
                }
                break;
            }
            case DType.Q5_K:
            {
                if (Q5KDecodeQ8KActivations)
                {
                    MatVecQ5K_Q8K(output1, weights, input1, rows, cols);
                    MatVecQ5K_Q8K(output2, weights, input2, rows, cols);
                    break;
                }
                int bpr = (cols / 256) * 176;
                if (rows >= MinRowsForParallel)
                {
                    var w = weights; var i1 = input1; var i2 = input2;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        byte* row = w + (long)r * bpr;
                        DotQ5K_2In(row, i1, i2, c, out float s1, out float s2);
                        o1[r] = s1; o2[r] = s2;
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        byte* row = weights + (long)r * bpr;
                        DotQ5K_2In(row, input1, input2, cols, out float s1, out float s2);
                        output1[r] = s1; output2[r] = s2;
                    }
                }
                break;
            }
            case DType.Q6_K:
            {
                int bpr = (cols / 256) * 210;
                int scratchBytes = Q8KScratchBytes(cols);
                // Two Q8_K scratches (one per input); stack-alloc when small enough,
                // heap fallback for large cols (Q8_K scratch is ~262 B per 256 elems).
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);

                if (rows >= MinRowsForParallel)
                {
                    var w = weights; var s1 = sc1; var s2 = sc2;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        byte* row = w + (long)r * bpr;
                        DotQ6K_Q8K_2In(row, s1, s2, c, out float v1, out float v2);
                        o1[r] = v1;
                        o2[r] = v2;
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        byte* row = weights + (long)r * bpr;
                        DotQ6K_Q8K_2In(row, sc1, sc2, cols, out float v1, out float v2);
                        output1[r] = v1;
                        output2[r] = v2;
                    }
                }
                break;
            }
            case DType.Q3_K:
            {
                // Shared-decode two-input Q3_K, bit-identical to two MatVecQ3K calls (same Q8_K activations, same dot per input).
                int bpr = (cols / 256) * 110;
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);

                if (rows >= MinRowsForParallel)
                {
                    var w = weights; var s1 = sc1; var s2 = sc2;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        DotQ3K_Q8K_2In(w + (long)r * bpr, s1, s2, c, out float v1, out float v2);
                        o1[r] = v1; o2[r] = v2;
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        DotQ3K_Q8K_2In(weights + (long)r * bpr, sc1, sc2, cols, out float v1, out float v2);
                        output1[r] = v1; output2[r] = v2;
                    }
                }
                break;
            }
            case DType.Q8_0:
            {
                int bpr = (cols / 32) * 34;
                int scratchBytes = Q8_0ScratchBytes(cols);
                byte* scratch1 = stackalloc byte[scratchBytes];
                byte* scratch2 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8_0(input1, cols, scratch1);
                QuantizeRowToQ8_0(input2, cols, scratch2);

                if (Avx2.IsSupported && Fma.IsSupported)
                {
                    // One pass over each weight row for both tokens (bit-identical per token).
                    var w = weights; var s1 = scratch1; var s2 = scratch2;
                    var o1 = output1; var o2 = output2; int nb = cols / 32;
                    if (rows >= MinRowsForParallel)
                        KernelFor(0, rows, r =>
                            DotQ8_0_Q8_0_2In_Avx2(w + (long)r * bpr, s1, s2, nb, out o1[r], out o2[r]));
                    else
                        for (int r = 0; r < rows; r++)
                            DotQ8_0_Q8_0_2In_Avx2(w + (long)r * bpr, s1, s2, nb, out o1[r], out o2[r]);
                }
                else if (rows >= MinRowsForParallel)
                {
                    var w = weights; var s1 = scratch1; var s2 = scratch2;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        byte* row = w + (long)r * bpr;
                        o1[r] = DotQ8_0_Q8_0(row, s1, c);
                        o2[r] = DotQ8_0_Q8_0(row, s2, c);
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        byte* row = weights + (long)r * bpr;
                        output1[r] = DotQ8_0_Q8_0(row, scratch1, cols);
                        output2[r] = DotQ8_0_Q8_0(row, scratch2, cols);
                    }
                }
                break;
            }
            case DType.Float32:
            {
                var m = (float*)weights;
                if (rows >= MinRowsForParallel)
                {
                    var i1 = input1; var i2 = input2;
                    var o1 = output1; var o2 = output2; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        float* row = m + (long)r * c;
                        o1[r] = DotF32(row, i1, c);
                        o2[r] = DotF32(row, i2, c);
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        float* row = m + (long)r * cols;
                        output1[r] = DotF32(row, input1, cols);
                        output2[r] = DotF32(row, input2, cols);
                    }
                }
                break;
            }
            case DType.IQ4_XS when cols % 256 == 0 && rows >= MinRowsForParallel:
            {
                // Shared-decode: each IQ4_XS weight group is reconstructed once and applied to both activations.
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                var w = weights; var s1 = sc1; var s2 = sc2;
                var o1 = output1; var o2 = output2; int c = cols; int bpr = (cols / 256) * 136;
                KernelFor(0, rows, r =>
                {
                    DotIq4Xs_Q8K_2In(w + (long)r * bpr, s1, s2, c, out float v1, out float v2);
                    o1[r] = v1; o2[r] = v2;
                });
                break;
            }
            case DType.IQ3_XXS when cols % 256 == 0 && rows >= MinRowsForParallel:
            {
                // Shared-decode: each IQ3_XXS weight group is reconstructed once and applied to both activations.
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                var w = weights; var s1 = sc1; var s2 = sc2;
                var o1 = output1; var o2 = output2; int c = cols; int bpr = (cols / 256) * 98;
                KernelFor(0, rows, r =>
                {
                    DotIq3Xxs_Q8K_2In(w + (long)r * bpr, s1, s2, c, out float v1, out float v2);
                    o1[r] = v1; o2[r] = v2;
                });
                break;
            }
            case DType.IQ2_S when cols % 256 == 0 && rows >= MinRowsForParallel:
            {
                // Shared-decode: each IQ2_S weight group is reconstructed once and applied to both activations.
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                var w = weights; var s1 = sc1; var s2 = sc2;
                var o1 = output1; var o2 = output2; int c = cols; int bpr = (cols / 256) * 82;
                KernelFor(0, rows, r =>
                {
                    DotIq2S_Q8K_2In(w + (long)r * bpr, s1, s2, c, out float v1, out float v2);
                    o1[r] = v1; o2[r] = v2;
                });
                break;
            }
            case DType.IQ3_S when cols % 256 == 0 && rows >= MinRowsForParallel:
            {
                // Shared-decode: each IQ3_S weight group is reconstructed once and applied to both activations.
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                var w = weights; var s1 = sc1; var s2 = sc2;
                var o1 = output1; var o2 = output2; int c = cols; int bpr = (cols / 256) * 110;
                KernelFor(0, rows, r =>
                {
                    DotIq3S_Q8K_2In(w + (long)r * bpr, s1, s2, c, out float v1, out float v2);
                    o1[r] = v1; o2[r] = v2;
                });
                break;
            }
            default:
                // Fallback: two sequential MatVec calls. Loses the weight-bandwidth
                // benefit but stays correct for dtypes we haven't specialised yet.
                MatVec(output1, weights, input1, rows, cols, dtype);
                MatVec(output2, weights, input2, rows, cols, dtype);
                break;
        }
    }

    /// <summary>
    /// Four-input fused mat-vec (issue #209): for each weight row
    /// <c>output{0..3}[r] = weights[r] · input{0..3}</c>. Decodes each weight row
    /// ONCE and dots it against four token columns in the same pass — one weight
    /// HBM/L2 read per four tokens versus <see cref="MatVec2In"/>'s one-per-two. This
    /// is the dominant lever on the 27B-MTP CUDA-hybrid decode path, where 46/64 dense
    /// FFN layers are CPU-mmap'd and re-read once per draft token. Per-token
    /// accumulation order is identical to <see cref="MatVec2In"/> / single
    /// <see cref="MatVec"/>, so each position's bits are independent of the batch width
    /// k (the duplicated-input-tail contract — see the BatchVerify callers, which fill
    /// past-the-end lanes with a duplicate token routed to a sink).
    /// </summary>
    public static void MatVec4In(
        float* output0, float* output1, float* output2, float* output3,
        byte* weights,
        float* input0, float* input1, float* input2, float* input3,
        int rows, int cols, DType dtype, bool allowQ8 = true)
    {
        switch (dtype)
        {
            case DType.Q4_K:
            {
                // allowQ8: false -- give up the 4-input amortization and fall back to four
                // independent legacy (fully-F32) single-vector dots. See MatVecQ4K's allowQ8 doc.
                if (!allowQ8)
                {
                    MatVecQ4K(output0, weights, input0, rows, cols, allowQ8: false);
                    MatVecQ4K(output1, weights, input1, rows, cols, allowQ8: false);
                    MatVecQ4K(output2, weights, input2, rows, cols, allowQ8: false);
                    MatVecQ4K(output3, weights, input3, rows, cols, allowQ8: false);
                    break;
                }

                int bpr = (cols / 256) * 144;
                int scratchBytes = Q8KSScratchBytes(cols);
                // Four Q8KS scratches (one per input); same stack-alloc discipline as MatVec2In.
                // Pre-quantize all four activations once, then use DotQ4K_Q8KS_4In.
                // This matches the DotQ4K_Q8KS path used by MatVecQ4K/MatVec.
                byte* sc0 = stackalloc byte[scratchBytes];
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                byte* sc3 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8KS(input0, cols, sc0);
                QuantizeRowToQ8KS(input1, cols, sc1);
                QuantizeRowToQ8KS(input2, cols, sc2);
                QuantizeRowToQ8KS(input3, cols, sc3);

                if (rows >= MinRowsForParallel)
                {
                    var w = weights; var s0 = sc0; var s1 = sc1; var s2 = sc2; var s3 = sc3;
                    var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        byte* row = w + (long)r * bpr;
                        DotQ4K_Q8KS_4In(row, s0, s1, s2, s3, c, out float v0, out float v1, out float v2, out float v3);
                        o0[r] = v0; o1[r] = v1; o2[r] = v2; o3[r] = v3;
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        byte* row = weights + (long)r * bpr;
                        DotQ4K_Q8KS_4In(row, sc0, sc1, sc2, sc3, cols, out float v0, out float v1, out float v2, out float v3);
                        output0[r] = v0; output1[r] = v1; output2[r] = v2; output3[r] = v3;
                    }
                }
                break;
            }
            case DType.Q5_K:
            {
                if (Q5KDecodeQ8KActivations)
                {
                    MatVecQ5K_Q8K(output0, weights, input0, rows, cols);
                    MatVecQ5K_Q8K(output1, weights, input1, rows, cols);
                    MatVecQ5K_Q8K(output2, weights, input2, rows, cols);
                    MatVecQ5K_Q8K(output3, weights, input3, rows, cols);
                    break;
                }
                int bpr = (cols / 256) * 176;
                if (rows >= MinRowsForParallel)
                {
                    var w = weights; var i0 = input0; var i1 = input1; var i2 = input2; var i3 = input3;
                    var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        byte* row = w + (long)r * bpr;
                        DotQ5K_4In(row, i0, i1, i2, i3, c, out float s0, out float s1, out float s2, out float s3);
                        o0[r] = s0; o1[r] = s1; o2[r] = s2; o3[r] = s3;
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        byte* row = weights + (long)r * bpr;
                        DotQ5K_4In(row, input0, input1, input2, input3, cols, out float s0, out float s1, out float s2, out float s3);
                        output0[r] = s0; output1[r] = s1; output2[r] = s2; output3[r] = s3;
                    }
                }
                break;
            }
            case DType.Q6_K:
            {
                int bpr = (cols / 256) * 210;
                int scratchBytes = Q8KScratchBytes(cols);
                // One Q8_K scratch per input; same stack-alloc discipline as MatVec2In.
                byte* sc0 = stackalloc byte[scratchBytes];
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                byte* sc3 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input0, cols, sc0);
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                QuantizeRowToQ8K(input3, cols, sc3);

                if (rows >= MinRowsForParallel)
                {
                    var w = weights; var s0 = sc0; var s1 = sc1; var s2 = sc2; var s3 = sc3;
                    var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        byte* row = w + (long)r * bpr;
                        DotQ6K_Q8K_4In(row, s0, s1, s2, s3, c, out float v0, out float v1, out float v2, out float v3);
                        o0[r] = v0; o1[r] = v1; o2[r] = v2; o3[r] = v3;
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        byte* row = weights + (long)r * bpr;
                        DotQ6K_Q8K_4In(row, sc0, sc1, sc2, sc3, cols, out float v0, out float v1, out float v2, out float v3);
                        output0[r] = v0; output1[r] = v1; output2[r] = v2; output3[r] = v3;
                    }
                }
                break;
            }
            case DType.Q3_K:
            {
                // Shared-decode four-input Q3_K, bit-identical to four MatVecQ3K calls.
                int bpr = (cols / 256) * 110;
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc0 = stackalloc byte[scratchBytes];
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                byte* sc3 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input0, cols, sc0);
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                QuantizeRowToQ8K(input3, cols, sc3);

                if (rows >= MinRowsForParallel)
                {
                    var w = weights; var s0 = sc0; var s1 = sc1; var s2 = sc2; var s3 = sc3;
                    var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        DotQ3K_Q8K_4In(w + (long)r * bpr, s0, s1, s2, s3, c, out float v0, out float v1, out float v2, out float v3);
                        o0[r] = v0; o1[r] = v1; o2[r] = v2; o3[r] = v3;
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        DotQ3K_Q8K_4In(weights + (long)r * bpr, sc0, sc1, sc2, sc3, cols, out float v0, out float v1, out float v2, out float v3);
                        output0[r] = v0; output1[r] = v1; output2[r] = v2; output3[r] = v3;
                    }
                }
                break;
            }
            case DType.Q8_0:
            {
                // Same rationale as the MatVec2In Q8_0 case: no expensive unpack to
                // amortize, so four sequential DotQ8_0_Q8_0 per row (each input quantized
                // once up front) -- one weight-row read per four tokens, bit-identical to
                // four single MatVec calls and to DispatchDot4In's Q8_0 fallback (two 2In
                // pairs -> four single dots).
                int bpr = (cols / 32) * 34;
                int scratchBytes = Q8_0ScratchBytes(cols);
                byte* sc0 = stackalloc byte[scratchBytes];
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                byte* sc3 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8_0(input0, cols, sc0);
                QuantizeRowToQ8_0(input1, cols, sc1);
                QuantizeRowToQ8_0(input2, cols, sc2);
                QuantizeRowToQ8_0(input3, cols, sc3);

                if (Avx2.IsSupported && Fma.IsSupported)
                {
                    // One pass over each weight row for all four tokens (bit-identical per token).
                    var w = weights; var s0 = sc0; var s1 = sc1; var s2 = sc2; var s3 = sc3;
                    var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3; int nb = cols / 32;
                    if (rows >= MinRowsForParallel)
                        KernelFor(0, rows, r =>
                            DotQ8_0_Q8_0_4In_Avx2(w + (long)r * bpr, s0, s1, s2, s3, nb, out o0[r], out o1[r], out o2[r], out o3[r]));
                    else
                        for (int r = 0; r < rows; r++)
                            DotQ8_0_Q8_0_4In_Avx2(w + (long)r * bpr, s0, s1, s2, s3, nb, out o0[r], out o1[r], out o2[r], out o3[r]);
                }
                else if (rows >= MinRowsForParallel)
                {
                    var w = weights; var s0 = sc0; var s1 = sc1; var s2 = sc2; var s3 = sc3;
                    var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3; int c = cols;
                    KernelFor(0, rows, r =>
                    {
                        byte* row = w + (long)r * bpr;
                        o0[r] = DotQ8_0_Q8_0(row, s0, c);
                        o1[r] = DotQ8_0_Q8_0(row, s1, c);
                        o2[r] = DotQ8_0_Q8_0(row, s2, c);
                        o3[r] = DotQ8_0_Q8_0(row, s3, c);
                    });
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        byte* row = weights + (long)r * bpr;
                        output0[r] = DotQ8_0_Q8_0(row, sc0, cols);
                        output1[r] = DotQ8_0_Q8_0(row, sc1, cols);
                        output2[r] = DotQ8_0_Q8_0(row, sc2, cols);
                        output3[r] = DotQ8_0_Q8_0(row, sc3, cols);
                    }
                }
                break;
            }
            case DType.Float32:
            {
                var m = (float*)weights;
                MatVecF32(output0, m, input0, rows, cols);
                MatVecF32(output1, m, input1, rows, cols);
                MatVecF32(output2, m, input2, rows, cols);
                MatVecF32(output3, m, input3, rows, cols);
                break;
            }
            case DType.IQ4_XS when cols % 256 == 0 && rows >= MinRowsForParallel:
            {
                // Shared-decode: each IQ4_XS weight group is reconstructed once and applied to all four activations.
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc0 = stackalloc byte[scratchBytes];
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                byte* sc3 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input0, cols, sc0);
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                QuantizeRowToQ8K(input3, cols, sc3);
                var w = weights; var q0 = sc0; var q1 = sc1; var q2 = sc2; var q3 = sc3;
                var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3;
                int c = cols; int bpr = (cols / 256) * 136;
                KernelFor(0, rows, r =>
                {
                    DotIq4Xs_Q8K_4In(w + (long)r * bpr, q0, q1, q2, q3, c, out float v0, out float v1, out float v2, out float v3);
                    o0[r] = v0; o1[r] = v1; o2[r] = v2; o3[r] = v3;
                });
                break;
            }
            case DType.IQ3_XXS when cols % 256 == 0 && rows >= MinRowsForParallel:
            {
                // Shared-decode: each IQ3_XXS weight group is reconstructed once and applied to all four activations.
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc0 = stackalloc byte[scratchBytes];
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                byte* sc3 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input0, cols, sc0);
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                QuantizeRowToQ8K(input3, cols, sc3);
                var w = weights; var q0 = sc0; var q1 = sc1; var q2 = sc2; var q3 = sc3;
                var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3;
                int c = cols; int bpr = (cols / 256) * 98;
                KernelFor(0, rows, r =>
                {
                    DotIq3Xxs_Q8K_4In(w + (long)r * bpr, q0, q1, q2, q3, c, out float v0, out float v1, out float v2, out float v3);
                    o0[r] = v0; o1[r] = v1; o2[r] = v2; o3[r] = v3;
                });
                break;
            }
            case DType.IQ2_S when cols % 256 == 0 && rows >= MinRowsForParallel:
            {
                // Shared-decode: each IQ2_S weight group is reconstructed once and applied to all four activations.
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc0 = stackalloc byte[scratchBytes];
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                byte* sc3 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input0, cols, sc0);
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                QuantizeRowToQ8K(input3, cols, sc3);
                var w = weights; var q0 = sc0; var q1 = sc1; var q2 = sc2; var q3 = sc3;
                var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3;
                int c = cols; int bpr = (cols / 256) * 82;
                KernelFor(0, rows, r =>
                {
                    DotIq2S_Q8K_4In(w + (long)r * bpr, q0, q1, q2, q3, c, out float v0, out float v1, out float v2, out float v3);
                    o0[r] = v0; o1[r] = v1; o2[r] = v2; o3[r] = v3;
                });
                break;
            }
            case DType.IQ3_S when cols % 256 == 0 && rows >= MinRowsForParallel:
            {
                // Shared-decode: each IQ3_S weight group is reconstructed once and applied to all four activations.
                int scratchBytes = Q8KScratchBytes(cols);
                byte* sc0 = stackalloc byte[scratchBytes];
                byte* sc1 = stackalloc byte[scratchBytes];
                byte* sc2 = stackalloc byte[scratchBytes];
                byte* sc3 = stackalloc byte[scratchBytes];
                QuantizeRowToQ8K(input0, cols, sc0);
                QuantizeRowToQ8K(input1, cols, sc1);
                QuantizeRowToQ8K(input2, cols, sc2);
                QuantizeRowToQ8K(input3, cols, sc3);
                var w = weights; var q0 = sc0; var q1 = sc1; var q2 = sc2; var q3 = sc3;
                var o0 = output0; var o1 = output1; var o2 = output2; var o3 = output3;
                int c = cols; int bpr = (cols / 256) * 110;
                KernelFor(0, rows, r =>
                {
                    DotIq3S_Q8K_4In(w + (long)r * bpr, q0, q1, q2, q3, c, out float v0, out float v1, out float v2, out float v3);
                    o0[r] = v0; o1[r] = v1; o2[r] = v2; o3[r] = v3;
                });
                break;
            }
            default:
                // Fallback: two MatVec2In pairs (each falls back per-dtype as needed).
                // Never worse than the prior pairwise path, still correct.
                MatVec2In(output0, output1, weights, input0, input1, rows, cols, dtype);
                MatVec2In(output2, output3, weights, input2, input3, rows, cols, dtype);
                break;
        }
    }

    internal static void MatVecDequantFallback(float* output, byte* weights, float* input,
        int rows, int cols, DType dtype)
    {
        int blockSize = DTypeInfo.BlockSize(dtype);
        int bytesPerBlock = DTypeInfo.BytesPerBlock(dtype);
        int blocksPerRow = cols / blockSize;
        int bytesPerRow = blocksPerRow * bytesPerBlock;

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var inp = input; var outp = output;
            int bpr = bytesPerRow; int c = cols;
            var dt = dtype;
            Parallel.For(0, rows, () =>
                (nint)NativeMemory.Alloc((nuint)(c * sizeof(float))),
                (r, _, bufPtr) =>
                {
                    float* rowBuf = (float*)bufPtr;
                    byte* rowPtr = w + (long)r * bpr;
                    Dequantize.ToFloat32(new ReadOnlySpan<byte>(rowPtr, bpr),
                        new Span<float>(rowBuf, c), dt, c);
                    outp[r] = DotF32(rowBuf, inp, c);
                    return bufPtr;
                },
                bufPtr => NativeMemory.Free((void*)bufPtr)
            );
        }
        else
        {
            float* rowBuf = (float*)NativeMemory.Alloc((nuint)(cols * sizeof(float)));
            try
            {
                for (int r = 0; r < rows; r++)
                {
                    byte* rowPtr = weights + (long)r * bytesPerRow;
                    Dequantize.ToFloat32(new ReadOnlySpan<byte>(rowPtr, bytesPerRow),
                        new Span<float>(rowBuf, cols), dtype, cols);
                    output[r] = DotF32(rowBuf, input, cols);
                }
            }
            finally { NativeMemory.Free(rowBuf); }
        }
    }

    // ================================================================
    //  F32 MatVec
    // ================================================================

    /// <summary>
    /// Opt-in ggml-compatible dot for <see cref="DType.Float16"/> weights: rounds the F32
    /// activation to fp16 (round-trip through <see cref="Half"/>) before multiplying against the
    /// weight, matching ggml's <c>vec_dot_type=GGML_TYPE_F16</c> pairing (<c>ggml_vec_dot_f16</c>
    /// quantizes/rounds the activation to half precision first, not a full-F32 dot). This engine's
    /// default (see <see cref="MatVecDequantFallback"/>) keeps the activation at full F32
    /// precision for strictly better accuracy; enable via <c>STINGRAY_GGML_F16_DOT=1</c> only when
    /// bit-parity comparison against llama.cpp is specifically wanted — see docs/1-correctness/bugstofix.md.
    /// </summary>
    public static readonly bool GgmlF16DotEnabled =
        Environment.GetEnvironmentVariable("STINGRAY_GGML_F16_DOT") == "1";

    public static void MatVecF16GgmlCompat(float* output, byte* weights, float* input, int rows, int cols)
    {
        float* rounded = stackalloc float[cols];
        for (int i = 0; i < cols; i++)
            rounded[i] = (float)(Half)input[i];

        Half* w = (Half*)weights;
        if (rows >= MinRowsForParallel)
        {
            var outp = output; var inp = rounded; var ww = weights; int c = cols;
            KernelFor(0, rows, r =>
            {
                Half* rw = (Half*)(ww + (long)r * c * sizeof(ushort));
                float sum = 0f;
                for (int i = 0; i < c; i++)
                    sum += (float)rw[i] * inp[i];
                outp[r] = sum;
            });
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                Half* rw = w + (long)r * cols;
                float sum = 0f;
                for (int i = 0; i < cols; i++)
                    sum += (float)rw[i] * rounded[i];
                output[r] = sum;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Gemm2x4_AvxFma(
        float* a0, float* a1,
        float* w0, float* w1, float* w2, float* w3,
        int k,
        out float r00, out float r01, out float r02, out float r03,
        out float r10, out float r11, out float r12, out float r13)
    {
        var acc00 = Vector256<float>.Zero;
        var acc01 = Vector256<float>.Zero;
        var acc02 = Vector256<float>.Zero;
        var acc03 = Vector256<float>.Zero;
        var acc10 = Vector256<float>.Zero;
        var acc11 = Vector256<float>.Zero;
        var acc12 = Vector256<float>.Zero;
        var acc13 = Vector256<float>.Zero;

        int i = 0;
        for (; i + 8 <= k; i += 8)
        {
            var va0 = Avx.LoadVector256(a0 + i);
            var va1 = Avx.LoadVector256(a1 + i);

            var vw0 = Avx.LoadVector256(w0 + i);
            acc00 = Fma.MultiplyAdd(va0, vw0, acc00);
            acc10 = Fma.MultiplyAdd(va1, vw0, acc10);

            var vw1 = Avx.LoadVector256(w1 + i);
            acc01 = Fma.MultiplyAdd(va0, vw1, acc01);
            acc11 = Fma.MultiplyAdd(va1, vw1, acc11);

            var vw2 = Avx.LoadVector256(w2 + i);
            acc02 = Fma.MultiplyAdd(va0, vw2, acc02);
            acc12 = Fma.MultiplyAdd(va1, vw2, acc12);

            var vw3 = Avx.LoadVector256(w3 + i);
            acc03 = Fma.MultiplyAdd(va0, vw3, acc03);
            acc13 = Fma.MultiplyAdd(va1, vw3, acc13);
        }

        r00 = HSum256(acc00);
        r01 = HSum256(acc01);
        r02 = HSum256(acc02);
        r03 = HSum256(acc03);
        r10 = HSum256(acc10);
        r11 = HSum256(acc11);
        r12 = HSum256(acc12);
        r13 = HSum256(acc13);

        for (; i < k; i++)
        {
            float s0 = a0[i], s1 = a1[i];
            float val0 = w0[i], val1 = w1[i], val2 = w2[i], val3 = w3[i];
            r00 += s0 * val0; r10 += s1 * val0;
            r01 += s0 * val1; r11 += s1 * val1;
            r02 += s0 * val2; r12 += s1 * val2;
            r03 += s0 * val3; r13 += s1 * val3;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void MatVec1x4_AvxFma(
        float* a0,
        float* w0, float* w1, float* w2, float* w3,
        int k,
        out float r00, out float r01, out float r02, out float r03)
    {
        MatVecF32_4Row(w0, w1, w2, w3, a0, k, out r00, out r01, out r02, out r03);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void MatVecF32_4Row(float* m0, float* m1, float* m2, float* m3, float* x, int cols, out float r0, out float r1, out float r2, out float r3)
    {
        var acc0 = Vector256<float>.Zero;
        var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero;
        var acc3 = Vector256<float>.Zero;

        int i = 0;
        for (; i + 8 <= cols; i += 8)
        {
            var vx = Avx.LoadVector256(x + i);
            acc0 = Fma.MultiplyAdd(Avx.LoadVector256(m0 + i), vx, acc0);
            acc1 = Fma.MultiplyAdd(Avx.LoadVector256(m1 + i), vx, acc1);
            acc2 = Fma.MultiplyAdd(Avx.LoadVector256(m2 + i), vx, acc2);
            acc3 = Fma.MultiplyAdd(Avx.LoadVector256(m3 + i), vx, acc3);
        }

        r0 = HSum256(acc0);
        r1 = HSum256(acc1);
        r2 = HSum256(acc2);
        r3 = HSum256(acc3);

        for (; i < cols; i++)
        {
            float xi = x[i];
            r0 += m0[i] * xi;
            r1 += m1[i] * xi;
            r2 += m2[i] * xi;
            r3 += m3[i] * xi;
        }
    }

    public static void MatVecF32(float* output, float* matrix, float* input, int rows, int cols) =>
        MatVecF32(output, matrix, null, input, rows, cols);

    /// <summary>Rows [start, end) of <see cref="MatVecF32(float*, float*, float*, float*, int, int)"/>'s parallel branch.</summary>
    private static void MatVecF32Chunk(float* output, float* matrix, float* bias, float* input, int cols, int start, int end)
    {
        int r = start;
        if (bias != null)
        {
            for (; r + 4 <= end; r += 4)
            {
                float* m0 = matrix + (long)r * cols;
                float* m1 = matrix + (long)(r + 1) * cols;
                float* m2 = matrix + (long)(r + 2) * cols;
                float* m3 = matrix + (long)(r + 3) * cols;
                MatVecF32_4Row(m0, m1, m2, m3, input, cols, out float r0, out float r1, out float r2, out float r3);
                output[r] = r0 + bias[r];
                output[r + 1] = r1 + bias[r + 1];
                output[r + 2] = r2 + bias[r + 2];
                output[r + 3] = r3 + bias[r + 3];
            }
            for (; r < end; r++)
                output[r] = DotF32(matrix + (long)r * cols, input, cols) + bias[r];
        }
        else
        {
            for (; r + 4 <= end; r += 4)
            {
                float* m0 = matrix + (long)r * cols;
                float* m1 = matrix + (long)(r + 1) * cols;
                float* m2 = matrix + (long)(r + 2) * cols;
                float* m3 = matrix + (long)(r + 3) * cols;
                MatVecF32_4Row(m0, m1, m2, m3, input, cols, out output[r], out output[r + 1], out output[r + 2], out output[r + 3]);
            }
            for (; r < end; r++)
                output[r] = DotF32(matrix + (long)r * cols, input, cols);
        }
    }


    /// <summary>
    /// <see cref="MatVecF32(float*, float*, float*, int, int)"/> for <paramref name="tokens"/> inputs ([tokens][cols] in,
    /// [tokens][rows] out), each output bit-identical to the single call: the same row partition and per-row kernels
    /// (<see cref="MatVecF32Chunk"/>), with a block of tokens run against each chunk so its rows are read once per block
    /// instead of once per token. A 256x2048 F32 router read per token was 1.2 GB of cache traffic per prefill layer.
    /// </summary>
    public static void MatVecF32Multi(float* output, float* matrix, float* input, int tokens, int rows, int cols)
    {
        int numThreads = Math.Min(s_parallelOpts.MaxDegreeOfParallelism, (rows + 63) / 64);
        if (!(Fma.IsSupported && cols >= 32) || numThreads <= 1)
        {
            for (int t = 0; t < tokens; t++) MatVecF32(output + (long)t * rows, matrix, null, input + (long)t * cols, rows, cols);
            return;
        }
        int chunkSize = (rows + numThreads - 1) / numThreads;
        const int TokenBlock = 16;
        int tokenBlocks = (tokens + TokenBlock - 1) / TokenBlock;
        KernelFor(0, numThreads * tokenBlocks, j =>
        {
            int c = j % numThreads, tb = j / numThreads;
            int start = c * chunkSize, end = Math.Min(rows, start + chunkSize);
            int t1 = Math.Min(tokens, (tb + 1) * TokenBlock);
            // Within the chunk, each 4-row group (and the tail rows) runs for every token of the block before moving on.
            int r = start;
            for (; r + 4 <= end; r += 4)
            {
                float* m0 = matrix + (long)r * cols;
                float* m1 = matrix + (long)(r + 1) * cols;
                float* m2 = matrix + (long)(r + 2) * cols;
                float* m3 = matrix + (long)(r + 3) * cols;
                for (int t = tb * TokenBlock; t < t1; t++)
                {
                    float* o = output + (long)t * rows;
                    MatVecF32_4Row(m0, m1, m2, m3, input + (long)t * cols, cols, out o[r], out o[r + 1], out o[r + 2], out o[r + 3]);
                }
            }
            for (; r < end; r++)
                for (int t = tb * TokenBlock; t < t1; t++)
                    output[(long)t * rows + r] = DotF32(matrix + (long)r * cols, input + (long)t * cols, cols);
        });
    }

    public static void MatVecF32(float* output, float* matrix, float* bias, float* input, int rows, int cols)
    {
        if (Fma.IsSupported && cols >= 32)
        {
            int numThreads = Math.Min(s_parallelOpts.MaxDegreeOfParallelism, (rows + 63) / 64);
            if (numThreads > 1)
            {
                int chunkSize = (rows + numThreads - 1) / numThreads;
                KernelFor(0, numThreads, t =>
                    MatVecF32Chunk(output, matrix, bias, input, cols, t * chunkSize, Math.Min(rows, t * chunkSize + chunkSize)));
            }
            else
            {
                int r = 0;
                if (bias != null)
                {
                    for (; r + 4 <= rows; r += 4)
                    {
                        float* m0 = matrix + (long)r * cols;
                        float* m1 = matrix + (long)(r + 1) * cols;
                        float* m2 = matrix + (long)(r + 2) * cols;
                        float* m3 = matrix + (long)(r + 3) * cols;
                        MatVecF32_4Row(m0, m1, m2, m3, input, cols, out float r0, out float r1, out float r2, out float r3);
                        output[r] = r0 + bias[r];
                        output[r + 1] = r1 + bias[r + 1];
                        output[r + 2] = r2 + bias[r + 2];
                        output[r + 3] = r3 + bias[r + 3];
                    }
                    for (; r < rows; r++)
                    {
                        output[r] = DotF32(matrix + (long)r * cols, input, cols) + bias[r];
                    }
                }
                else
                {
                    for (; r + 4 <= rows; r += 4)
                    {
                        float* m0 = matrix + (long)r * cols;
                        float* m1 = matrix + (long)(r + 1) * cols;
                        float* m2 = matrix + (long)(r + 2) * cols;
                        float* m3 = matrix + (long)(r + 3) * cols;
                        MatVecF32_4Row(m0, m1, m2, m3, input, cols, out output[r], out output[r + 1], out output[r + 2], out output[r + 3]);
                    }
                    for (; r < rows; r++)
                    {
                        output[r] = DotF32(matrix + (long)r * cols, input, cols);
                    }
                }
            }
            return;
        }

        if (rows >= MinRowsForParallel)
        {
            var m = matrix; var inp = input; var outp = output; var b = bias;
            KernelFor(0, rows, i =>
            {
                float dot = DotF32(m + (long)i * cols, inp, cols);
                outp[i] = b != null ? dot + b[i] : dot;
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
            {
                float dot = DotF32(matrix + (long)i * cols, input, cols);
                output[i] = bias != null ? dot + bias[i] : dot;
            }
        }
    }

    /// <summary>
    /// Dual-input MatVec: output0 = matrix * input0 and output1 = matrix * input1.
    /// Each row of <paramref name="matrix"/> is read from memory/L3 cache ONCE and multiplied with
    /// both <paramref name="input0"/> and <paramref name="input1"/> simultaneously via <see cref="DotF32_2In"/>.
    /// Halves DDR4/L3 memory read bandwidth during classifier-free guidance (CFG) in diffusion models.
    /// </summary>
    public static void MatVecF32_2In(
        float* output0, float* output1,
        float* matrix,
        float* input0, float* input1,
        int rows, int cols)
    {
        if (rows >= MinRowsForParallel)
        {
            var m = matrix; var i0 = input0; var i1 = input1;
            var o0 = output0; var o1 = output1; int c = cols;
            KernelFor(0, rows, r =>
            {
                float* row = m + (long)r * c;
                DotF32_2In(i0, i1, row, c, out o0[r], out o1[r]);
            });
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                float* row = matrix + (long)r * cols;
                DotF32_2In(input0, input1, row, cols, out output0[r], out output1[r]);
            }
        }
    }


    // ================================================================
    //  Q4_K Fused MatVec
    // ================================================================

    // Iteration 7 (docs/perf-loop-progress.md): runtime toggle for the isolated-microbenchmark-vs-
    // real-CLI A/B on DotQ4K_Wide8, since the isolated microbenchmark gave unreliable/bimodal
    // timings that couldn't be trusted. Not intended to stay -- remove once that A/B is settled.
    internal static readonly bool UseWide8 =
        Environment.GetEnvironmentVariable("STINGRAY_MATVEC_WIDE8") == "1";
    internal static readonly bool LegacyDotQ4K =
        Environment.GetEnvironmentVariable("STINGRAY_LEGACY_DOTQ4K") == "1";

    public static void MatVecQ4K(float* output, byte* weights, float* input, int rows, int cols, bool allowQ8 = true) =>
        MatVecQ4K(output, weights, null, input, rows, cols, allowQ8);

    /// <param name="allowQ8">See <c>QuantizedWeightCache.Linear</c>'s own <c>allowQ8</c> doc
    /// comment (OpenTail.Stingray.Diffusion) for the full rationale. False forces the fully-F32
    /// legacy dot (the same path <c>STINGRAY_LEGACY_DOTQ4K=1</c> forces globally), bypassing this
    /// kernel's default int8-quantized-activation fast path -- needed for diffusion-model
    /// correctness on wide-dynamic-range activations (e.g. SD3.5's timestep/modulation vectors),
    /// where that quantization (validated only for LLM decode perplexity) produces real, large
    /// per-element errors.</param>
    public static void MatVecQ4K(float* output, byte* weights, float* bias, float* input, int rows, int cols, bool allowQ8 = true)
    {
        int bytesPerRow = (cols / 256) * 144;

        if (Avx2.IsSupported && Fma.IsSupported && cols >= 256 && !LegacyDotQ4K && allowQ8)
        {
            int scratchBytes = Q8KSScratchBytes(cols);
            byte* scratch = stackalloc byte[scratchBytes];
            QuantizeRowToQ8KS(input, cols, scratch);

            int numThreads = Math.Min(s_parallelOpts.MaxDegreeOfParallelism, (rows + 63) / 64);
            if (rows >= MinRowsForParallel && numThreads > 1)
            {
                // One row PAIR per iteration, balanced dynamically by Parallel.For, not one static
                // chunk per thread: with static chunks the slowest thread (SMT sibling contention,
                // OS noise) sets the pace of every matvec. Measured 2026-10-01 on Mistral-7B Q4_K_M
                // decode (Ryzen 5700G, 16 thr): 7.5 -> 8.5 t/s; SmolLM2-1.7B ~24 -> ~29, Qwen3-8B
                // ~6.8 -> ~7.6. 2-row chunks beat 4 (8.3) and 8 (8.0). Pairs start on even rows, so
                // the 2Row/1Row split and therefore the results are unchanged.
                var w = weights; var s = scratch; var outp = output; var b = bias; int c = cols;
                KernelFor(0, (rows + 1) / 2, p =>
                {
                    int r = 2 * p;
                    if (r + 1 < rows)
                    {
                        DotQ4K_Q8KS_2Row(w + (long)r * bytesPerRow, w + (long)(r + 1) * bytesPerRow,
                                         s, c, out float o0, out float o1);
                        if (b != null) { o0 += b[r]; o1 += b[r + 1]; }
                        outp[r] = o0; outp[r + 1] = o1;
                    }
                    else
                    {
                        outp[r] = DotQ4K_Q8KS(w + (long)r * bytesPerRow, s, c) + (b != null ? b[r] : 0f);
                    }
                });
                return;
            }

            if (bias != null)
            {
                int r = 0;
                for (; r + 2 <= rows; r += 2)
                {
                    DotQ4K_Q8KS_2Row(weights + (long)r * bytesPerRow, weights + (long)(r + 1) * bytesPerRow,
                                     scratch, cols, out float o0, out float o1);
                    output[r] = o0 + bias[r]; output[r + 1] = o1 + bias[r + 1];
                }
                for (; r < rows; r++)
                    output[r] = DotQ4K_Q8KS(weights + (long)r * bytesPerRow, scratch, cols) + bias[r];
            }
            else
            {
                int r = 0;
                for (; r + 2 <= rows; r += 2)
                {
                    DotQ4K_Q8KS_2Row(weights + (long)r * bytesPerRow, weights + (long)(r + 1) * bytesPerRow,
                                     scratch, cols, out float o0, out float o1);
                    output[r] = o0; output[r + 1] = o1;
                }
                for (; r < rows; r++)
                    output[r] = DotQ4K_Q8KS(weights + (long)r * bytesPerRow, scratch, cols);
            }
            return;
        }

        if (rows >= MinRowsForParallel)
        {
            int numThreads = Math.Min(s_parallelOpts.MaxDegreeOfParallelism, (rows + 63) / 64);
            if (numThreads > 1)
            {
                int chunkSize = (rows + numThreads - 1) / numThreads;
                KernelFor(0, numThreads, t =>
                {
                    int start = t * chunkSize;
                    int end = Math.Min(rows, start + chunkSize);
                    int r = start;
                    if (bias != null)
                    {
                        if (UseWide8)
                        {
                            for (; r < end; r++)
                                output[r] = DotQ4K_Wide8(weights + (long)r * bytesPerRow, input, cols) + bias[r];
                        }
                        else
                        {
                            for (; r + 2 <= end; r += 2)
                            {
                                byte* w0 = weights + (long)r * bytesPerRow;
                                byte* w1 = weights + (long)(r + 1) * bytesPerRow;
                                DotQ4K_2Row(w0, w1, input, cols, out float o0, out float o1);
                                output[r] = o0 + bias[r];
                                output[r + 1] = o1 + bias[r + 1];
                            }
                            for (; r < end; r++)
                            {
                                output[r] = DotQ4K(weights + (long)r * bytesPerRow, input, cols) + bias[r];
                            }
                        }
                    }
                    else
                    {
                        if (UseWide8)
                        {
                            for (; r < end; r++)
                                output[r] = DotQ4K_Wide8(weights + (long)r * bytesPerRow, input, cols);
                        }
                        else
                        {
                            for (; r + 2 <= end; r += 2)
                            {
                                byte* w0 = weights + (long)r * bytesPerRow;
                                byte* w1 = weights + (long)(r + 1) * bytesPerRow;
                                DotQ4K_2Row(w0, w1, input, cols, out float o0, out float o1);
                                output[r] = o0;
                                output[r + 1] = o1;
                            }
                            for (; r < end; r++)
                            {
                                output[r] = DotQ4K(weights + (long)r * bytesPerRow, input, cols);
                            }
                        }
                    }
                });
                return;
            }
        }

        int rSeq = 0;
        if (bias != null)
        {
            if (UseWide8)
            {
                for (; rSeq < rows; rSeq++)
                    output[rSeq] = DotQ4K_Wide8(weights + (long)rSeq * bytesPerRow, input, cols) + bias[rSeq];
            }
            else
            {
                for (; rSeq + 2 <= rows; rSeq += 2)
                {
                    byte* w0 = weights + (long)rSeq * bytesPerRow;
                    byte* w1 = weights + (long)(rSeq + 1) * bytesPerRow;
                    DotQ4K_2Row(w0, w1, input, cols, out float o0, out float o1);
                    output[rSeq] = o0 + bias[rSeq];
                    output[rSeq + 1] = o1 + bias[rSeq + 1];
                }
                for (; rSeq < rows; rSeq++)
                {
                    output[rSeq] = DotQ4K(weights + (long)rSeq * bytesPerRow, input, cols) + bias[rSeq];
                }
            }
        }
        else
        {
            if (UseWide8)
            {
                for (; rSeq < rows; rSeq++)
                    output[rSeq] = DotQ4K_Wide8(weights + (long)rSeq * bytesPerRow, input, cols);
            }
            else
            {
                for (; rSeq + 2 <= rows; rSeq += 2)
                {
                    byte* w0 = weights + (long)rSeq * bytesPerRow;
                    byte* w1 = weights + (long)(rSeq + 1) * bytesPerRow;
                    DotQ4K_2Row(w0, w1, input, cols, out float o0, out float o1);
                    output[rSeq] = o0;
                    output[rSeq + 1] = o1;
                }
                for (; rSeq < rows; rSeq++)
                {
                    output[rSeq] = DotQ4K(weights + (long)rSeq * bytesPerRow, input, cols);
                }
            }
        }
    }

    // ================================================================
    //  Q5_K Fused two-input dot (issue #30) — mirror of DotQ4K_2In for
    //  Q5_K weights (gate/up in 27B-MTP-Q5_K_M).
    // ================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void DotQ5K_2In(byte* row, float* input1, float* input2, int cols,
                                  out float sum1, out float sum2)
    {
        int numBlocks = cols / 256;
        if (Avx512F.IsSupported)
        {
            DotQ5K_2In_Avx512(row, input1, input2, cols, numBlocks, out sum1, out sum2);
            return;
        }
        sum1 = DotQ5K(row, input1, cols);
        sum2 = DotQ5K(row, input2, cols);
    }

    private static void DotQ5K_2In_Avx512(byte* row, float* input1, float* input2,
                                          int cols, int numBlocks,
                                          out float sum1, out float sum2)
    {
        var accLo1 = Vector512<float>.Zero;
        var accHi1 = Vector512<float>.Zero;
        var accLo2 = Vector512<float>.Zero;
        var accHi2 = Vector512<float>.Zero;
        var mask0F = Vector512.Create(0x0F);
        var bit16  = Vector512.Create(16);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 176;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qh = x + 16;
            byte* ql = x + 48;

            int qIdx = 0, scIdx = 0;
            byte u1 = 1, u2 = 2;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);

                var d1     = Vector512.Create(d * sc1);
                var negDm1 = Vector512.Create(-(dmin * m1));
                var d2     = Vector512.Create(d * sc2);
                var negDm2 = Vector512.Create(-(dmin * m2));

                int bo = elemOff + chunk * 64;

                for (int l = 0; l < 32; l += 16)
                {
                    var qlBytes = Vector128.LoadUnsafe(ref *(ql + qIdx + l));
                    var qlInts = Avx512F.ConvertToVector512Int32(qlBytes);
                    var qhBytes = Vector128.LoadUnsafe(ref *(qh + l));
                    var qhInts = Avx512F.ConvertToVector512Int32(qhBytes);

                    // Low nibble + high bit u1 → q5Lo
                    var loNib = Avx512F.And(qlInts, mask0F);
                    var hLoMask = Avx512F.And(qhInts, Vector512.Create((int)u1));
                    var hLo = Avx512F.And(
                        Avx512F.CompareGreaterThan(hLoMask, Vector512<int>.Zero).AsInt32(),
                        bit16);
                    var q5Lo = Avx512F.Add(loNib, hLo);
                    var deqLo = Avx512F.FusedMultiplyAdd(d1, Avx512F.ConvertToVector512Single(q5Lo), negDm1);
                    accLo1 = Avx512F.FusedMultiplyAdd(deqLo,
                                Vector512.LoadUnsafe(ref *(input1 + bo + l)), accLo1);
                    accLo2 = Avx512F.FusedMultiplyAdd(deqLo,
                                Vector512.LoadUnsafe(ref *(input2 + bo + l)), accLo2);

                    // High nibble + high bit u2 → q5Hi
                    var hiNib = Avx512F.And(Avx512F.ShiftRightLogical(qlInts, 4), mask0F);
                    var hHiMask = Avx512F.And(qhInts, Vector512.Create((int)u2));
                    var hHi = Avx512F.And(
                        Avx512F.CompareGreaterThan(hHiMask, Vector512<int>.Zero).AsInt32(),
                        bit16);
                    var q5Hi = Avx512F.Add(hiNib, hHi);
                    var deqHi = Avx512F.FusedMultiplyAdd(d2, Avx512F.ConvertToVector512Single(q5Hi), negDm2);
                    accHi1 = Avx512F.FusedMultiplyAdd(deqHi,
                                Vector512.LoadUnsafe(ref *(input1 + bo + 32 + l)), accHi1);
                    accHi2 = Avx512F.FusedMultiplyAdd(deqHi,
                                Vector512.LoadUnsafe(ref *(input2 + bo + 32 + l)), accHi2);
                }

                qIdx += 32;
                scIdx += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
            elemOff += 256;
        }

        sum1 = HSum512(Avx512F.Add(accLo1, accHi1));
        sum2 = HSum512(Avx512F.Add(accLo2, accHi2));
    }

    // ================================================================
    //  Q4_K Fused two-input dot (issue #30) — decode each block ONCE
    //  in registers and dot against TWO inputs in the same loop pass.
    //  Halves both the dequant work AND the weight L2/DRAM reads vs
    //  two sequential DotQ4K calls — the actual bandwidth win that
    //  MatVec2In can't get from naive double-dispatch alone.
    // ================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void DotQ4K_2In(byte* row, float* input1, float* input2, int cols,
                                  out float sum1, out float sum2)
    {
        int numBlocks = cols / 256;

        if (Avx512F.IsSupported)
        {
            DotQ4K_2In_Avx512(row, input1, input2, cols, numBlocks, out sum1, out sum2);
            return;
        }
        // Fallback: two scalar/AVX2 dots (cache-friendly but no fused-dequant win).
        sum1 = DotQ4K(row, input1, cols);
        sum2 = DotQ4K(row, input2, cols);
    }

    private static void DotQ4K_2In_Avx512(byte* row, float* input1, float* input2,
                                          int cols, int numBlocks,
                                          out float sum1, out float sum2)
    {
        // Four accumulators: lo/hi nibble × input1/input2.
        var accLo1 = Vector512<float>.Zero;
        var accHi1 = Vector512<float>.Zero;
        var accLo2 = Vector512<float>.Zero;
        var accHi2 = Vector512<float>.Zero;
        var mask0F = Vector512.Create(0x0F);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 144;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qs = x + 16;

            int qIdx = 0;
            int scIdx = 0;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);

                var d1     = Vector512.Create(d * sc1);
                var negDm1 = Vector512.Create(-(dmin * m1));
                var d2     = Vector512.Create(d * sc2);
                var negDm2 = Vector512.Create(-(dmin * m2));

                int bo = elemOff + chunk * 64;

                for (int l = 0; l < 32; l += 16)
                {
                    // Single byte→int load shared by both inputs.
                    var bytes16 = Vector128.LoadUnsafe(ref *(qs + qIdx + l));
                    var ints = Avx512F.ConvertToVector512Int32(bytes16);

                    // Lower nibble: dequant once.
                    var lo = Avx512F.And(ints, mask0F);
                    var deqLo = Avx512F.FusedMultiplyAdd(d1, Avx512F.ConvertToVector512Single(lo), negDm1);
                    // FMA against both inputs.
                    accLo1 = Avx512F.FusedMultiplyAdd(deqLo,
                                Vector512.LoadUnsafe(ref *(input1 + bo + l)), accLo1);
                    accLo2 = Avx512F.FusedMultiplyAdd(deqLo,
                                Vector512.LoadUnsafe(ref *(input2 + bo + l)), accLo2);

                    // Upper nibble: dequant once.
                    var hi = Avx512F.And(Avx512F.ShiftRightLogical(ints, 4), mask0F);
                    var deqHi = Avx512F.FusedMultiplyAdd(d2, Avx512F.ConvertToVector512Single(hi), negDm2);
                    accHi1 = Avx512F.FusedMultiplyAdd(deqHi,
                                Vector512.LoadUnsafe(ref *(input1 + bo + 32 + l)), accHi1);
                    accHi2 = Avx512F.FusedMultiplyAdd(deqHi,
                                Vector512.LoadUnsafe(ref *(input2 + bo + 32 + l)), accHi2);
                }

                qIdx += 32;
                scIdx += 2;
            }
            elemOff += 256;
        }

        sum1 = HSum512(Avx512F.Add(accLo1, accHi1));
        sum2 = HSum512(Avx512F.Add(accLo2, accHi2));
    }

    // ================================================================
    //  Q4_K Fused four-input dot (issue #114) — register-tiled extension
    //  of DotQ4K_2In: decode each block ONCE and FMA against FOUR inputs
    //  in the same pass. Amortizes the nibble unpack decode/4 instead of
    //  decode/2. Each input's lo/hi accumulators follow the single-input
    //  order exactly, so the result is bit-identical to four DotQ4K calls.
    // ================================================================

    public static void DotQ4K_4In(byte* row,
        float* input0, float* input1, float* input2, float* input3, int cols,
        out float sum0, out float sum1, out float sum2, out float sum3)
    {
        int numBlocks = cols / 256;

        if (Avx512F.IsSupported)
        {
            DotQ4K_4In_Avx512(row, input0, input1, input2, input3, numBlocks,
                out sum0, out sum1, out sum2, out sum3);
            return;
        }
        // Fallback: four single dots (no fused-dequant win, still correct).
        sum0 = DotQ4K(row, input0, cols);
        sum1 = DotQ4K(row, input1, cols);
        sum2 = DotQ4K(row, input2, cols);
        sum3 = DotQ4K(row, input3, cols);
    }

    private static void DotQ4K_4In_Avx512(byte* row,
        float* input0, float* input1, float* input2, float* input3, int numBlocks,
        out float sum0, out float sum1, out float sum2, out float sum3)
    {
        // Two accumulators (lo/hi nibble) per input.
        var accLo0 = Vector512<float>.Zero; var accHi0 = Vector512<float>.Zero;
        var accLo1 = Vector512<float>.Zero; var accHi1 = Vector512<float>.Zero;
        var accLo2 = Vector512<float>.Zero; var accHi2 = Vector512<float>.Zero;
        var accLo3 = Vector512<float>.Zero; var accHi3 = Vector512<float>.Zero;
        var mask0F = Vector512.Create(0x0F);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 144;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qs = x + 16;

            int qIdx = 0;
            int scIdx = 0;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);

                var d1     = Vector512.Create(d * sc1);
                var negDm1 = Vector512.Create(-(dmin * m1));
                var d2     = Vector512.Create(d * sc2);
                var negDm2 = Vector512.Create(-(dmin * m2));

                int bo = elemOff + chunk * 64;

                for (int l = 0; l < 32; l += 16)
                {
                    // Single byte→int load shared by all inputs.
                    var bytes16 = Vector128.LoadUnsafe(ref *(qs + qIdx + l));
                    var ints = Avx512F.ConvertToVector512Int32(bytes16);

                    // Lower nibble: dequant once, FMA against all four inputs.
                    var lo = Avx512F.And(ints, mask0F);
                    var deqLo = Avx512F.FusedMultiplyAdd(d1, Avx512F.ConvertToVector512Single(lo), negDm1);
                    accLo0 = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input0 + bo + l)), accLo0);
                    accLo1 = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input1 + bo + l)), accLo1);
                    accLo2 = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input2 + bo + l)), accLo2);
                    accLo3 = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input3 + bo + l)), accLo3);

                    // Upper nibble: dequant once, FMA against all four inputs.
                    var hi = Avx512F.And(Avx512F.ShiftRightLogical(ints, 4), mask0F);
                    var deqHi = Avx512F.FusedMultiplyAdd(d2, Avx512F.ConvertToVector512Single(hi), negDm2);
                    accHi0 = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input0 + bo + 32 + l)), accHi0);
                    accHi1 = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input1 + bo + 32 + l)), accHi1);
                    accHi2 = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input2 + bo + 32 + l)), accHi2);
                    accHi3 = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input3 + bo + 32 + l)), accHi3);
                }

                qIdx += 32;
                scIdx += 2;
            }
            elemOff += 256;
        }

        sum0 = HSum512(Avx512F.Add(accLo0, accHi0));
        sum1 = HSum512(Avx512F.Add(accLo1, accHi1));
        sum2 = HSum512(Avx512F.Add(accLo2, accHi2));
        sum3 = HSum512(Avx512F.Add(accLo3, accHi3));
    }

    // ================================================================
    //  Q5_K Fused four-input dot (issue #209) — register-tiled extension
    //  of DotQ5K_2In: decode each block ONCE and FMA against FOUR inputs.
    //  Each input's lo/hi accumulator chain matches the single-input order
    //  exactly, so the result is bit-identical to four DotQ5K calls.
    // ================================================================

    public static void DotQ5K_4In(byte* row,
        float* input0, float* input1, float* input2, float* input3, int cols,
        out float sum0, out float sum1, out float sum2, out float sum3)
    {
        int numBlocks = cols / 256;

        if (Avx512F.IsSupported)
        {
            DotQ5K_4In_Avx512(row, input0, input1, input2, input3, numBlocks,
                out sum0, out sum1, out sum2, out sum3);
            return;
        }
        sum0 = DotQ5K(row, input0, cols);
        sum1 = DotQ5K(row, input1, cols);
        sum2 = DotQ5K(row, input2, cols);
        sum3 = DotQ5K(row, input3, cols);
    }

    private static void DotQ5K_4In_Avx512(byte* row,
        float* input0, float* input1, float* input2, float* input3, int numBlocks,
        out float sum0, out float sum1, out float sum2, out float sum3)
    {
        var accLo0 = Vector512<float>.Zero; var accHi0 = Vector512<float>.Zero;
        var accLo1 = Vector512<float>.Zero; var accHi1 = Vector512<float>.Zero;
        var accLo2 = Vector512<float>.Zero; var accHi2 = Vector512<float>.Zero;
        var accLo3 = Vector512<float>.Zero; var accHi3 = Vector512<float>.Zero;
        var mask0F = Vector512.Create(0x0F);
        var bit16  = Vector512.Create(16);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 176;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qh = x + 16;
            byte* ql = x + 48;

            int qIdx = 0, scIdx = 0;
            byte u1 = 1, u2 = 2;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);

                var d1     = Vector512.Create(d * sc1);
                var negDm1 = Vector512.Create(-(dmin * m1));
                var d2     = Vector512.Create(d * sc2);
                var negDm2 = Vector512.Create(-(dmin * m2));

                int bo = elemOff + chunk * 64;

                for (int l = 0; l < 32; l += 16)
                {
                    var qlBytes = Vector128.LoadUnsafe(ref *(ql + qIdx + l));
                    var qlInts = Avx512F.ConvertToVector512Int32(qlBytes);
                    var qhBytes = Vector128.LoadUnsafe(ref *(qh + l));
                    var qhInts = Avx512F.ConvertToVector512Int32(qhBytes);

                    // Low nibble + high bit u1 → q5Lo, dequant once.
                    var loNib = Avx512F.And(qlInts, mask0F);
                    var hLoMask = Avx512F.And(qhInts, Vector512.Create((int)u1));
                    var hLo = Avx512F.And(
                        Avx512F.CompareGreaterThan(hLoMask, Vector512<int>.Zero).AsInt32(),
                        bit16);
                    var q5Lo = Avx512F.Add(loNib, hLo);
                    var deqLo = Avx512F.FusedMultiplyAdd(d1, Avx512F.ConvertToVector512Single(q5Lo), negDm1);
                    accLo0 = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input0 + bo + l)), accLo0);
                    accLo1 = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input1 + bo + l)), accLo1);
                    accLo2 = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input2 + bo + l)), accLo2);
                    accLo3 = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input3 + bo + l)), accLo3);

                    // High nibble + high bit u2 → q5Hi, dequant once.
                    var hiNib = Avx512F.And(Avx512F.ShiftRightLogical(qlInts, 4), mask0F);
                    var hHiMask = Avx512F.And(qhInts, Vector512.Create((int)u2));
                    var hHi = Avx512F.And(
                        Avx512F.CompareGreaterThan(hHiMask, Vector512<int>.Zero).AsInt32(),
                        bit16);
                    var q5Hi = Avx512F.Add(hiNib, hHi);
                    var deqHi = Avx512F.FusedMultiplyAdd(d2, Avx512F.ConvertToVector512Single(q5Hi), negDm2);
                    accHi0 = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input0 + bo + 32 + l)), accHi0);
                    accHi1 = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input1 + bo + 32 + l)), accHi1);
                    accHi2 = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input2 + bo + 32 + l)), accHi2);
                    accHi3 = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input3 + bo + 32 + l)), accHi3);
                }

                qIdx += 32;
                scIdx += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
            elemOff += 256;
        }

        sum0 = HSum512(Avx512F.Add(accLo0, accHi0));
        sum1 = HSum512(Avx512F.Add(accLo1, accHi1));
        sum2 = HSum512(Avx512F.Add(accLo2, accHi2));
        sum3 = HSum512(Avx512F.Add(accLo3, accHi3));
    }

    // ================================================================
    //  Q6_K Fused MatVec
    // ================================================================

    public static void MatVecQ6K(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 256) * 210;
        int scratchBytes = Q8KScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8K(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ6K_Q8K(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ6K_Q8K(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    // ================================================================
    //  F32 Dot Product  (4-way unrolled FMA)
    // ================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    /// <summary>
    /// Four F32 dot products sharing one right-hand vector: <c>s[k] = dot(a[k], b)</c>.
    /// </summary>
    /// <remarks>
    /// <para>Written for prefill attention's score phase, which computes Q·K as one independent
    /// <see cref="DotF32"/> per (query token, KV position) pair — at 2431 tokens that is on the
    /// order of 10^8 dots per layer, each ending in its own horizontal reduction.</para>
    ///
    /// <para>Two savings over four <see cref="DotF32"/> calls:</para>
    /// <list type="number">
    /// <item><b>One pass over <paramref name="b"/> instead of four.</b> The key vector is loaded
    /// once and consumed by all four accumulators — the same amortisation the quantised
    /// <c>*_4In</c> kernels already get, which attention never had.</item>
    /// <item><b>One batched horizontal reduction instead of four.</b> Three <c>HorizontalAdd</c>s
    /// plus a lane fold produce all four sums, against ~4x that for four separate reductions. At
    /// headDim 64 the dot is only 8 vector FMAs, so the reduction is a large fraction of the work
    /// — this is the dominant term, not the loads.</item>
    /// </list>
    ///
    /// <para><b>CURRENTLY UNUSED — read before wiring it in.</b> It was measured in
    /// <c>PrefillCoreAttention</c> on 2026-08-02 and reverted, for two reasons:</para>
    /// <list type="number">
    /// <item><b>Worth less than expected.</b> ~6% of attention time, ~2% end-to-end. The score
    /// phase is not attention's bottleneck; the weighted-V accumulation is, because it does a
    /// read-modify-write of the whole output head per (token, KV position) while the score phase
    /// writes one float.</item>
    /// <item><b>It creates a numerics boundary.</b> This kernel sums with one accumulator over
    /// 8-element strides; <see cref="DotF32"/> uses four accumulators over 32-element strides. The
    /// results differ in the last bits. Because a 4-wide kernel can only cover <c>t + 4 &lt;= tn</c>,
    /// the tile remainder falls back to <see cref="DotF32"/> — so a token's arithmetic depends on
    /// how many tokens share its tile, hence on N, and chunked vs unchunked prefill of the same
    /// prompt disagree. Four <c>ContinuousBatchingTests</c> caught it.</item>
    /// </list>
    /// <para>To use it, every token must go through one kernel — either pad the tile remainder, or
    /// make this bit-identical to <see cref="DotF32"/> (which needs 4 accumulators per input, 16
    /// YMM registers, and separate reductions — removing most of the saving). Given the 2% ceiling,
    /// neither is currently worth it. Kept because it is correct, and because a restructured
    /// attention that batches uniformly could use it.</para>
    /// </remarks>
    /// <summary>
    /// Computes two simultaneous dot products with the SAME vector <paramref name="b"/>:
    /// <c>s0 = dot(a0, b)</c> and <c>s1 = dot(a1, b)</c>. Vector <paramref name="b"/> is loaded
    /// from memory into an AVX2 register once and multiplied into both accumulator streams in the
    /// same iteration. Used for classifier-free guidance (CFG batching: cond and uncond against the
    /// same model weight row) and multi-stream AR attention.
    /// </summary>
    public static void DotF32_2In(float* a0, float* a1, float* b, int n,
        out float s0, out float s1)
    {
        if (Fma.IsSupported && n >= 8)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;

            int i = 0;
            for (; i + 8 <= n; i += 8)
            {
                var vb = Avx.LoadVector256(b + i);          // loaded once, used two times
                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a0 + i), vb, acc0);
                acc1 = Fma.MultiplyAdd(Avx.LoadVector256(a1 + i), vb, acc1);
            }

            s0 = HSum256(acc0);
            s1 = HSum256(acc1);

            for (; i < n; i++)
            {
                float bv = b[i];
                s0 += a0[i] * bv;
                s1 += a1[i] * bv;
            }
            return;
        }

        s0 = DotF32(a0, b, n);
        s1 = DotF32(a1, b, n);
    }

    public static void DotF32_4In(float* a0, float* a1, float* a2, float* a3, float* b, int n,
        out float s0, out float s1, out float s2, out float s3)
    {
        if (Fma.IsSupported && n >= 8)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;

            int i = 0;
            for (; i + 8 <= n; i += 8)
            {
                var vb = Avx.LoadVector256(b + i);          // loaded once, used four times
                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a0 + i), vb, acc0);
                acc1 = Fma.MultiplyAdd(Avx.LoadVector256(a1 + i), vb, acc1);
                acc2 = Fma.MultiplyAdd(Avx.LoadVector256(a2 + i), vb, acc2);
                acc3 = Fma.MultiplyAdd(Avx.LoadVector256(a3 + i), vb, acc3);
            }

            // Batched 4-way reduction: hadd(acc0,acc1) and hadd(acc2,acc3) pair the lanes, a third
            // hadd interleaves them to [s0 s1 s2 s3 | s0 s1 s2 s3], and folding the two 128-bit
            // halves completes all four sums at once.
            var t01 = Avx.HorizontalAdd(acc0, acc1);
            var t23 = Avx.HorizontalAdd(acc2, acc3);
            var t = Avx.HorizontalAdd(t01, t23);
            var sums = Sse.Add(t.GetLower(), t.GetUpper());

            s0 = sums.GetElement(0); s1 = sums.GetElement(1);
            s2 = sums.GetElement(2); s3 = sums.GetElement(3);

            for (; i < n; i++)
            {
                float bv = b[i];
                s0 += a0[i] * bv; s1 += a1[i] * bv; s2 += a2[i] * bv; s3 += a3[i] * bv;
            }
            return;
        }

        s0 = DotF32(a0, b, n); s1 = DotF32(a1, b, n);
        s2 = DotF32(a2, b, n); s3 = DotF32(a3, b, n);
    }

    public static float DotF32(float* a, float* b, int n)
    {
        if (Fma.IsSupported && n >= 32)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;

            int i = 0;
            for (; i + 32 <= n; i += 32)
            {
                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc0);
                acc1 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), acc1);
                acc2 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), acc2);
                acc3 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), acc3);
            }
            acc0 = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));

            for (; i + 8 <= n; i += 8)
                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc0);

            float sum = HSum256(acc0);
            for (; i < n; i++) sum += a[i] * b[i];
            return sum;
        }

        {
            float sum = 0;
            for (int i = 0; i < n; i++) sum += a[i] * b[i];
            return sum;
        }
    }

    /// <summary>
    /// Widens 8 BF16 values to F32. BF16 is the top half of an F32, so this is a zero-extend to
    /// 32-bit lanes plus a 16-bit left shift — no F16C, which .NET does not expose anyway.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> WidenBf16(ushort* p) =>
        Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(Sse2.LoadVector128((short*)p)), 16).AsSingle();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float WidenBf16(ushort v) => BitConverter.UInt32BitsToSingle((uint)v << 16);

    /// <summary>
    /// <see cref="DotF32"/> where <paramref name="b"/> is a BF16 KV-cache row, widened on load.
    /// </summary>
    /// <remarks>
    /// <para>The accumulator layout — four <see cref="Vector256{T}"/> partials over 32-wide steps,
    /// then the pairwise tree, then an 8-wide tail, then scalars — is a deliberate copy of
    /// <see cref="DotF32"/>. Summation order determines the result in floating point, so keeping
    /// the two identical means the F32 and BF16 stores differ only by the stored values' precision
    /// and not by the reduction, which is what makes an A/B between them interpretable.</para>
    ///
    /// <para>This is where the KV bandwidth win is realised: the loads are half as wide, and decode
    /// is memory-bound (see <c>PagedKvCache.s_kvBf16Store</c>).</para>
    /// </remarks>
    public static float DotF32Bf16(float* a, ushort* b, int n)
    {
        if (Avx2.IsSupported && Fma.IsSupported && n >= 32)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;

            int i = 0;
            for (; i + 32 <= n; i += 32)
            {
                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a + i), WidenBf16(b + i), acc0);
                acc1 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 8), WidenBf16(b + i + 8), acc1);
                acc2 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 16), WidenBf16(b + i + 16), acc2);
                acc3 = Fma.MultiplyAdd(Avx.LoadVector256(a + i + 24), WidenBf16(b + i + 24), acc3);
            }
            acc0 = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));

            for (; i + 8 <= n; i += 8)
                acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a + i), WidenBf16(b + i), acc0);

            float sum = HSum256(acc0);
            for (; i < n; i++) sum += a[i] * WidenBf16(b[i]);
            return sum;
        }

        {
            float sum = 0;
            for (int i = 0; i < n; i++) sum += a[i] * WidenBf16(b[i]);
            return sum;
        }
    }

    /// <summary>Widens <paramref name="n"/> BF16 values to F32.</summary>
    /// <remarks>
    /// Use this only where the widened buffer is consumed MANY times — Flash-64 packs a 64x64 tile
    /// and then feeds it to a GEMM, so the cost amortises 64-fold and the F32 microkernels
    /// downstream stay untouched. For a streaming read consumed once, use <see cref="DotF32Bf16"/>
    /// instead: widening to scratch first was measured to lose the entire bandwidth win there
    /// (it is 25% SLOWER in-cache), because the extra store/reload pass costs what halving the
    /// DRAM traffic saves.
    /// </remarks>
    public static void WidenBf16ToF32(ushort* src, float* dst, int n)
    {
        int d = 0;
        if (Avx2.IsSupported)
            for (; d + 8 <= n; d += 8) Avx.Store(dst + d, WidenBf16(src + d));
        for (; d < n; d++) dst[d] = WidenBf16(src[d]);
    }

    /// <summary>Widens one BF16 value to F32 — the top-half-of-an-F32 shift.</summary>
    public static float Bf16ToF32(ushort v) => WidenBf16(v);

    /// <summary>
    /// <c>dst[d] += w * widen(v[d])</c> for <paramref name="n"/> elements — the weighted-V
    /// accumulation of attention against a BF16 value row.
    /// </summary>
    public static void AccumulateScaledBf16(float* dst, ushort* v, float w, int n)
    {
        int d = 0;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
        {
            var wv = Vector256.Create(w);
            for (; d + 8 <= n; d += 8)
                Avx.Store(dst + d, Fma.MultiplyAdd(wv, WidenBf16(v + d), Avx.LoadVector256(dst + d)));
        }
        for (; d < n; d++) dst[d] += w * WidenBf16(v[d]);
    }

    // ================================================================
    //  Q4_K Fused Dequant-Dot  (one row)
    // ================================================================

    public static float DotQ4K(byte* row, float* input, int cols)
    {
        int numBlocks = cols / 256;

        if (Avx512F.IsSupported)
            return DotQ4K_Avx512(row, input, cols, numBlocks);

        if (!Fma.IsSupported)
            return DotQ4K_Scalar(row, input, cols);

        // Two independent accumulators to break FMA dependency chains
        var accLo = Vector256<float>.Zero;
        var accHi = Vector256<float>.Zero;
        var mask0F = Vector256.Create(0x0F);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 144;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qs = x + 16;

            int qIdx = 0;
            int scIdx = 0;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);

                var d1 = Vector256.Create(d * sc1);
                var negDm1 = Vector256.Create(-(dmin * m1));
                var d2 = Vector256.Create(d * sc2);
                var negDm2 = Vector256.Create(-(dmin * m2));

                int bo = elemOff + chunk * 64;

                // Interleaved: process both nibbles from same bytes, into separate accumulators
                for (int l = 0; l < 32; l += 8)
                {
                    var bytes = LoadBytes8(qs + qIdx + l);
                    var ints = Avx2.ConvertToVector256Int32(bytes);

                    // Lower nibble → accLo
                    var lo = Avx2.And(ints, mask0F);
                    var deqLo = Fma.MultiplyAdd(d1, Avx.ConvertToVector256Single(lo), negDm1);
                    accLo = Fma.MultiplyAdd(deqLo, Avx.LoadVector256(input + bo + l), accLo);

                    // Upper nibble → accHi (independent chain)
                    var hi = Avx2.And(Avx2.ShiftRightLogical(ints, 4), mask0F);
                    var deqHi = Fma.MultiplyAdd(d2, Avx.ConvertToVector256Single(hi), negDm2);
                    accHi = Fma.MultiplyAdd(deqHi, Avx.LoadVector256(input + bo + 32 + l), accHi);
                }

                qIdx += 32;
                scIdx += 2;
            }
            elemOff += 256;
        }

        return HSum256(Avx.Add(accLo, accHi));
    }

    /// <summary>
    /// perf-loop-progress.md iteration 24 (Next-up item 4, "memory-level parallelism / grouped
    /// kernel for batched GEMM"): same algorithm and accumulator structure as <see cref="DotQ4K"/>,
    /// but processes TWO weight rows against the same input vector in one call, sharing every
    /// <c>Avx.LoadVector256(input + ...)</c> load between both rows' FMA chains instead of the
    /// caller re-loading the same input bytes once per <see cref="DotQ4K"/> call. Same math, same
    /// accumulation membership per row as calling <see cref="DotQ4K"/> twice -- verified bit-
    /// identical against that in <c>DotQ4K_2RowSeamTests</c> (not just close/tolerance, since the
    /// operation order per row is unchanged, only the input load is shared).
    /// </summary>
    public static void DotQ4K_2Row(byte* row0, byte* row1, float* input, int cols, out float out0, out float out1)
    {
        int numBlocks = cols / 256;
        if (!Fma.IsSupported)
        {
            out0 = DotQ4K_Scalar(row0, input, cols);
            out1 = DotQ4K_Scalar(row1, input, cols);
            return;
        }

        var accLo0 = Vector256<float>.Zero;
        var accHi0 = Vector256<float>.Zero;
        var accLo1 = Vector256<float>.Zero;
        var accHi1 = Vector256<float>.Zero;
        var mask0F = Vector256.Create(0x0F);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x0 = row0 + b * 144;
            byte* x1 = row1 + b * 144;
            float d0 = HalfConv.ToFloat(x0);
            float dmin0 = HalfConv.ToFloat(x0 + 2);
            float d1v = HalfConv.ToFloat(x1);
            float dmin1 = HalfConv.ToFloat(x1 + 2);
            byte* sc0 = x0 + 4; byte* qs0 = x0 + 16;
            byte* sc1 = x1 + 4; byte* qs1 = x1 + 16;

            int qIdx = 0;
            int scIdx = 0;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc0, out byte r0sc1, out byte r0m1);
                GetScaleMinK4(scIdx + 1, sc0, out byte r0sc2, out byte r0m2);
                GetScaleMinK4(scIdx, sc1, out byte r1sc1, out byte r1m1);
                GetScaleMinK4(scIdx + 1, sc1, out byte r1sc2, out byte r1m2);

                var r0d1 = Vector256.Create(d0 * r0sc1);
                var r0negDm1 = Vector256.Create(-(dmin0 * r0m1));
                var r0d2 = Vector256.Create(d0 * r0sc2);
                var r0negDm2 = Vector256.Create(-(dmin0 * r0m2));
                var r1d1 = Vector256.Create(d1v * r1sc1);
                var r1negDm1 = Vector256.Create(-(dmin1 * r1m1));
                var r1d2 = Vector256.Create(d1v * r1sc2);
                var r1negDm2 = Vector256.Create(-(dmin1 * r1m2));

                int bo = elemOff + chunk * 64;

                for (int l = 0; l < 32; l += 8)
                {
                    var inLo = Avx.LoadVector256(input + bo + l);
                    var inHi = Avx.LoadVector256(input + bo + 32 + l);

                    var bytes0 = LoadBytes8(qs0 + qIdx + l);
                    var ints0 = Avx2.ConvertToVector256Int32(bytes0);
                    var lo0 = Avx2.And(ints0, mask0F);
                    var deqLo0 = Fma.MultiplyAdd(r0d1, Avx.ConvertToVector256Single(lo0), r0negDm1);
                    accLo0 = Fma.MultiplyAdd(deqLo0, inLo, accLo0);
                    var hi0 = Avx2.And(Avx2.ShiftRightLogical(ints0, 4), mask0F);
                    var deqHi0 = Fma.MultiplyAdd(r0d2, Avx.ConvertToVector256Single(hi0), r0negDm2);
                    accHi0 = Fma.MultiplyAdd(deqHi0, inHi, accHi0);

                    var bytes1 = LoadBytes8(qs1 + qIdx + l);
                    var ints1 = Avx2.ConvertToVector256Int32(bytes1);
                    var lo1 = Avx2.And(ints1, mask0F);
                    var deqLo1 = Fma.MultiplyAdd(r1d1, Avx.ConvertToVector256Single(lo1), r1negDm1);
                    accLo1 = Fma.MultiplyAdd(deqLo1, inLo, accLo1);
                    var hi1 = Avx2.And(Avx2.ShiftRightLogical(ints1, 4), mask0F);
                    var deqHi1 = Fma.MultiplyAdd(r1d2, Avx.ConvertToVector256Single(hi1), r1negDm2);
                    accHi1 = Fma.MultiplyAdd(deqHi1, inHi, accHi1);
                }

                qIdx += 32;
                scIdx += 2;
            }
            elemOff += 256;
        }

        out0 = HSum256(Avx.Add(accLo0, accHi0));
        out1 = HSum256(Avx.Add(accLo1, accHi1));
    }

    /// <summary>
    /// Same algorithm as <see cref="DotQ4K"/>'s AVX2 path, widened from 2 independent FMA
    /// accumulators to 8 (perf-loop-progress.md iteration 7, from an external review's
    /// observation): Zen3's <c>vfmadd231ps</c> is 4-cycle latency, 2/cycle throughput, so
    /// saturating both FMA ports needs ~8 independent accumulator chains in flight, not 2 --
    /// the original's <c>l</c> loop (4 iterations per chunk) serializes all 4 into the SAME
    /// accLo/accHi register across every chunk and every block, one long dependency chain each,
    /// not 8 short independent ones. Splits the 4 `l` sub-iterations into 4 separate lo
    /// accumulators and 4 separate hi accumulators (8 total), each only ever written by ONE of
    /// the 4 `l` positions across every chunk/block -- a genuinely independent chain per
    /// accumulator, 4x shorter than before. Same math, same accumulation membership, different
    /// grouping -- floating-point addition is not associative, so the final sum can differ from
    /// <see cref="DotQ4K"/>'s by a ULP-level amount; verified against a hand-computed scalar
    /// reference (not against DotQ4K) and cross-checked for close agreement with DotQ4K on
    /// random data as a secondary sanity net, per this codebase's established discipline.
    /// </summary>
    public static float DotQ4K_Wide8(byte* row, float* input, int cols)
    {
        int numBlocks = cols / 256;
        if (!Fma.IsSupported || !Avx2.IsSupported)
            return DotQ4K_Scalar(row, input, cols);

        var accLo0 = Vector256<float>.Zero;
        var accLo1 = Vector256<float>.Zero;
        var accLo2 = Vector256<float>.Zero;
        var accLo3 = Vector256<float>.Zero;
        var accHi0 = Vector256<float>.Zero;
        var accHi1 = Vector256<float>.Zero;
        var accHi2 = Vector256<float>.Zero;
        var accHi3 = Vector256<float>.Zero;
        var mask0F = Vector256.Create(0x0F);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 144;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qs = x + 16;

            int qIdx = 0;
            int scIdx = 0;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);

                var d1 = Vector256.Create(d * sc1);
                var negDm1 = Vector256.Create(-(dmin * m1));
                var d2 = Vector256.Create(d * sc2);
                var negDm2 = Vector256.Create(-(dmin * m2));

                int bo = elemOff + chunk * 64;

                // Unrolled l=0,8,16,24 -- one dedicated accumulator pair per l-slot instead of
                // reusing accLo/accHi across all 4, so each of the 8 accumulators below only
                // ever appears in ONE of these four call sites per chunk (across every chunk and
                // every block), giving 8 genuinely independent FMA chains instead of 2.
                {
                    var bytes = LoadBytes8(qs + qIdx);
                    var ints = Avx2.ConvertToVector256Int32(bytes);
                    var lo = Avx2.And(ints, mask0F);
                    var deqLo = Fma.MultiplyAdd(d1, Avx.ConvertToVector256Single(lo), negDm1);
                    accLo0 = Fma.MultiplyAdd(deqLo, Avx.LoadVector256(input + bo), accLo0);
                    var hi = Avx2.And(Avx2.ShiftRightLogical(ints, 4), mask0F);
                    var deqHi = Fma.MultiplyAdd(d2, Avx.ConvertToVector256Single(hi), negDm2);
                    accHi0 = Fma.MultiplyAdd(deqHi, Avx.LoadVector256(input + bo + 32), accHi0);
                }
                {
                    var bytes = LoadBytes8(qs + qIdx + 8);
                    var ints = Avx2.ConvertToVector256Int32(bytes);
                    var lo = Avx2.And(ints, mask0F);
                    var deqLo = Fma.MultiplyAdd(d1, Avx.ConvertToVector256Single(lo), negDm1);
                    accLo1 = Fma.MultiplyAdd(deqLo, Avx.LoadVector256(input + bo + 8), accLo1);
                    var hi = Avx2.And(Avx2.ShiftRightLogical(ints, 4), mask0F);
                    var deqHi = Fma.MultiplyAdd(d2, Avx.ConvertToVector256Single(hi), negDm2);
                    accHi1 = Fma.MultiplyAdd(deqHi, Avx.LoadVector256(input + bo + 32 + 8), accHi1);
                }
                {
                    var bytes = LoadBytes8(qs + qIdx + 16);
                    var ints = Avx2.ConvertToVector256Int32(bytes);
                    var lo = Avx2.And(ints, mask0F);
                    var deqLo = Fma.MultiplyAdd(d1, Avx.ConvertToVector256Single(lo), negDm1);
                    accLo2 = Fma.MultiplyAdd(deqLo, Avx.LoadVector256(input + bo + 16), accLo2);
                    var hi = Avx2.And(Avx2.ShiftRightLogical(ints, 4), mask0F);
                    var deqHi = Fma.MultiplyAdd(d2, Avx.ConvertToVector256Single(hi), negDm2);
                    accHi2 = Fma.MultiplyAdd(deqHi, Avx.LoadVector256(input + bo + 32 + 16), accHi2);
                }
                {
                    var bytes = LoadBytes8(qs + qIdx + 24);
                    var ints = Avx2.ConvertToVector256Int32(bytes);
                    var lo = Avx2.And(ints, mask0F);
                    var deqLo = Fma.MultiplyAdd(d1, Avx.ConvertToVector256Single(lo), negDm1);
                    accLo3 = Fma.MultiplyAdd(deqLo, Avx.LoadVector256(input + bo + 24), accLo3);
                    var hi = Avx2.And(Avx2.ShiftRightLogical(ints, 4), mask0F);
                    var deqHi = Fma.MultiplyAdd(d2, Avx.ConvertToVector256Single(hi), negDm2);
                    accHi3 = Fma.MultiplyAdd(deqHi, Avx.LoadVector256(input + bo + 32 + 24), accHi3);
                }

                qIdx += 32;
                scIdx += 2;
            }
            elemOff += 256;
        }

        var sumLo = Avx.Add(Avx.Add(accLo0, accLo1), Avx.Add(accLo2, accLo3));
        var sumHi = Avx.Add(Avx.Add(accHi0, accHi1), Avx.Add(accHi2, accHi3));
        return HSum256(Avx.Add(sumLo, sumHi));
    }

    private static float DotQ4K_Avx512(byte* row, float* input, int cols, int numBlocks)
    {
        var accLo = Vector512<float>.Zero;
        var accHi = Vector512<float>.Zero;
        var mask0F = Vector512.Create(0x0F);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 144;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qs = x + 16;

            int qIdx = 0;
            int scIdx = 0;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);

                var d1 = Vector512.Create(d * sc1);
                var negDm1 = Vector512.Create(-(dmin * m1));
                var d2 = Vector512.Create(d * sc2);
                var negDm2 = Vector512.Create(-(dmin * m2));

                int bo = elemOff + chunk * 64;

                // Process 16 elements per iteration (vs 8 with AVX2)
                for (int l = 0; l < 32; l += 16)
                {
                    // Load 16 quantized bytes → 16 int32s via vpmovzxbd
                    var bytes16 = Vector128.LoadUnsafe(ref *(qs + qIdx + l));
                    var ints = Avx512F.ConvertToVector512Int32(bytes16);

                    // Lower nibble → accLo
                    var lo = Avx512F.And(ints, mask0F);
                    var deqLo = Avx512F.FusedMultiplyAdd(d1, Avx512F.ConvertToVector512Single(lo), negDm1);
                    accLo = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input + bo + l)), accLo);

                    // Upper nibble → accHi
                    var hi = Avx512F.And(Avx512F.ShiftRightLogical(ints, 4), mask0F);
                    var deqHi = Avx512F.FusedMultiplyAdd(d2, Avx512F.ConvertToVector512Single(hi), negDm2);
                    accHi = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input + bo + 32 + l)), accHi);
                }

                qIdx += 32;
                scIdx += 2;
            }
            elemOff += 256;
        }

        return HSum512(Avx512F.Add(accLo, accHi));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HSum512(Vector512<float> v)
    {
        var lo = v.GetLower();
        var hi = v.GetUpper();
        return HSum256(Avx.Add(lo, hi));
    }

    private static float DotQ4K_Scalar(byte* row, float* input, int cols)
    {
        int numBlocks = cols / 256;
        float acc = 0;
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 144;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qs = x + 16;
            int qIdx = 0, scIdx = 0;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);
                float d1 = d * sc1, dm1 = dmin * m1;
                float d2 = d * sc2, dm2 = dmin * m2;
                int bo = elemOff + chunk * 64;

                for (int l = 0; l < 32; l++)
                {
                    acc += (d1 * (qs[qIdx + l] & 0xF) - dm1) * input[bo + l];
                    acc += (d2 * (qs[qIdx + l] >> 4) - dm2) * input[bo + 32 + l];
                }
                qIdx += 32;
                scIdx += 2;
            }
            elemOff += 256;
        }
        return acc;
    }

    /// <summary>
    /// Q5_K dot product with a pre-quantized Q8_K activation row, matching ggml's
    /// <c>ggml_vec_dot_q5_K_q8_K</c> integer-domain computation.
    /// </summary>
    public static float DotQ5K_Q8K(byte* row, byte* q8kScratch, int cols)
    {
        if (Avx2.IsSupported)
            return DotQ5K_Q8K_Avx2(row, q8kScratch, cols);

        return DotQ5K_Q8K_Scalar(row, q8kScratch, cols);
    }

    /// <summary>Quantize the input to Q8_K and dot it with one Q5_K row.</summary>
    public static float DotQ5K_Q8K(byte* row, float* input, int cols)
    {
        int scratchBytes = Q8KScratchBytes(cols);
        if (scratchBytes <= 4096)
        {
            byte* scratch = stackalloc byte[scratchBytes];
            QuantizeRowToQ8K(input, cols, scratch);
            return DotQ5K_Q8K(row, scratch, cols);
        }

        byte* heapScratch = (byte*)NativeMemory.Alloc((nuint)scratchBytes);
        if (heapScratch == null)
            throw new OutOfMemoryException();

        try
        {
            QuantizeRowToQ8K(input, cols, heapScratch);
            return DotQ5K_Q8K(row, heapScratch, cols);
        }
        finally
        {
            NativeMemory.Free(heapScratch);
        }
    }

    internal static float DotQ5K_Q8K_Scalar(byte* row, byte* q8kScratch, int cols)
    {
        int numBlocks = cols / 256;
        float* dArr = (float*)q8kScratch;
        sbyte* qsArr = (sbyte*)(q8kScratch + numBlocks * 4);
        short* bsumsArr = (short*)(q8kScratch + numBlocks * 4 + numBlocks * 256);
        float* sums = stackalloc float[8];
        int* aux32 = stackalloc int[8];
        for (int lane = 0; lane < 8; lane++)
            sums[lane] = 0f;

        float sumf = 0f;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 176;
            float d = HalfConv.ToFloat(x) * dArr[b];
            float dmin = HalfConv.ToFloat(x + 2) * dArr[b];
            byte* scalesMins = x + 4;
            byte* qh = x + 16;
            byte* ql = x + 48;
            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            int minSum = 0;
            for (int sub = 0; sub < 8; sub++)
            {
                GetScaleMinK4(sub, scalesMins, out _, out byte min);
                minSum += min * (bsums[sub * 2] + bsums[sub * 2 + 1]);
            }

            int qlOffset = 0;
            int scaleIndex = 0;
            byte bitLo = 1, bitHi = 2;
            for (int lane = 0; lane < 8; lane++)
                aux32[lane] = 0;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scaleIndex, scalesMins, out byte scaleLo, out _);
                GetScaleMinK4(scaleIndex + 1, scalesMins, out byte scaleHi, out _);
                int baseOffset = chunk * 64;

                for (int i = 0; i < 32; i++)
                {
                    int q5Lo = (ql[qlOffset + i] & 0x0F) + ((qh[i] & bitLo) != 0 ? 16 : 0);
                    int q5Hi = (ql[qlOffset + i] >> 4) + ((qh[i] & bitHi) != 0 ? 16 : 0);
                    int lane = i & 7;
                    aux32[lane] += scaleLo * q5Lo * q8[baseOffset + i];
                    aux32[lane] += scaleHi * q5Hi * q8[baseOffset + 32 + i];
                }

                qlOffset += 32;
                scaleIndex += 2;
                bitLo <<= 2;
                bitHi <<= 2;
            }

            for (int lane = 0; lane < 8; lane++)
                sums[lane] += d * aux32[lane];
            sumf -= dmin * minSum;
        }

        for (int lane = 0; lane < 8; lane++)
            sumf += sums[lane];
        return sumf;
    }

    private static float DotQ5K_Q8K_Avx2(byte* row, byte* q8kScratch, int cols)
    {
        int numBlocks = cols / 256;
        float* dArr = (float*)q8kScratch;
        sbyte* qsArr = (sbyte*)(q8kScratch + numBlocks * 4);
        short* bsumsArr = (short*)(q8kScratch + numBlocks * 4 + numBlocks * 256);
        var nibbleMask = Vector128.Create((byte)0x0F);
        var highBit = Vector128.Create((byte)16);
        float sum = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 176;
            float d = HalfConv.ToFloat(x) * dArr[b];
            float dmin = HalfConv.ToFloat(x + 2) * dArr[b];
            byte* scalesMins = x + 4;
            byte* qh = x + 16;
            byte* ql = x + 48;
            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            int minSum = 0;
            for (int sub = 0; sub < 8; sub++)
            {
                GetScaleMinK4(sub, scalesMins, out _, out byte min);
                minSum += min * (bsums[sub * 2] + bsums[sub * 2 + 1]);
            }

            int weightedDot = 0;
            int qlOffset = 0;
            int scaleIndex = 0;
            byte bitLo = 1, bitHi = 2;
            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scaleIndex, scalesMins, out byte scaleLo, out _);
                GetScaleMinK4(scaleIndex + 1, scalesMins, out byte scaleHi, out _);
                int baseOffset = chunk * 64;
                var bitLoVec = Vector128.Create(bitLo);
                var bitHiVec = Vector128.Create(bitHi);

                for (int i = 0; i < 32; i += 16)
                {
                    var packed = Sse2.LoadVector128(ql + qlOffset + i);
                    var highBits = Sse2.LoadVector128(qh + i);
                    var lowHighMask = Sse2.CompareEqual(Sse2.And(highBits, bitLoVec), Vector128<byte>.Zero);
                    var highHighMask = Sse2.CompareEqual(Sse2.And(highBits, bitHiVec), Vector128<byte>.Zero);

                    var q5Lo = Sse2.Add(Sse2.And(packed, nibbleMask), Sse2.AndNot(lowHighMask, highBit));
                    var q5Hi = Sse2.Add(
                        Sse2.And(Sse2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), nibbleMask),
                        Sse2.AndNot(highHighMask, highBit));

                    var q5Lo16 = Avx2.ConvertToVector256Int16(q5Lo);
                    var q5Hi16 = Avx2.ConvertToVector256Int16(q5Hi);
                    var q8Lo16 = Avx2.ConvertToVector256Int16(Sse2.LoadVector128(q8 + baseOffset + i).AsSByte());
                    var q8Hi16 = Avx2.ConvertToVector256Int16(Sse2.LoadVector128(q8 + baseOffset + 32 + i).AsSByte());
                    var scaleLoVec = Vector256.Create((int)scaleLo);
                    var scaleHiVec = Vector256.Create((int)scaleHi);
                    var loPairs = Avx2.MultiplyLow(Avx2.MultiplyAddAdjacent(q5Lo16, q8Lo16), scaleLoVec);
                    var hiPairs = Avx2.MultiplyLow(Avx2.MultiplyAddAdjacent(q5Hi16, q8Hi16), scaleHiVec);
                    for (int lane = 0; lane < 8; lane++)
                        weightedDot += loPairs.GetElement(lane) + hiPairs.GetElement(lane);
                }

                qlOffset += 32;
                scaleIndex += 2;
                bitLo <<= 2;
                bitHi <<= 2;
            }

            sum += d * weightedDot - dmin * minSum;
        }

        return sum;
    }

    // ================================================================
    //  Q5_K Fused MatVec
    // ================================================================

    public static void MatVecQ5K(float* output, byte* weights, float* input, int rows, int cols)
    {
        if (Q5KDecodeQ8KActivations)
        {
            MatVecQ5K_Q8K(output, weights, input, rows, cols);
            return;
        }

        int bytesPerRow = (cols / 256) * 176;

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var inp = input; var outp = output;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ5K(w + (long)i * bytesPerRow, inp, cols);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ5K(weights + (long)i * bytesPerRow, input, cols);
        }
    }

    public static void MatVecQ5K_Q8K(float* output, byte* weights, float* input, int rows, int cols)
    {
        int scratchBytes = Q8KScratchBytes(cols);
        if (scratchBytes <= 4096)
        {
            byte* scratch = stackalloc byte[scratchBytes];
            QuantizeRowToQ8K(input, cols, scratch);
            MatVecQ5K_Q8KPrequantized(output, weights, scratch, rows, cols);
            return;
        }

        byte* heapScratch = (byte*)NativeMemory.Alloc((nuint)scratchBytes);
        if (heapScratch == null)
            throw new OutOfMemoryException();

        try
        {
            QuantizeRowToQ8K(input, cols, heapScratch);
            MatVecQ5K_Q8KPrequantized(output, weights, heapScratch, rows, cols);
        }
        finally
        {
            NativeMemory.Free(heapScratch);
        }
    }

    private static void MatVecQ5K_Q8KPrequantized(float* output, byte* weights, byte* scratch, int rows, int cols)
    {
        int bytesPerRow = (cols / 256) * 176;
        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ5K_Q8K(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ5K_Q8K(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    // ================================================================
    //  Q5_K Fused Dequant-Dot  (one row)
    // ================================================================

    /// <summary>
    /// Fused Q5_K dequantize-dot product using AVX2 FMA.
    /// Q5_K block (176 bytes per 256 elements):
    ///   [0:1] FP16 d, [2:3] FP16 dmin, [4:15] scales (12 bytes),
    ///   [16:47] qh (32 bytes, 1 high bit per element), [48:175] ql (128 bytes, 4 bits).
    /// </summary>
    public static float DotQ5K(byte* row, float* input, int cols)
    {
        int numBlocks = cols / 256;

        if (Avx512F.IsSupported)
            return DotQ5K_Avx512(row, input, cols, numBlocks);

        if (!Fma.IsSupported)
            return DotQ5K_Scalar(row, input, cols);

        var accLo = Vector256<float>.Zero;
        var accHi = Vector256<float>.Zero;
        var mask0F = Vector256.Create(0x0F);
        var bit16 = Vector256.Create(16);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 176;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qh = x + 16;
            byte* ql = x + 48;

            int qIdx = 0;
            int scIdx = 0;
            byte u1 = 1, u2 = 2;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);

                var d1 = Vector256.Create(d * sc1);
                var negDm1 = Vector256.Create(-(dmin * m1));
                var d2 = Vector256.Create(d * sc2);
                var negDm2 = Vector256.Create(-(dmin * m2));

                int bo = elemOff + chunk * 64;

                for (int l = 0; l < 32; l += 8)
                {
                    // Load 8 ql bytes and extract nibbles
                    var bytes = LoadBytes8(ql + qIdx + l);
                    var ints = Avx2.ConvertToVector256Int32(bytes);
                    var loNibble = Avx2.And(ints, mask0F);
                    var hiNibble = Avx2.And(Avx2.ShiftRightLogical(ints, 4), mask0F);

                    // Load 8 qh bytes and extract high bits for this chunk
                    var qhBytes = LoadBytes8(qh + l);
                    var qhInts = Avx2.ConvertToVector256Int32(qhBytes);

                    // High bit for low nibble: (qh & u1) != 0 → 16
                    var hLoMask = Avx2.And(qhInts, Vector256.Create((int)u1));
                    var hLo = Avx2.And(
                        Avx2.CompareGreaterThan(hLoMask, Vector256<int>.Zero),
                        bit16);
                    var q5Lo = Avx2.Add(loNibble, hLo);

                    // High bit for high nibble: (qh & u2) != 0 → 16
                    var hHiMask = Avx2.And(qhInts, Vector256.Create((int)u2));
                    var hHi = Avx2.And(
                        Avx2.CompareGreaterThan(hHiMask, Vector256<int>.Zero),
                        bit16);
                    var q5Hi = Avx2.Add(hiNibble, hHi);

                    // Dequant: d1 * q5Lo - dm1
                    var deqLo = Fma.MultiplyAdd(d1, Avx.ConvertToVector256Single(q5Lo), negDm1);
                    accLo = Fma.MultiplyAdd(deqLo, Avx.LoadVector256(input + bo + l), accLo);

                    // Dequant: d2 * q5Hi - dm2
                    var deqHi = Fma.MultiplyAdd(d2, Avx.ConvertToVector256Single(q5Hi), negDm2);
                    accHi = Fma.MultiplyAdd(deqHi, Avx.LoadVector256(input + bo + 32 + l), accHi);
                }

                qIdx += 32;
                scIdx += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
            elemOff += 256;
        }

        return HSum256(Avx.Add(accLo, accHi));
    }

    private static float DotQ5K_Avx512(byte* row, float* input, int cols, int numBlocks)
    {
        var accLo = Vector512<float>.Zero;
        var accHi = Vector512<float>.Zero;
        var mask0F = Vector512.Create(0x0F);
        var bit16 = Vector512.Create(16);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 176;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qh = x + 16;
            byte* ql = x + 48;

            int qIdx = 0, scIdx = 0;
            byte u1 = 1, u2 = 2;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);

                var d1 = Vector512.Create(d * sc1);
                var negDm1 = Vector512.Create(-(dmin * m1));
                var d2 = Vector512.Create(d * sc2);
                var negDm2 = Vector512.Create(-(dmin * m2));

                int bo = elemOff + chunk * 64;

                for (int l = 0; l < 32; l += 16)
                {
                    var qlBytes = Vector128.LoadUnsafe(ref *(ql + qIdx + l));
                    var qlInts = Avx512F.ConvertToVector512Int32(qlBytes);

                    var qhBytes = Vector128.LoadUnsafe(ref *(qh + l));
                    var qhInts = Avx512F.ConvertToVector512Int32(qhBytes);

                    // Low nibble + high bit
                    var loNib = Avx512F.And(qlInts, mask0F);
                    var hLoMask = Avx512F.And(qhInts, Vector512.Create((int)u1));
                    var hLo = Avx512F.And(
                        Avx512F.CompareGreaterThan(hLoMask, Vector512<int>.Zero).AsInt32(),
                        bit16);
                    var q5Lo = Avx512F.Add(loNib, hLo);
                    var deqLo = Avx512F.FusedMultiplyAdd(d1, Avx512F.ConvertToVector512Single(q5Lo), negDm1);
                    accLo = Avx512F.FusedMultiplyAdd(deqLo, Vector512.LoadUnsafe(ref *(input + bo + l)), accLo);

                    // High nibble + high bit
                    var hiNib = Avx512F.And(Avx512F.ShiftRightLogical(qlInts, 4), mask0F);
                    var hHiMask = Avx512F.And(qhInts, Vector512.Create((int)u2));
                    var hHi = Avx512F.And(
                        Avx512F.CompareGreaterThan(hHiMask, Vector512<int>.Zero).AsInt32(),
                        bit16);
                    var q5Hi = Avx512F.Add(hiNib, hHi);
                    var deqHi = Avx512F.FusedMultiplyAdd(d2, Avx512F.ConvertToVector512Single(q5Hi), negDm2);
                    accHi = Avx512F.FusedMultiplyAdd(deqHi, Vector512.LoadUnsafe(ref *(input + bo + 32 + l)), accHi);
                }

                qIdx += 32;
                scIdx += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
            elemOff += 256;
        }

        return HSum512(Avx512F.Add(accLo, accHi));
    }

    private static float DotQ5K_Scalar(byte* row, float* input, int cols)
    {
        int numBlocks = cols / 256;
        float acc = 0;
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 176;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qh = x + 16;
            byte* ql = x + 48;
            int qIdx = 0, scIdx = 0;
            byte u1 = 1, u2 = 2;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(scIdx, sc, out byte sc1, out byte m1);
                GetScaleMinK4(scIdx + 1, sc, out byte sc2, out byte m2);
                float d1 = d * sc1, dm1 = dmin * m1;
                float d2 = d * sc2, dm2 = dmin * m2;
                int bo = elemOff + chunk * 64;

                for (int l = 0; l < 32; l++)
                {
                    int hLo = (qh[l] & u1) != 0 ? 16 : 0;
                    int hHi = (qh[l] & u2) != 0 ? 16 : 0;
                    acc += (d1 * ((ql[qIdx + l] & 0xF) + hLo) - dm1) * input[bo + l];
                    acc += (d2 * ((ql[qIdx + l] >> 4) + hHi) - dm2) * input[bo + 32 + l];
                }
                qIdx += 32;
                scIdx += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
            elemOff += 256;
        }
        return acc;
    }

    // ================================================================
    //  Q8_0 Fused MatVec — 32-element blocks, [d:FP16 | qs:32×int8].
    //  AVX2 path expands 32 int8 → 4× 8 f32 per block and FMAs against
    //  the f32 input. APEX-mixed quants (e.g. Carnice MoE) interleave
    //  Q8_0 with K-quants, so this lives next to DotQ4K/DotQ5K/DotQ6K
    //  for use by the routed-expert DispatchDot path and (issue #417)
    //  the MatVec/MatVecDual/MatVec2In/MatVec4In dispatchers.
    // ================================================================

    /// <summary>
    /// Fused Q8_0 mat-vec (issue #417): per-row <see cref="DotQ8_0"/>, mirroring
    /// <see cref="MatVecQ4K"/>. Replaces the dequant→DotF32 fallback that Q8_0
    /// previously took through <see cref="MatVec"/> — one pass over the weight
    /// bytes, no per-row F32 scratch. Accumulation order changes vs the old
    /// fallback (argmax-stable, same class as the #162 compute routing), and is
    /// identical to the batched paths' DispatchDot Q8_0 route, which re-admits
    /// Q8_0 to the #415 batched CPU prefill dtype lists.
    /// </summary>
    /// <summary>
    /// Q4_0 matrix-vector product using the fused <see cref="DotQ4_0"/>. Replaces the
    /// <c>MatVecDequantFallback</c> route, which materialized each weight row as fp32 into a scratch
    /// buffer before calling <c>DotF32</c> — an extra pass over the weights and 8x the bytes read
    /// (4 bytes per element instead of 4 bits) for every matmul.
    /// </summary>
    public static void MatVecQ4_0(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 32) * 18;

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var inp = input; var outp = output;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ4_0(w + (long)i * bytesPerRow, inp, cols);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ4_0(weights + (long)i * bytesPerRow, input, cols);
        }
    }

    public static void MatVecIq4Nl(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 32) * 18;
        int scratchBytes = Q8_0ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_0(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotIq4Nl_Q8_0(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotIq4Nl_Q8_0(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    /// <summary>
    /// docs/1-correctness/bugstofix.md (ModelCompatibility.cs:461, deepseek2 investigation): unlike every other
    /// quantized dtype's primary MatVec (Q2_K/Q3_K/IQ4_NL all quantize the activation and dot in
    /// the integer domain, matching ggml's real dispatch -- see <see cref="MatVecQ2K"/> for the
    /// pattern), this used to call <see cref="DotQ8_0"/>, which dequantizes the weight to F32 and
    /// dots directly against the raw F32 activation -- never quantizing the activation at all.
    /// ggml's real vec_dot for Q8_0 weights (ggml_vec_dot_q8_0_q8_0,
    /// examples/ggml/src/ggml-cpu/arch/x86/quants.c) ALWAYS pairs Q8_0 weights with a Q8_0-quantized
    /// activation -- there was no ggml-matching path for this dtype anywhere in this codebase before
    /// this fix (the existing DotQ8_0_Q8K pairs Q8_0 weight sub-blocks against a Q8_K-quantized
    /// activation instead, a different, coarser-grained activation scheme built for other dtypes'
    /// shared infrastructure, not a port of ggml's real Q8_0 kernel). Since a native Q8_0 GGUF is
    /// close to 100% Q8_0 tensors, this affected nearly the entire forward pass, not one kernel
    /// among several. Fixed via the same QuantizeRowToQ8_0 + DotQ8_0_Q8_0 pairing
    /// <see cref="MatVecIq4Nl"/> already established for IQ4_NL.
    /// </summary>
    public static void MatVecQ8_0(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 32) * 34;
        int scratchBytes = Q8_0ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_0(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ8_0_Q8_0(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ8_0_Q8_0(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    // ================================================================
    //  Q4_0 x Q8_0 batched-prefill family (item 4, batched half)
    // ================================================================

    /// <summary>
    /// Bytes of scratch one token's Q8_0-quantized activation row needs.
    /// Layout is 36 bytes per 32-element block: <c>[d:float32][qs:32 x int8]</c>.
    /// <para>The scale is stored as fp32, not fp16 as in an on-disk Q8_0 block. This scratch is
    /// internal and never serialized, so there is no format to match, and fp32 avoids both a
    /// half-precision round trip and the rounding it would add on top of the activation
    /// quantization that is already lossy.</para>
    /// </summary>
    public static int Q8_0ScratchBytes(int cols) => (cols / 32) * 36;

    /// <summary>
    /// Quantize one fp32 activation row to the 32-element Q8_0 blocks that
    /// <see cref="DotQ4_0_Q8_0"/> consumes. Symmetric absmax scaling, the same scheme
    /// <c>quantize_row_q8_0</c> uses.
    /// </summary>
    public static void QuantizeRowToQ8_0(float* input, int cols, byte* scratch)
    {
        int numBlocks = cols / 32;
        for (int b = 0; b < numBlocks; b++)
        {
            float* x = input + b * 32;
            byte* dst = scratch + b * 36;

            float amax = 0f;
            for (int i = 0; i < 32; i++)
            {
                float a = MathF.Abs(x[i]);
                if (a > amax) amax = a;
            }

            float d = amax / 127f;
            float id = d != 0f ? 1f / d : 0f;
            *(float*)dst = d;

            sbyte* qs = (sbyte*)(dst + 4);
            for (int i = 0; i < 32; i++)
                qs[i] = (sbyte)MathF.Round(x[i] * id);
        }
    }

    /// <summary>
    /// Bytes of scratch one token's Q8_1-quantized activation row needs. Layout is 40 bytes per
    /// 32-element block: <c>[d:float32][s:float32][qs:32 x int8]</c> — same fp32-scale convention
    /// as <see cref="Q8_0ScratchBytes"/>, plus <c>s</c> (ggml's precomputed <c>d * sum(qs)</c>,
    /// matching <c>quantize_row_q8_1_ref</c>) needed by the min-carrying formats (<c>Q4_1</c>/
    /// <c>Q5_1</c>) whose dot formula is <c>(dW*dA)*sumi + mW*s</c>, not just a plain scaled dot.
    /// </summary>
    public static int Q8_1ScratchBytes(int cols) => (cols / 32) * 40;

    /// <summary>
    /// Quantize one fp32 activation row to the 32-element Q8_1 blocks that <c>Q4_1</c>/<c>Q5_1</c>'s
    /// fast kernels consume. Mirrors <c>quantize_row_q8_1_ref</c> exactly, including the
    /// precomputed <c>sum*d</c> field.
    /// </summary>
    public static void QuantizeRowToQ8_1(float* input, int cols, byte* scratch)
    {
        int numBlocks = cols / 32;
        for (int b = 0; b < numBlocks; b++)
        {
            float* x = input + b * 32;
            byte* dst = scratch + b * 40;

            float amax = 0f;
            for (int i = 0; i < 32; i++)
            {
                float a = MathF.Abs(x[i]);
                if (a > amax) amax = a;
            }

            float d = amax / 127f;
            float id = d != 0f ? 1f / d : 0f;
            *(float*)dst = d;

            sbyte* qs = (sbyte*)(dst + 8);
            int sum = 0;
            for (int i = 0; i < 32; i++)
            {
                int v = (int)MathF.Round(x[i] * id);
                qs[i] = (sbyte)v;
                sum += v;
            }
            *(float*)(dst + 4) = sum * d;
        }
    }

    // ================================================================
    //  Q4_1 / Q5_1 · Q8_1 Dot Products (Backlog B)
    // ================================================================
    // Both admitted with working dequantizers but on MatVecDequantFallback. Both pair with Q8_1
    // in ggml's own dispatch table (ggml_vec_dot_{q4_1,q5_1}_q8_1). Unlike the Q8_0-paired formats
    // above, the weight nibbles here are UNSIGNED (Q4_1/Q5_1 store raw 0..15/0..31, not a biased
    // range) so the dot's int part is a plain unsigned*signed maddubs — no abs/sign trick needed,
    // same as this file's existing DotQ4_0_Q8_0_Avx2 nibble-unpack pattern, just without its -8
    // bias correction term. The extra min term (mW * s, s precomputed in the Q8_1 scratch) is one
    // FP add per block, not part of the int-domain reduction.

    public static void MatVecQ4_1(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 32) * 20;
        int scratchBytes = Q8_1ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_1(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ4_1_Q8_1(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ4_1_Q8_1(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    public static float DotQ4_1_Q8_1(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Ssse3.IsSupported)
            return DotQ4_1_Q8_1_Avx2(row, scratch, cols);
        return DotQ4_1_Q8_1_Scalar(row, scratch, cols);
    }

    private static float DotQ4_1_Q8_1_Avx2(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        var nibbleMask = Vector128.Create((byte)0x0F);
        float accum = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 20;
            float dW = HalfConv.ToFloat(blk);
            float mW = HalfConv.ToFloat(blk + 2);
            byte* qsPacked = blk + 4;

            byte* q8Chunk = scratch + b * 40;
            float dA = *(float*)q8Chunk;
            float sA = *(float*)(q8Chunk + 4);
            sbyte* q8 = (sbyte*)(q8Chunk + 8);

            var packed = Sse2.LoadVector128(qsPacked);
            var lowNib = Sse2.And(packed, nibbleMask);
            var highNib = Sse2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), nibbleMask);
            var q8lo = Sse2.LoadVector128(q8);
            var q8hi = Sse2.LoadVector128(q8 + 16);

            var p = Ssse3.MultiplyAddAdjacent(lowNib, q8lo);
            p = Sse2.Add(p, Ssse3.MultiplyAddAdjacent(highNib, q8hi));
            int sumi = HSumInt16To32(p);

            accum += dW * dA * sumi + mW * sA;
        }
        return accum;
    }

    /// <summary>Scalar reference for <see cref="DotQ4_1_Q8_1_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotQ4_1_Q8_1_Scalar(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        float accum = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 20;
            float dW = HalfConv.ToFloat(blk);
            float mW = HalfConv.ToFloat(blk + 2);
            byte* qs = blk + 4;

            byte* q8Chunk = scratch + b * 40;
            float dA = *(float*)q8Chunk;
            float sA = *(float*)(q8Chunk + 4);
            sbyte* q8 = (sbyte*)(q8Chunk + 8);

            int sumi = 0;
            for (int j = 0; j < 16; j++)
            {
                sumi += (qs[j] & 0xF) * q8[j];
                sumi += (qs[j] >> 4) * q8[j + 16];
            }
            accum += dW * dA * sumi + mW * sA;
        }
        return accum;
    }

    public static void MatVecQ5_1(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 32) * 24;
        int scratchBytes = Q8_1ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_1(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ5_1_Q8_1(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ5_1_Q8_1(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    /// <summary>
    /// Same unsigned-nibble-maddubs shape as <see cref="DotQ4_1_Q8_1"/>, plus Q5_1's extra high
    /// bit (from a 32-bit <c>qh</c> mask, same source as <see cref="DotQ5_0_Q8_0_Avx2"/>'s, just
    /// unsigned/no -16 bias here) folded into the nibble before the maddubs — done as a scalar
    /// unpack into a stackalloc buffer (5-bit reconstruction isn't a cheap SIMD shuffle the way a
    /// plain 4-bit split is), matching this file's established fallback-for-irregular-bit-layouts
    /// pattern (<see cref="DotSignedBytesVsQ8_0Chunk"/>'s sibling, but with UNSIGNED values here so
    /// maddubs applies directly with no abs/sign step).
    /// </summary>
    public static float DotQ5_1_Q8_1(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Ssse3.IsSupported)
            return DotQ5_1_Q8_1_Avx2(row, scratch, cols);
        return DotQ5_1_Q8_1_Scalar(row, scratch, cols);
    }

    private static float DotQ5_1_Q8_1_Avx2(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        byte* wbuf = stackalloc byte[32];
        float accum = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 24;
            float dW = HalfConv.ToFloat(blk);
            float mW = HalfConv.ToFloat(blk + 2);
            uint qh = (uint)(blk[4] | (blk[5] << 8) | (blk[6] << 16) | (blk[7] << 24));
            byte* qs = blk + 8;

            for (int i = 0; i < 16; i++)
            {
                int xh0 = (int)((qh >> i) & 1) << 4;
                int xh1 = (int)((qh >> (i + 16)) & 1) << 4;
                wbuf[i] = (byte)((qs[i] & 0xF) | xh0);
                wbuf[i + 16] = (byte)((qs[i] >> 4) | xh1);
            }

            byte* q8Chunk = scratch + b * 40;
            float dA = *(float*)q8Chunk;
            float sA = *(float*)(q8Chunk + 4);
            sbyte* q8 = (sbyte*)(q8Chunk + 8);

            var wLo = Sse2.LoadVector128(wbuf);
            var wHi = Sse2.LoadVector128(wbuf + 16);
            var q8Lo = Sse2.LoadVector128(q8);
            var q8Hi = Sse2.LoadVector128(q8 + 16);
            var p = Ssse3.MultiplyAddAdjacent(wLo, q8Lo);
            p = Sse2.Add(p, Ssse3.MultiplyAddAdjacent(wHi, q8Hi));
            int sumi = HSumInt16To32(p);

            accum += dW * dA * sumi + mW * sA;
        }
        return accum;
    }

    /// <summary>Scalar reference for <see cref="DotQ5_1_Q8_1_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotQ5_1_Q8_1_Scalar(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        float accum = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 24;
            float dW = HalfConv.ToFloat(blk);
            float mW = HalfConv.ToFloat(blk + 2);
            uint qh = (uint)(blk[4] | (blk[5] << 8) | (blk[6] << 16) | (blk[7] << 24));
            byte* qs = blk + 8;

            byte* q8Chunk = scratch + b * 40;
            float dA = *(float*)q8Chunk;
            float sA = *(float*)(q8Chunk + 4);
            sbyte* q8 = (sbyte*)(q8Chunk + 8);

            int sumi = 0;
            for (int i = 0; i < 16; i++)
            {
                int xh0 = (int)((qh >> i) & 1) << 4;
                int xh1 = (int)((qh >> (i + 16)) & 1) << 4;
                int low = (qs[i] & 0xF) | xh0;
                int high = (qs[i] >> 4) | xh1;
                sumi += low * q8[i] + high * q8[i + 16];
            }
            accum += dW * dA * sumi + mW * sA;
        }
        return accum;
    }

    // ================================================================
    //  BFloat16 (Backlog B, self-paired)
    // ================================================================
    // Admitted with a working dequantizer but on MatVecDequantFallback. No block/scale structure
    // at all — raw 2-byte values, one per element (Tensor.cs's block size is 1) — so unlike every
    // other kernel in this backlog, no activation requantization or scratch buffer is needed:
    // this engine's established convention for reduced-precision weight formats (see
    // MatVecF16GgmlCompat's remarks) is to keep the activation at full F32 precision rather than
    // pair bf16 weights against a bf16-rounded activation the way ggml's own
    // ggml_vec_dot_bf16 does (bf16 x bf16) -- strictly better accuracy, and simpler here since
    // bf16->f32 widening is just a 16-bit left-shift of the bit pattern (bf16 IS the top half of
    // an f32), not a real decode.

    public static void MatVecBF16(float* output, byte* weights, float* input, int rows, int cols)
    {
        if (rows >= MinRowsForParallel)
        {
            var w = weights; var inp = input; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotBF16((ushort*)(w + (long)i * c * 2), inp, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotBF16((ushort*)(weights + (long)i * cols * 2), input, cols);
        }
    }

    public static float DotBF16(ushort* a, float* b, int n)
    {
        if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
            return DotBF16_Avx2(a, b, n);
        return DotBF16_Scalar(a, b, n);
    }

    private static float DotBF16_Avx2(ushort* a, float* b, int n)
    {
        var acc0 = Vector256<float>.Zero;
        var acc1 = Vector256<float>.Zero;
        int i = 0;
        for (; i + 16 <= n; i += 16)
        {
            var bits16_0 = Sse2.LoadVector128(a + i);
            var w0 = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(bits16_0).AsUInt32(), 16).AsSingle();
            var bv0 = Avx.LoadVector256(b + i);
            acc0 = Fma.MultiplyAdd(w0, bv0, acc0);

            var bits16_1 = Sse2.LoadVector128(a + i + 8);
            var w1 = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(bits16_1).AsUInt32(), 16).AsSingle();
            var bv1 = Avx.LoadVector256(b + i + 8);
            acc1 = Fma.MultiplyAdd(w1, bv1, acc1);
        }
        for (; i + 8 <= n; i += 8)
        {
            var bits16 = Sse2.LoadVector128(a + i);
            var w = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(bits16).AsUInt32(), 16).AsSingle();
            var bv = Avx.LoadVector256(b + i);
            acc0 = Fma.MultiplyAdd(w, bv, acc0);
        }
        float sum = HSum256(Avx.Add(acc0, acc1));
        for (; i < n; i++)
            sum += BitConverter.Int32BitsToSingle(a[i] << 16) * b[i];
        return sum;
    }

    /// <summary>Scalar reference for <see cref="DotBF16_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotBF16_Scalar(ushort* a, float* b, int n)
    {
        float sum = 0f;
        for (int i = 0; i < n; i++)
            sum += BitConverter.Int32BitsToSingle(a[i] << 16) * b[i];
        return sum;
    }

    public static void DotBF16_2In(ushort* a, float* b0, float* b1, int n, out float sum0, out float sum1)
    {
        if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
        {
            DotBF16_2In_Avx2(a, b0, b1, n, out sum0, out sum1);
            return;
        }
        DotBF16_2In_Scalar(a, b0, b1, n, out sum0, out sum1);
    }

    private static void DotBF16_2In_Avx2(ushort* a, float* b0, float* b1, int n, out float sum0, out float sum1)
    {
        var acc0_0 = Vector256<float>.Zero;
        var acc0_1 = Vector256<float>.Zero;
        var acc1_0 = Vector256<float>.Zero;
        var acc1_1 = Vector256<float>.Zero;
        int i = 0;
        for (; i + 16 <= n; i += 16)
        {
            var bits16_0 = Sse2.LoadVector128(a + i);
            var w0 = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(bits16_0).AsUInt32(), 16).AsSingle();
            var bv0_0 = Avx.LoadVector256(b0 + i);
            var bv1_0 = Avx.LoadVector256(b1 + i);
            acc0_0 = Fma.MultiplyAdd(w0, bv0_0, acc0_0);
            acc1_0 = Fma.MultiplyAdd(w0, bv1_0, acc1_0);

            var bits16_1 = Sse2.LoadVector128(a + i + 8);
            var w1 = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(bits16_1).AsUInt32(), 16).AsSingle();
            var bv0_1 = Avx.LoadVector256(b0 + i + 8);
            var bv1_1 = Avx.LoadVector256(b1 + i + 8);
            acc0_1 = Fma.MultiplyAdd(w1, bv0_1, acc0_1);
            acc1_1 = Fma.MultiplyAdd(w1, bv1_1, acc1_1);
        }
        for (; i + 8 <= n; i += 8)
        {
            var bits16 = Sse2.LoadVector128(a + i);
            var w = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(bits16).AsUInt32(), 16).AsSingle();
            var bv0 = Avx.LoadVector256(b0 + i);
            var bv1 = Avx.LoadVector256(b1 + i);
            acc0_0 = Fma.MultiplyAdd(w, bv0, acc0_0);
            acc1_0 = Fma.MultiplyAdd(w, bv1, acc1_0);
        }
        float s0 = HSum256(Avx.Add(acc0_0, acc0_1));
        float s1 = HSum256(Avx.Add(acc1_0, acc1_1));
        for (; i < n; i++)
        {
            float w = BitConverter.Int32BitsToSingle(a[i] << 16);
            s0 += w * b0[i];
            s1 += w * b1[i];
        }
        sum0 = s0;
        sum1 = s1;
    }

    internal static void DotBF16_2In_Scalar(ushort* a, float* b0, float* b1, int n, out float sum0, out float sum1)
    {
        float s0 = 0f, s1 = 0f;
        for (int i = 0; i < n; i++)
        {
            float w = BitConverter.Int32BitsToSingle(a[i] << 16);
            s0 += w * b0[i];
            s1 += w * b1[i];
        }
        sum0 = s0;
        sum1 = s1;
    }

    public static void MatMulPairBF16(float* out0, float* out1, ushort* weights, float* in0, float* in1, int rows, int cols)
    {
        int numThreads = Math.Min(CpuThreads, (rows + 63) / 64);
        if (numThreads <= 1)
        {
            for (int r = 0; r < rows; r++)
            {
                DotBF16_2In(weights + (long)r * cols, in0, in1, cols, out float v0, out float v1);
                out0[r] = v0;
                out1[r] = v1;
            }
            return;
        }

        int chunkSize = (rows + numThreads - 1) / numThreads;
        nint wAddr = (nint)weights, o0Addr = (nint)out0, o1Addr = (nint)out1, i0Addr = (nint)in0, i1Addr = (nint)in1;

        Parallel.For(0, numThreads, t =>
        {
            int start = t * chunkSize;
            int end = Math.Min(rows, start + chunkSize);
            ushort* w = (ushort*)wAddr;
            float* i0 = (float*)i0Addr;
            float* i1 = (float*)i1Addr;
            float* o0 = (float*)o0Addr;
            float* o1 = (float*)o1Addr;
            for (int r = start; r < end; r++)
            {
                DotBF16_2In(w + (long)r * cols, i0, i1, cols, out float v0, out float v1);
                o0[r] = v0;
                o1[r] = v1;
            }
        });
    }

    public static void MatMulGateUpSiluPairBF16(float* out0, float* out1, ushort* gateWeights, ushort* upWeights, float* in0, float* in1, int rows, int cols)
    {
        int numThreads = Math.Min(CpuThreads, (rows + 63) / 64);
        if (numThreads <= 1)
        {
            for (int r = 0; r < rows; r++)
            {
                DotBF16_2In(gateWeights + (long)r * cols, in0, in1, cols, out float g0, out float g1);
                DotBF16_2In(upWeights + (long)r * cols, in0, in1, cols, out float u0, out float u1);
                out0[r] = (g0 / (1f + MathF.Exp(-g0))) * u0;
                out1[r] = (g1 / (1f + MathF.Exp(-g1))) * u1;
            }
            return;
        }

        int chunkSize = (rows + numThreads - 1) / numThreads;
        nint gwAddr = (nint)gateWeights, uwAddr = (nint)upWeights;
        nint o0Addr = (nint)out0, o1Addr = (nint)out1, i0Addr = (nint)in0, i1Addr = (nint)in1;

        Parallel.For(0, numThreads, t =>
        {
            int start = t * chunkSize;
            int end = Math.Min(rows, start + chunkSize);
            ushort* gw = (ushort*)gwAddr;
            ushort* uw = (ushort*)uwAddr;
            float* i0 = (float*)i0Addr;
            float* i1 = (float*)i1Addr;
            float* o0 = (float*)o0Addr;
            float* o1 = (float*)o1Addr;
            for (int r = start; r < end; r++)
            {
                DotBF16_2In(gw + (long)r * cols, i0, i1, cols, out float g0, out float g1);
                DotBF16_2In(uw + (long)r * cols, i0, i1, cols, out float u0, out float u1);
                out0[r] = (g0 / (1f + MathF.Exp(-g0))) * u0;
                out1[r] = (g1 / (1f + MathF.Exp(-g1))) * u1;
            }
        });
    }

    public static void MatMulQkvPairBF16(
        float* q0, float* q1,
        float* k0, float* k1,
        float* v0, float* v1,
        ushort* qWeights, ushort* kWeights, ushort* vWeights,
        float* in0, float* in1,
        int qRows, int kvRows, int cols)
    {
        int totalRows = qRows + 2 * kvRows;
        int numThreads = Math.Min(CpuThreads, (totalRows + 63) / 64);
        if (numThreads <= 1)
        {
            for (int r = 0; r < qRows; r++)
            {
                DotBF16_2In(qWeights + (long)r * cols, in0, in1, cols, out float qv0, out float qv1);
                q0[r] = qv0;
                q1[r] = qv1;
            }
            for (int r = 0; r < kvRows; r++)
            {
                DotBF16_2In(kWeights + (long)r * cols, in0, in1, cols, out float kv0, out float kv1);
                k0[r] = kv0;
                k1[r] = kv1;
                DotBF16_2In(vWeights + (long)r * cols, in0, in1, cols, out float vv0, out float vv1);
                v0[r] = vv0;
                v1[r] = vv1;
            }
            return;
        }

        int chunkSize = (totalRows + numThreads - 1) / numThreads;
        nint qwAddr = (nint)qWeights, kwAddr = (nint)kWeights, vwAddr = (nint)vWeights;
        nint q0Addr = (nint)q0, q1Addr = (nint)q1;
        nint k0Addr = (nint)k0, k1Addr = (nint)k1;
        nint v0Addr = (nint)v0, v1Addr = (nint)v1;
        nint i0Addr = (nint)in0, i1Addr = (nint)in1;

        Parallel.For(0, numThreads, t =>
        {
            int start = t * chunkSize;
            int end = Math.Min(totalRows, start + chunkSize);
            ushort* qw = (ushort*)qwAddr;
            ushort* kw = (ushort*)kwAddr;
            ushort* vw = (ushort*)vwAddr;
            float* i0 = (float*)i0Addr;
            float* i1 = (float*)i1Addr;
            float* qo0 = (float*)q0Addr;
            float* qo1 = (float*)q1Addr;
            float* ko0 = (float*)k0Addr;
            float* ko1 = (float*)k1Addr;
            float* vo0 = (float*)v0Addr;
            float* vo1 = (float*)v1Addr;

            for (int idx = start; idx < end; idx++)
            {
                if (idx < qRows)
                {
                    DotBF16_2In(qw + (long)idx * cols, i0, i1, cols, out float qv0, out float qv1);
                    qo0[idx] = qv0;
                    qo1[idx] = qv1;
                }
                else if (idx < qRows + kvRows)
                {
                    int r = idx - qRows;
                    DotBF16_2In(kw + (long)r * cols, i0, i1, cols, out float kv0, out float kv1);
                    ko0[r] = kv0;
                    ko1[r] = kv1;
                }
                else
                {
                    int r = idx - (qRows + kvRows);
                    DotBF16_2In(vw + (long)r * cols, i0, i1, cols, out float vv0, out float vv1);
                    vo0[r] = vv0;
                    vo1[r] = vv1;
                }
            }
        });
    }

    /// <summary>
    /// Q4_0 weight row x Q8_0-quantized activation row, integer dot.
    /// <para>The 4-bit weights are kept UNSIGNED (0..15) so <c>maddubs</c> can be used directly —
    /// it takes unsigned bytes on the left and signed on the right — and the -8 bias every Q4_0
    /// nibble carries is applied once per block as <c>-8 * sum(q8)</c> instead of per element.
    /// That identity is what makes this cheaper than dequantizing: sum((q4-8)*q8) =
    /// sum(q4*q8) - 8*sum(q8).</para>
    /// <para>Element order follows <c>Dequantize.DequantQ4_0</c>: the low nibbles are elements
    /// 0..15 and the high nibbles are elements 16..31, so the two halves pair with the two halves
    /// of the activation block and are NOT interleaved.</para>
    /// </summary>
    public static float DotQ4_0_Q8_0(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        if (!Avx2.IsSupported || !Ssse3.IsSupported)
            return DotQ4_0_Q8_0_Scalar(row, scratch, numBlocks);

        var nibbleMask = Vector128.Create((byte)0x0F);
        var ones = Vector128.Create((sbyte)1);
        float acc = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* wb = row + b * 18;
            byte* sb = scratch + b * 36;

            float d4 = HalfConv.ToFloat(wb);
            float d8 = *(float*)sb;

            var packed = Sse2.LoadVector128(wb + 2);
            var lowNib = Sse2.And(packed, nibbleMask);
            var highNib = Sse2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), nibbleMask);

            var q8lo = Sse2.LoadVector128((sbyte*)(sb + 4));        // elements 0..15
            var q8hi = Sse2.LoadVector128((sbyte*)(sb + 4 + 16));   // elements 16..31

            // maddubs: unsigned nibble x signed q8, pairwise-summed into 8 shorts.
            // Peak lane magnitude is 15*127*2 = 3810 per product pair, so the adds below
            // cannot overflow int16 (32767) before the widening.
            var p = Ssse3.MultiplyAddAdjacent(lowNib, q8lo);
            p = Sse2.Add(p, Ssse3.MultiplyAddAdjacent(highNib, q8hi));

            // -8 bias correction: sum every q8 in the block once.
            var s = Ssse3.MultiplyAddAdjacent(Vector128.Create((byte)1), q8lo);
            s = Sse2.Add(s, Ssse3.MultiplyAddAdjacent(Vector128.Create((byte)1), q8hi));

            int dot = HSumInt16To32(p) - 8 * HSumInt16To32(s);
            acc += d4 * d8 * dot;
        }
        return acc;
    }

    /// <summary>Widen 8 int16 lanes to int32 and horizontally sum them.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HSumInt16To32(Vector128<short> v)
    {
        var lo = Sse41.ConvertToVector128Int32(v);
        var hi = Sse41.ConvertToVector128Int32(Sse2.ShiftRightLogical128BitLane(v.AsByte(), 8).AsInt16());
        var s = Sse2.Add(lo, hi);
        s = Sse2.Add(s, Sse2.Shuffle(s, 0b_01_00_11_10));
        s = Sse2.Add(s, Sse2.Shuffle(s, 0b_10_11_00_01));
        return s.ToScalar();
    }

    /// <summary>Scalar reference for <see cref="DotQ4_0_Q8_0"/>; the parity oracle.</summary>
    private static float DotQ4_0_Q8_0_Scalar(byte* row, byte* scratch, int numBlocks)
    {
        float acc = 0f;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* wb = row + b * 18;
            byte* sb = scratch + b * 36;
            float d4 = HalfConv.ToFloat(wb);
            float d8 = *(float*)sb;
            byte* qs = wb + 2;
            sbyte* q8 = (sbyte*)(sb + 4);
            int dot = 0;
            for (int j = 0; j < 16; j++)
            {
                dot += ((qs[j] & 0xF) - 8) * q8[j];
                dot += ((qs[j] >> 4) - 8) * q8[j + 16];
            }
            acc += d4 * d8 * dot;
        }
        return acc;
    }

    // ================================================================
    //  IQ4_NL · Q8_0 Dot Product  (one row, pre-quantized input)
    // ================================================================
    // Mirrors ggml_vec_dot_iq4_nl_q8_0 exactly (examples/ggml/src/ggml-cpu/quants.c). Unlike
    // Dequantize.DequantIq4Nl's per-element float dequant-then-FMA path this file's other
    // callers use, ggml quantizes the activation to Q8_0 (32-element blocks, matching IQ4_NL's
    // own QK4_NL=32) rather than dotting against the raw F32 activation -- see this file's
    // DotQ2K_Q8K/DotQ3K_Q8K/DotQ6K_Q8K for the same pattern applied to the K-quant family, and
    // docs/1-correctness/bugstofix.md's 2026-08-21 deepseek2 investigation for why this matters for
    // greedy-parity: every quantized weight type in ggml is paired with an activation-precision-
    // reducing vec_dot_type, and IQ4_NL's is Q8_0, not a full-precision F32 dot.
    private static readonly sbyte[] s_iq4NlCodebook =
        [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

    public static float DotIq4Nl_Q8_0(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Fma.IsSupported && cols >= 64) return DotIq4Nl_Q8_0_Avx2(row, scratch, cols / 32);
        return DotIq4Nl_Q8_0_Scalar(row, scratch, cols);
    }

    private static readonly Vector128<sbyte> s_iq4NlValues = Vector128.Create(
        (sbyte)-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

    /// <summary>
    /// AVX2 IQ4_NL · Q8_0 row dot, ggml's <c>ggml_vec_dot_iq4_nl_q8_0</c> structure: the 16 packed nibble bytes of a block are split into low/high halves, each
    /// looked up in the 16-entry codebook with one pshufb, then |w| x sign(a, w) through maddubs + madd(1), one FMA per block, two accumulators over alternating
    /// blocks. The integer part is exact (a pair sum is at most 2 x 127 x 127 = 32258, so maddubs cannot saturate); only the float accumulation order differs from
    /// the scalar kernel, and it now equals ggml's.
    /// </summary>
    internal static float DotIq4Nl_Q8_0_Avx2(byte* row, byte* scratch, int numBlocks)
    {
        var values = s_iq4NlValues;
        var m4 = Vector128.Create((byte)0x0F);
        var ones16 = Vector256.Create((short)1);
        var acc0 = Vector256<float>.Zero;
        var acc1 = Vector256<float>.Zero;
        int b = 0;
        for (; b + 1 < numBlocks; b += 2)
        {
            byte* wb0 = row + b * 18, wb1 = wb0 + 18;
            byte* sb0 = scratch + b * 36, sb1 = sb0 + 36;
            var qb0 = Sse2.LoadVector128(wb0 + 2);
            var qb1 = Sse2.LoadVector128(wb1 + 2);
            var w0 = Vector256.Create(Ssse3.Shuffle(values, Sse2.And(qb0, m4).AsSByte()), Ssse3.Shuffle(values, Sse2.And(Sse2.ShiftRightLogical(qb0.AsUInt16(), 4).AsByte(), m4).AsSByte()));
            var w1 = Vector256.Create(Ssse3.Shuffle(values, Sse2.And(qb1, m4).AsSByte()), Ssse3.Shuffle(values, Sse2.And(Sse2.ShiftRightLogical(qb1.AsUInt16(), 4).AsByte(), m4).AsSByte()));
            var a0 = Avx.LoadVector256((sbyte*)(sb0 + 4));
            var a1 = Avx.LoadVector256((sbyte*)(sb1 + 4));
            var p0 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(w0), Avx2.Sign(a0, w0)), ones16);
            var p1 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(w1), Avx2.Sign(a1, w1)), ones16);
            acc0 = Fma.MultiplyAdd(Vector256.Create(HalfConv.ToFloat(wb0) * *(float*)sb0), Avx.ConvertToVector256Single(p0), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(HalfConv.ToFloat(wb1) * *(float*)sb1), Avx.ConvertToVector256Single(p1), acc1);
        }
        float sum = HSum256(Avx.Add(acc0, acc1));
        if (b < numBlocks) sum += DotIq4Nl_Q8_0_Scalar(row + b * 18, scratch + b * 36, 32);
        return sum;
    }

    /// <summary>Scalar reference (and non-AVX2 fallback) for <see cref="DotIq4Nl_Q8_0"/>.</summary>
    internal static float DotIq4Nl_Q8_0_Scalar(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        float acc = 0f;
        fixed (sbyte* cb = s_iq4NlCodebook)
        {
            for (int b = 0; b < numBlocks; b++)
            {
                byte* wb = row + b * 18;
                byte* sb = scratch + b * 36;
                float d4 = HalfConv.ToFloat(wb);
                float d8 = *(float*)sb;
                byte* qs = wb + 2;
                sbyte* q8 = (sbyte*)(sb + 4);

                int sumi1 = 0, sumi2 = 0;
                for (int j = 0; j < 16; j++)
                {
                    sumi1 += q8[j] * cb[qs[j] & 0xF];
                    sumi2 += q8[j + 16] * cb[qs[j] >> 4];
                }
                acc += d4 * d8 * (sumi1 + sumi2);
            }
        }
        return acc;
    }

    // ================================================================
    //  IQ4_XS · Q8_K Dot Product  (one row, pre-quantized input)
    // ================================================================
    // Mirrors ggml_vec_dot_iq4_xs_q8_K_generic (examples/ggml/src/ggml-cpu/quants.c). Unlike
    // IQ4_NL (a plain 32-element block paired with Q8_0), IQ4_XS is a QK_K=256 superblock format
    // whose ggml vec_dot_type is Q8_K -- ONE scale per 256 elements, not one per 32 -- so it reuses
    // this file's existing Q8_K scratch (QuantizeRowToQ8K/Q8KScratchBytes, built for Q6_K) rather
    // than IQ4_NL's Q8_0 path. Replaces the MatVecDequantFallback route this format previously
    // took (materialize each 136-byte block to 256 F32s, then a separate DotF32 pass) with a
    // single int-domain pass per 32-element sub-group, matching Dequantize.DequantIq4Xs's already-
    // verified scale bit-layout (see that method's remarks) -- confirmed identical to this
    // kernel's ls1/ls2 derivation before writing it, not independently re-derived.

    /// <summary>
    /// Shared scratch-alloc/quantize/parallel-vs-serial dispatch body for every Q8_K-paired
    /// MatVec wrapper below (IQ4_XS, IQ2_XS, IQ2_S, IQ3_XXS, IQ2_XXS, IQ3_S, IQ1_S, TQ2_0 — all
    /// previously hand-copied this identically; DRY pass, 2026-08-28). `dot` is an unmanaged
    /// function pointer, not a delegate, so this adds no per-row allocation and only one extra
    /// indirect call per ROW (not per element) versus the previous inlined-call-site copies —
    /// verified with a before/after timing check, not just assumed safe.
    /// </summary>
    // Byte l of a broadcast 32-bit sign word feeds elements 8l..8l+7 (lane 0: bytes 0,1; lane 1: bytes 2,3), and
    // element 8l+j tests bit j — ggml's k_mask1 / k_mask2 in its AVX2 IQ dot kernels.
    private static readonly Vector256<byte> s_iqSignShuffle = Vector256.Create(
        (byte)0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    private static readonly Vector256<byte> s_iqSignBits = Vector256.Create(
        (byte)1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);

    /// <summary>
    /// 32 IQ weights · 32 Q8_K activations as 16 int16 pair sums: four 8-byte groups of unsigned grid magnitudes
    /// (<paramref name="g0"/>..<paramref name="g3"/>, element 8l+j = byte j of group l), sign bit j of byte l of
    /// <paramref name="signs4"/> negating element 8l+j. The signs are applied to the activations with a
    /// shuffle/and/cmpeq mask (ggml's AVX2 scheme) instead of building signed weights byte by byte; the products are
    /// the same as maddubs(|w|, sign(q8, w)). Grid magnitudes are ≤ 43, so maddubs cannot saturate.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> IqSignedMaddubs(ulong g0, ulong g1, ulong g2, ulong g3, uint signs4, sbyte* q8) =>
        IqSignedMaddubs(Vector256.Create(g0, g1, g2, g3).AsByte(), signs4, q8);
    /// <summary>
    /// The 8 packed scale bytes of an IQ2_XS / IQ2_S block as 16 int16 lanes of <c>2 * nibble + 1</c> (lanes 0-7: low nibbles of bytes 0-7, lanes 8-15: high nibbles),
    /// ggml's <c>scales16</c>. A per-group <c>Shuffle</c> with <see cref="IqScaleLaneStep"/> steps then broadcasts lane k of each 128-bit half.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> IqScales16(byte* s)
    {
        ulong aux = *(ulong*)s;
        var v = Sse2.And(Vector128.Create(aux, aux >> 4).AsByte(), Vector128.Create((byte)0x0F));
        v = Sse2.Add(Sse2.ShiftLeftLogical(v.AsUInt16(), 1).AsByte(), Vector128.Create((byte)1));
        return Avx2.ConvertToVector256Int16(v.AsSByte());
    }

    /// <summary>Shuffle-mask increment that moves the broadcast lane of <see cref="IqScales16"/> by one.</summary>
    private const ushort IqScaleLaneStep = 0x0202;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> IqSignedMaddubs(Vector256<byte> grid, uint signs4, sbyte* q8, Vector256<byte> signShuffle, Vector256<byte> signBits)
    {
        var bits = Avx2.And(Avx2.Shuffle(Vector256.Create(signs4).AsByte(), signShuffle), signBits);
        var neg = Avx2.CompareEqual(bits, signBits);
        var q8s = Avx2.Subtract(Avx2.Xor(Avx.LoadVector256((byte*)q8), neg), neg).AsSByte();
        return Avx2.MultiplyAddAdjacent(grid, q8s);
    }


    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> IqSignedMaddubs(Vector256<byte> grid, uint signs4, sbyte* q8)
    {
        var bits = Avx2.And(Avx2.Shuffle(Vector256.Create(signs4).AsByte(), s_iqSignShuffle), s_iqSignBits);
        var neg = Avx2.CompareEqual(bits, s_iqSignBits);
        var q8s = Avx2.Subtract(Avx2.Xor(Avx.LoadVector256((byte*)q8), neg), neg).AsSByte();
        return Avx2.MultiplyAddAdjacent(grid, q8s);
    }

    /// <summary>Row bytes and Q8_K dot kernel for the IQ formats that pair with a Q8_K-quantized input.</summary>
    private static bool TryIqQ8KKernel(DType dtype, int cols, out int bytesPerRow, out delegate*<byte*, byte*, int, float> dot)
    {
        int bpb;
        switch (dtype)
        {
            case DType.IQ4_XS: bpb = 136; dot = &DotIq4Xs_Q8K; break;
            case DType.IQ2_XS: bpb = 74; dot = &DotIq2Xs_Q8K; break;
            case DType.IQ2_S: bpb = 82; dot = &DotIq2S_Q8K; break;
            case DType.IQ3_XXS: bpb = 98; dot = &DotIq3Xxs_Q8K; break;
            case DType.IQ2_XXS: bpb = 66; dot = &DotIq2Xxs_Q8K; break;
            case DType.IQ3_S: bpb = 110; dot = &DotIq3S_Q8K; break;
            default: bpb = 0; dot = null; break;
        }
        bytesPerRow = (cols / 256) * bpb;
        return bpb != 0 && cols % 256 == 0;
    }

    /// <summary>True for the IQ formats whose MatVec/MatVec2In/MatVec4In paths all use the same per-row Q8_K dot, so a token's
    /// result does not depend on which multi-input width computed it (callers may regroup tokens freely).</summary>
    public static bool HasIqMultiInputKernel(DType dtype, int cols) => TryIqQ8KKernel(dtype, cols, out _, out _);

    /// <summary>True when a token's MatVec2In / MatVec4In result is bit-identical whichever width computed it (pinned by
    /// <c>IqSharedDecodeMultiInputTests.TwoInput_Equals_FirstTwoLanesOfFourInput_Bitwise</c> for Q3_K, Q4_K, Q5_K, Q6_K and the IQ formats). The batched
    /// verify may then use the 2-input kernel for a group with at most two real tokens instead of a padded 4-input one.</summary>
    public static bool IsWidthIndependentMultiInput(DType dtype, int cols) =>
        (cols % 256 == 0 && dtype is DType.Q3_K or DType.Q4_K or DType.Q5_K or DType.Q6_K) || HasIqMultiInputKernel(dtype, cols);

    /// <summary>Two same-shape IQ matvecs over one input (FFN gate + up): the input is quantized to Q8_K once and both
    /// rows are dotted in one parallel sweep. Per-row arithmetic is that of <see cref="MatVecQ8KDispatch"/>.</summary>
    private static void MatVecDualQ8K(float* out1, byte* w1, int bpr1, delegate*<byte*, byte*, int, float> dot1,
        float* out2, byte* w2, int bpr2, delegate*<byte*, byte*, int, float> dot2, float* input, int rows, int cols)
    {
        byte* scratch = stackalloc byte[Q8KScratchBytes(cols)];
        QuantizeRowToQ8K(input, cols, scratch);
        var s = scratch; int c = cols;
        KernelFor(0, rows, i =>
        {
            out1[i] = dot1(w1 + (long)i * bpr1, s, c);
            out2[i] = dot2(w2 + (long)i * bpr2, s, c);
        });
    }

    private static void MatVecQ8KDispatch(float* output, byte* weights, float* input, int rows, int cols,
        int bytesPerRow, delegate*<byte*, byte*, int, float> dot)
    {
        int scratchBytes = Q8KScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8K(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            // Measured 2026-09-25: 32-row chunks here were slower on Qwen3.8-27B decode (2.0 vs 2.1 t/s, 3 runs
            // each) than one work item per row, so the per-row loop stays.
            var w = weights; var s = scratch; var outp = output; int c = cols; var d = dot;
            KernelFor(0, rows, i =>
            {
                outp[i] = d(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = dot(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    public static void MatVecIq4Xs(float* output, byte* weights, float* input, int rows, int cols) =>
        MatVecQ8KDispatch(output, weights, input, rows, cols, (cols / 256) * 136, &DotIq4Xs_Q8K);

    public static float DotIq4Xs_Q8K(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Ssse3.IsSupported && Fma.IsSupported)
            return DotIq4Xs_Q8K_Avx2(row, scratch, cols);
        return DotIq4Xs_Q8K_Scalar(row, scratch, cols);
    }

    /// <summary>
    /// Scalar reference for <see cref="DotIq4Xs_Q8K_Avx2"/>; also the fallback on non-AVX2
    /// hardware.
    /// </summary>
    internal static float DotIq4Xs_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        float sumf = 0f;

        fixed (sbyte* cb = s_iq4NlCodebook)
        {
            for (int ibl = 0; ibl < nb; ibl++)
            {
                byte* blk = row + ibl * 136;
                float d4d8 = HalfConv.ToFloat(blk) * dArr[ibl];
                int h = blk[2] | (blk[3] << 8);
                byte* scalesL = blk + 4;
                byte* qs = blk + 8;
                sbyte* q8 = qsArr + ibl * 256;
                int qOff = 0;

                // The superblock's integer sum is exact (as in DotIq4Xs_Q8K_Avx2, which also rounds once per superblock). Rounding
                // a float product per 32-value group, as this loop used to, gave about four times the error of the AVX2 path
                // against an exact reference (seed scan, 2026-12-01; see IqAvx2SeedScanProbeTests).
                long superSum = 0;
                for (int ib = 0; ib < 8; ib += 2)
                {
                    int ls1 = (scalesL[ib / 2] & 0xF) | ((h << 4) & 0x30);
                    int ls2 = (scalesL[ib / 2] >> 4) | ((h << 2) & 0x30);
                    h >>= 4;

                    int sumi1 = 0, sumi2 = 0;
                    for (int j = 0; j < 16; j++)
                    {
                        sumi1 += q8[qOff + j] * cb[qs[j] & 0xF];
                        sumi2 += q8[qOff + 16 + j] * cb[qs[j] >> 4];
                    }
                    superSum += (long)(ls1 - 32) * (sumi1 + sumi2);
                    qs += 16; qOff += 32;

                    sumi1 = 0; sumi2 = 0;
                    for (int j = 0; j < 16; j++)
                    {
                        sumi1 += q8[qOff + j] * cb[qs[j] & 0xF];
                        sumi2 += q8[qOff + 16 + j] * cb[qs[j] >> 4];
                    }
                    superSum += (long)(ls2 - 32) * (sumi1 + sumi2);
                    qs += 16; qOff += 32;
                }
                sumf += d4d8 * superSum;
            }
        }
        return sumf;
    }

    /// <summary>
    /// AVX2 port of ggml_vec_dot_iq4_xs_q8_K's __AVX2__ branch (examples/ggml/src/ggml-cpu/
    /// arch/x86/quants.c). Per 32-element ib-group: shuffle_epi8 does the 16-entry codebook
    /// lookup for both nibble halves of a 16-byte q4 load (elements 0..15 and 16..31), packed
    /// into one 256-bit vector matching the Q8_K activation's element order; mul_add_epi8 (the
    /// sign/abs maddubs trick -- see DotQ8_0_Q8_0_Avx2's remarks) turns the signed-codebook ×
    /// signed-activation product into the unsigned×signed shape VPMADDUBSW requires; madd_epi16
    /// against the broadcast per-group scale reduces to 8 int32 lanes. One FP multiply by
    /// d_weight*d_activation per 256-element superblock, matching the scalar path exactly.
    /// </summary>
    private static float DotIq4Xs_Q8K_Avx2(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);

        var values128 = Vector128.Create(
            (sbyte)-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113).AsByte();
        var m4b = Vector128.Create((byte)0x0F);
        var accum = Vector256<float>.Zero;

        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* blk = row + ibl * 136;
            float dSuper = HalfConv.ToFloat(blk) * dArr[ibl];
            int h = blk[2] | (blk[3] << 8);
            byte* scalesL = blk + 4;
            byte* qs = blk + 8;
            sbyte* q8 = qsArr + ibl * 256;

            var sumi1 = Vector256<int>.Zero;
            var sumi2 = Vector256<int>.Zero;
            int qsOff = 0, q8Off = 0;

            for (int ib = 0; ib < 8; ib += 2)
            {
                var q4bits1 = Sse2.LoadVector128(qs + qsOff); qsOff += 16;
                var q4bits2 = Sse2.LoadVector128(qs + qsOff); qsOff += 16;
                var q8b1 = Vector256.LoadUnsafe(ref *(q8 + q8Off)).AsSByte(); q8Off += 32;
                var q8b2 = Vector256.LoadUnsafe(ref *(q8 + q8Off)).AsSByte(); q8Off += 32;

                var lo1 = Ssse3.Shuffle(values128, Sse2.And(q4bits1, m4b));
                var hi1 = Ssse3.Shuffle(values128, Sse2.And(Sse2.ShiftRightLogical(q4bits1.AsUInt16(), 4).AsByte(), m4b));
                var q4b1 = Vector256.Create(lo1, hi1).AsSByte();

                var lo2 = Ssse3.Shuffle(values128, Sse2.And(q4bits2, m4b));
                var hi2 = Ssse3.Shuffle(values128, Sse2.And(Sse2.ShiftRightLogical(q4bits2.AsUInt16(), 4).AsByte(), m4b));
                var q4b2 = Vector256.Create(lo2, hi2).AsSByte();

                var ax1 = Avx2.Abs(q4b1);
                var sy1 = Avx2.Sign(q8b1, q4b1);
                var p16_1 = Avx2.MultiplyAddAdjacent(ax1, sy1);

                var ax2 = Avx2.Abs(q4b2);
                var sy2 = Avx2.Sign(q8b2, q4b2);
                var p16_2 = Avx2.MultiplyAddAdjacent(ax2, sy2);

                int ls1 = ((scalesL[ib / 2] & 0xF) | ((h << 4) & 0x30)) - 32;
                int ls2 = ((scalesL[ib / 2] >> 4) | ((h << 2) & 0x30)) - 32;
                h >>= 4;

                sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(p16_1, Vector256.Create((short)ls1)));
                sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(p16_2, Vector256.Create((short)ls2)));
            }

            var total = Avx.ConvertToVector256Single(Avx2.Add(sumi1, sumi2));
            accum = Fma.MultiplyAdd(Vector256.Create(dSuper), total, accum);
        }
        return HSum256(accum);
    }

    // ── IQ4_XS shared-decode multi-input dots (MTP batched verify) ───────────────────────────────────────────────
    // Nibble unpack + table lookup + abs(w) are built once per 32-weight group; sign(q8, w) and the multiply-adds are per input.
    // Same per-row integer arithmetic as DotIq4Xs_Q8K_Avx2, so results equal N separate single-input dots.

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Iq4XsGroup(byte* qs, Vector128<byte> values128, Vector128<byte> m4b,
        out Vector256<sbyte> w, out Vector256<byte> absW)
    {
        var q4bits = Sse2.LoadVector128(qs);
        var lo = Ssse3.Shuffle(values128, Sse2.And(q4bits, m4b));
        var hi = Ssse3.Shuffle(values128, Sse2.And(Sse2.ShiftRightLogical(q4bits.AsUInt16(), 4).AsByte(), m4b));
        w = Vector256.Create(lo, hi).AsSByte();
        absW = Avx2.Abs(w);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Iq4XsMadd(Vector256<byte> absW, Vector256<sbyte> w, sbyte* q8)
    {
        var y = Vector256.LoadUnsafe(ref *q8).AsSByte();
        return Avx2.MultiplyAddAdjacent(absW, Avx2.Sign(y, w));
    }

    /// <summary>One IQ4_XS row against two Q8_K activations; nibble lookup and abs(w) are done once per group.</summary>
    internal static void DotIq4Xs_Q8K_2In(byte* row, byte* s0, byte* s1, int cols, out float r0, out float r1)
    {
        int nb = cols / 256;
        float* d0 = (float*)s0; float* d1 = (float*)s1;
        sbyte* qa0 = (sbyte*)(s0 + nb * 4); sbyte* qa1 = (sbyte*)(s1 + nb * 4);
        var values128 = Vector128.Create(
            (sbyte)-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113).AsByte();
        var m4b = Vector128.Create((byte)0x0F);
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* blk = row + ibl * 136;
            float dh = HalfConv.ToFloat(blk);
            int h = blk[2] | (blk[3] << 8);
            byte* scalesL = blk + 4;
            byte* qs = blk + 8;
            sbyte* q0 = qa0 + ibl * 256; sbyte* q1 = qa1 + ibl * 256;
            var a0 = Vector256<int>.Zero; var a1 = Vector256<int>.Zero;
            for (int ib = 0; ib < 8; ib += 2)
            {
                Iq4XsGroup(qs + ib * 16, values128, m4b, out var w1, out var ax1);
                Iq4XsGroup(qs + ib * 16 + 16, values128, m4b, out var w2, out var ax2);
                var ls1 = Vector256.Create((short)(((scalesL[ib / 2] & 0xF) | ((h << 4) & 0x30)) - 32));
                var ls2 = Vector256.Create((short)(((scalesL[ib / 2] >> 4) | ((h << 2) & 0x30)) - 32));
                h >>= 4;
                int o1 = ib * 32, o2 = o1 + 32;
                a0 = Avx2.Add(a0, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax1, w1, q0 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax2, w2, q0 + o2), ls2)));
                a1 = Avx2.Add(a1, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax1, w1, q1 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax2, w2, q1 + o2), ls2)));
            }
            acc0 = Fma.MultiplyAdd(Vector256.Create(dh * d0[ibl]), Avx.ConvertToVector256Single(a0), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(dh * d1[ibl]), Avx.ConvertToVector256Single(a1), acc1);
        }
        r0 = HSum256(acc0); r1 = HSum256(acc1);
    }

    /// <summary>One IQ4_XS row against four Q8_K activations; nibble lookup and abs(w) are done once per group.</summary>
    internal static void DotIq4Xs_Q8K_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float r0, out float r1, out float r2, out float r3)
    {
        int nb = cols / 256;
        float* d0 = (float*)s0; float* d1 = (float*)s1; float* d2 = (float*)s2; float* d3 = (float*)s3;
        sbyte* qa0 = (sbyte*)(s0 + nb * 4); sbyte* qa1 = (sbyte*)(s1 + nb * 4);
        sbyte* qa2 = (sbyte*)(s2 + nb * 4); sbyte* qa3 = (sbyte*)(s3 + nb * 4);
        var values128 = Vector128.Create(
            (sbyte)-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113).AsByte();
        var m4b = Vector128.Create((byte)0x0F);
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero; var acc3 = Vector256<float>.Zero;
        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* blk = row + ibl * 136;
            float dh = HalfConv.ToFloat(blk);
            int h = blk[2] | (blk[3] << 8);
            byte* scalesL = blk + 4;
            byte* qs = blk + 8;
            sbyte* q0 = qa0 + ibl * 256; sbyte* q1 = qa1 + ibl * 256; sbyte* q2 = qa2 + ibl * 256; sbyte* q3 = qa3 + ibl * 256;
            var a0 = Vector256<int>.Zero; var a1 = Vector256<int>.Zero;
            var a2 = Vector256<int>.Zero; var a3 = Vector256<int>.Zero;
            for (int ib = 0; ib < 8; ib += 2)
            {
                Iq4XsGroup(qs + ib * 16, values128, m4b, out var w1, out var ax1);
                Iq4XsGroup(qs + ib * 16 + 16, values128, m4b, out var w2, out var ax2);
                var ls1 = Vector256.Create((short)(((scalesL[ib / 2] & 0xF) | ((h << 4) & 0x30)) - 32));
                var ls2 = Vector256.Create((short)(((scalesL[ib / 2] >> 4) | ((h << 2) & 0x30)) - 32));
                h >>= 4;
                int o1 = ib * 32, o2 = o1 + 32;
                a0 = Avx2.Add(a0, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax1, w1, q0 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax2, w2, q0 + o2), ls2)));
                a1 = Avx2.Add(a1, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax1, w1, q1 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax2, w2, q1 + o2), ls2)));
                a2 = Avx2.Add(a2, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax1, w1, q2 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax2, w2, q2 + o2), ls2)));
                a3 = Avx2.Add(a3, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax1, w1, q3 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq4XsMadd(ax2, w2, q3 + o2), ls2)));
            }
            acc0 = Fma.MultiplyAdd(Vector256.Create(dh * d0[ibl]), Avx.ConvertToVector256Single(a0), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(dh * d1[ibl]), Avx.ConvertToVector256Single(a1), acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(dh * d2[ibl]), Avx.ConvertToVector256Single(a2), acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(dh * d3[ibl]), Avx.ConvertToVector256Single(a3), acc3);
        }
        r0 = HSum256(acc0); r1 = HSum256(acc1); r2 = HSum256(acc2); r3 = HSum256(acc3);
    }

    // ================================================================
    //  IQ2_XS / IQ2_S / IQ3_XXS · Q8_K Dot Products  (one row, pre-quantized input)
    // ================================================================
    // Mirror ggml_vec_dot_iq2_xs_q8_K_generic / ggml_vec_dot_iq2_s_q8_K_generic /
    // ggml_vec_dot_iq3_xxs_q8_K_generic (examples/ggml/src/ggml-cpu/quants.c). Same Q8_K-paired
    // family as DotIq4Xs_Q8K above -- these three also declare vec_dot_type=GGML_TYPE_Q8_K in
    // ggml-cpu.c, so they reuse the same Q8_K scratch (QuantizeRowToQ8K/Q8KScratchBytes) rather
    // than a per-32-block Q8_0 pairing. Grid/sign lookups use IqCodebooks' already-verified real
    // tables (see IqCodebooks.cs and Dequantize.DequantIq2Xs/DequantIq2S/DequantIq3Xxs, whose
    // element-order and scale-bit-layout this mirrors exactly -- confirmed against the ggml
    // reference above before writing, not independently re-derived). Each format's final
    // fp32 sum needs a constant rescale (0.125 for the two IQ2 variants, 0.25 for IQ3_XXS) because
    // ggml accumulates the per-superblock dot in the *integer* domain against ls values that omit
    // the 0.25/0.125 quarter-scale Dequantize.cs folds into its per-element float multiply --
    // applying the constant once at the end instead of per-element is mathematically identical
    // and is what makes the int-domain accumulation possible in the first place.
    // Replaces the MatVecDequantFallback route these formats previously took.

    public static void MatVecIq2Xs(float* output, byte* weights, float* input, int rows, int cols) =>
        MatVecQ8KDispatch(output, weights, input, rows, cols, (cols / 256) * 74, &DotIq2Xs_Q8K);

    public static float DotIq2Xs_Q8K(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Avx.IsSupported && Fma.IsSupported)
            return DotIq2Xs_Q8K_Avx2(row, scratch, cols);
        return DotIq2Xs_Q8K_Scalar(row, scratch, cols);
    }

    /// <summary>
    /// IQ2_XS · Q8_K with the table-based sign application of <see cref="DotIq2Xxs_Q8K_Avx2"/> (the 7-bit sign index is the top of each 16-bit quant) and two
    /// integer accumulators. Bit-identical to the previous shuffle/cmpeq version.
    /// </summary>
    private static float DotIq2Xs_Q8K_Avx2(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var accum = Vector256<float>.Zero;
        var laneStep = Vector256.Create(IqScaleLaneStep).AsUInt16();

        fixed (ulong* grid = IqCodebooks.Iq2XsGrid)
        fixed (ulong* signs64 = IqCodebooks.KevenSigns64)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 74;
                float d = HalfConv.ToFloat(blk) * dArr[i];
                ushort* qv = (ushort*)(blk + 2);
                byte* scales = blk + 66;
                sbyte* q8 = qsArr + i * 256;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;
                var sc16 = IqScales16(scales).AsByte();
                var shuf = Vector256.Create((ushort)0x0100).AsByte();

                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    var q8a = Avx.LoadVector256(q8);
                    var q8b = Avx.LoadVector256(q8 + 32);
                    q8 += 64;
                    var g1 = Vector256.Create(grid[qv[0] & 511], grid[qv[1] & 511], grid[qv[2] & 511], grid[qv[3] & 511]).AsByte();
                    var g2 = Vector256.Create(grid[qv[4] & 511], grid[qv[5] & 511], grid[qv[6] & 511], grid[qv[7] & 511]).AsByte();
                    var s1 = Vector256.Create(signs64[qv[0] >> 9], signs64[qv[1] >> 9], signs64[qv[2] >> 9], signs64[qv[3] >> 9]).AsSByte();
                    var s2 = Vector256.Create(signs64[qv[4] >> 9], signs64[qv[5] >> 9], signs64[qv[6] >> 9], signs64[qv[7] >> 9]).AsSByte();
                    qv += 8;
                    var dot1 = Avx2.MultiplyAddAdjacent(g1, Avx2.Sign(q8a, s1));
                    var dot2 = Avx2.MultiplyAddAdjacent(g2, Avx2.Sign(q8b, s2));
                    var sv1 = Avx2.Shuffle(sc16, shuf).AsInt16();
                    shuf = Avx2.Add(shuf.AsUInt16(), laneStep).AsByte();
                    var sv2 = Avx2.Shuffle(sc16, shuf).AsInt16();
                    shuf = Avx2.Add(shuf.AsUInt16(), laneStep).AsByte();
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(dot1, sv1));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(dot2, sv2));
                }

                accum = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(Avx2.Add(sumi1, sumi2)), accum);
            }
        }
        return 0.125f * HSum256(accum);
    }

    /// <summary>Scalar reference for <see cref="DotIq2Xs_Q8K_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotIq2Xs_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var grid = IqCodebooks.Iq2XsGrid;
        var ksigns = IqCodebooks.KSignsIq2Xs;
        var kmask = IqCodebooks.KMaskIq2Xs;
        float sumf = 0f;

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 74;
            float d = HalfConv.ToFloat(blk) * dArr[i];
            byte* qsBytes = blk + 2;
            byte* scales = blk + 66;
            sbyte* q8 = qsArr + i * 256;
            int q8Off = 0;
            int bsum = 0;

            for (int ib32 = 0; ib32 < 8; ib32++)
            {
                int ls1 = 2 * (scales[ib32] & 0xF) + 1;
                int ls2 = 2 * (scales[ib32] >> 4) + 1;

                int sumi = 0;
                for (int l = 0; l < 2; l++)
                {
                    int qOff = (4 * ib32 + l) * 2;
                    int qval = qsBytes[qOff] | (qsBytes[qOff + 1] << 8);
                    ulong gridVal = grid[qval & 511];
                    byte signs = ksigns[qval >> 9];
                    for (int j = 0; j < 8; j++)
                        sumi += (byte)(gridVal >> (8 * j)) * q8[q8Off + j] * ((signs & kmask[j]) != 0 ? -1 : 1);
                    q8Off += 8;
                }
                bsum += sumi * ls1;

                sumi = 0;
                for (int l = 2; l < 4; l++)
                {
                    int qOff = (4 * ib32 + l) * 2;
                    int qval = qsBytes[qOff] | (qsBytes[qOff + 1] << 8);
                    ulong gridVal = grid[qval & 511];
                    byte signs = ksigns[qval >> 9];
                    for (int j = 0; j < 8; j++)
                        sumi += (byte)(gridVal >> (8 * j)) * q8[q8Off + j] * ((signs & kmask[j]) != 0 ? -1 : 1);
                    q8Off += 8;
                }
                bsum += sumi * ls2;
            }
            sumf += d * bsum;
        }
        return 0.125f * sumf;
    }

    public static void MatVecIq2S(float* output, byte* weights, float* input, int rows, int cols) =>
        MatVecQ8KDispatch(output, weights, input, rows, cols, (cols / 256) * 82, &DotIq2S_Q8K);

    public static float DotIq2S_Q8K(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Avx.IsSupported && Fma.IsSupported)
            return DotIq2S_Q8K_Avx2(row, scratch, cols);
        return DotIq2S_Q8K_Scalar(row, scratch, cols);
    }

    /// <summary>AVX2 path for IQ2_S — same design as <see cref="DotIq2Xs_Q8K_Avx2"/> (scalar
    /// gather into a signed 32-byte buffer, then vectorized abs/sign maddubs+madd), adapted for
    /// this format's qh-bit grid indexing and raw (non-ksigns-indexed) sign bytes.</summary>
    /// <summary>
    /// IQ2_S · Q8_K in ggml's structure: pinned grid (no bounds checks), two 32-element groups per step, two integer accumulators (exact, so order is free).
    /// Signs keep the shuffle/and/cmpeq scheme ggml itself uses for this format. Bit-identical to the previous one-group version.
    /// </summary>
    private static float DotIq2S_Q8K_Avx2(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var accum = Vector256<float>.Zero;
        var laneStep = Vector256.Create(IqScaleLaneStep).AsUInt16();
        var signShuf = s_iqSignShuffle;
        var signBits = s_iqSignBits;

        fixed (ulong* grid = IqCodebooks.Iq2SGrid)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 82;
                float d = HalfConv.ToFloat(blk) * dArr[i];
                byte* ql = blk + 2;
                byte* signs = blk + 34;
                byte* qh = blk + 66;
                byte* scales = blk + 74;
                sbyte* q8 = qsArr + i * 256;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;
                var sc16 = IqScales16(scales).AsByte();
                var shuf = Vector256.Create((ushort)0x0100).AsByte();

                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    int h0 = qh[ib32], h1 = qh[ib32 + 1];
                    var g1 = Vector256.Create(grid[ql[0] | ((h0 << 8) & 0x300)], grid[ql[1] | ((h0 << 6) & 0x300)], grid[ql[2] | ((h0 << 4) & 0x300)], grid[ql[3] | ((h0 << 2) & 0x300)]).AsByte();
                    var g2 = Vector256.Create(grid[ql[4] | ((h1 << 8) & 0x300)], grid[ql[5] | ((h1 << 6) & 0x300)], grid[ql[6] | ((h1 << 4) & 0x300)], grid[ql[7] | ((h1 << 2) & 0x300)]).AsByte();
                    var p1 = IqSignedMaddubs(g1, *(uint*)signs, q8, signShuf, signBits);
                    var p2 = IqSignedMaddubs(g2, *(uint*)(signs + 4), q8 + 32, signShuf, signBits);
                    ql += 8; signs += 8; q8 += 64;
                    var sv1 = Avx2.Shuffle(sc16, shuf).AsInt16();
                    shuf = Avx2.Add(shuf.AsUInt16(), laneStep).AsByte();
                    var sv2 = Avx2.Shuffle(sc16, shuf).AsInt16();
                    shuf = Avx2.Add(shuf.AsUInt16(), laneStep).AsByte();
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(p1, sv1));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(p2, sv2));
                }

                accum = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(Avx2.Add(sumi1, sumi2)), accum);
            }
        }
        return 0.125f * HSum256(accum);
    }

    /// <summary>Scalar reference for <see cref="DotIq2S_Q8K_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotIq2S_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var grid = IqCodebooks.Iq2SGrid;
        var kmask = IqCodebooks.KMaskIq2Xs;
        float sumf = 0f;

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 82;
            float d = HalfConv.ToFloat(blk) * dArr[i];
            byte* qsLow = blk + 2;
            byte* signs = blk + 34;
            byte* qh = blk + 66;
            byte* scales = blk + 74;
            sbyte* q8 = qsArr + i * 256;
            int q8Off = 0;
            int bsum = 0;

            for (int ib32 = 0; ib32 < 8; ib32++)
            {
                int ls1 = 1 + 2 * (scales[ib32] & 0xF);
                int ls2 = 1 + 2 * (scales[ib32] >> 4);
                int baseOff = ib32 * 4;

                int sumi1 = 0;
                for (int l = 0; l < 2; l++)
                {
                    int idx = qsLow[baseOff + l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
                    ulong gridVal = grid[idx];
                    byte sgn = signs[baseOff + l];
                    for (int j = 0; j < 8; j++)
                        sumi1 += (byte)(gridVal >> (8 * j)) * q8[q8Off + j] * ((sgn & kmask[j]) != 0 ? -1 : 1);
                    q8Off += 8;
                }
                int sumi2 = 0;
                for (int l = 2; l < 4; l++)
                {
                    int idx = qsLow[baseOff + l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
                    ulong gridVal = grid[idx];
                    byte sgn = signs[baseOff + l];
                    for (int j = 0; j < 8; j++)
                        sumi2 += (byte)(gridVal >> (8 * j)) * q8[q8Off + j] * ((sgn & kmask[j]) != 0 ? -1 : 1);
                    q8Off += 8;
                }
                bsum += ls1 * sumi1 + ls2 * sumi2;
            }
            sumf += d * bsum;
        }
        return 0.125f * sumf;
    }

    public static void MatVecIq3Xxs(float* output, byte* weights, float* input, int rows, int cols) =>
        MatVecQ8KDispatch(output, weights, input, rows, cols, (cols / 256) * 98, &DotIq3Xxs_Q8K);

    public static float DotIq3Xxs_Q8K(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Avx.IsSupported && Fma.IsSupported)
            return DotIq3Xxs_Q8K_Avx2(row, scratch, cols);
        return DotIq3Xxs_Q8K_Scalar(row, scratch, cols);
    }

    /// <summary>AVX2 path for IQ3_XXS — same design as <see cref="DotIq2Xs_Q8K_Avx2"/>, but this
    /// format has only one scale per 32-element group (like IQ4_XS) instead of a 16+16 split.</summary>
    /// <summary>
    /// ggml's <c>ggml_vec_dot_iq3_xxs_q8_K</c> structure (see <see cref="DotIq2Xxs_Q8K_Avx2"/>): 8 uint32 grid lookups per 32 elements, signs by one 64-bit
    /// <c>keven_signs_q2xs</c> load per 8 elements and <c>sign_epi8</c>, two integer accumulators. Bit-identical to the previous shuffle/cmpeq version.
    /// </summary>
    private static float DotIq3Xxs_Q8K_Avx2(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var accum = Vector256<float>.Zero;

        fixed (uint* grid = IqCodebooks.Iq3XxsGrid)
        fixed (ulong* signs64 = IqCodebooks.KevenSigns64)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 98;
                float d = HalfConv.ToFloat(blk) * dArr[i];
                byte* q3 = blk + 2;
                uint* gas = (uint*)(blk + 66);
                sbyte* q8 = qsArr + i * 256;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;

                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    var q8a = Avx.LoadVector256(q8);
                    var q8b = Avx.LoadVector256(q8 + 32);
                    q8 += 64;
                    var g1 = Vector256.Create(grid[q3[0]], grid[q3[1]], grid[q3[2]], grid[q3[3]], grid[q3[4]], grid[q3[5]], grid[q3[6]], grid[q3[7]]).AsByte();
                    var g2 = Vector256.Create(grid[q3[8]], grid[q3[9]], grid[q3[10]], grid[q3[11]], grid[q3[12]], grid[q3[13]], grid[q3[14]], grid[q3[15]]).AsByte();
                    q3 += 16;
                    uint a0 = gas[0], a1 = gas[1];
                    gas += 2;
                    var s1 = Vector256.Create(signs64[a0 & 127], signs64[(a0 >> 7) & 127], signs64[(a0 >> 14) & 127], signs64[(a0 >> 21) & 127]).AsSByte();
                    var s2 = Vector256.Create(signs64[a1 & 127], signs64[(a1 >> 7) & 127], signs64[(a1 >> 14) & 127], signs64[(a1 >> 21) & 127]).AsSByte();
                    var dot1 = Avx2.MultiplyAddAdjacent(g1, Avx2.Sign(q8a, s1));
                    var dot2 = Avx2.MultiplyAddAdjacent(g2, Avx2.Sign(q8b, s2));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(dot1, Vector256.Create((short)(2 * (a0 >> 28) + 1))));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(dot2, Vector256.Create((short)(2 * (a1 >> 28) + 1))));
                }

                accum = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(Avx2.Add(sumi1, sumi2)), accum);
            }
        }
        return 0.25f * HSum256(accum);
    }

    /// <summary>Scalar reference for <see cref="DotIq3Xxs_Q8K_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotIq3Xxs_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var grid = IqCodebooks.Iq3XxsGrid;
        var ksigns = IqCodebooks.KSignsIq2Xs;
        var kmask = IqCodebooks.KMaskIq2Xs;
        float sumf = 0f;

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 98;
            float d = HalfConv.ToFloat(blk) * dArr[i];
            byte* q3 = blk + 2;
            byte* gas = blk + 2 + 64;
            sbyte* q8 = qsArr + i * 256;
            int q8Off = 0;
            int bsum = 0;

            for (int ib32 = 0; ib32 < 8; ib32++)
            {
                int gOff = ib32 * 4;
                uint aux32 = (uint)(gas[gOff] | (gas[gOff + 1] << 8) | (gas[gOff + 2] << 16) | (gas[gOff + 3] << 24));
                uint ls = 2 * (aux32 >> 28) + 1;
                int sumi = 0;
                int qOff = ib32 * 8;
                for (int l = 0; l < 4; l++)
                {
                    uint grid1 = grid[q3[qOff + 2 * l + 0]];
                    uint grid2 = grid[q3[qOff + 2 * l + 1]];
                    byte signs = ksigns[(int)((aux32 >> (7 * l)) & 127)];
                    for (int j = 0; j < 4; j++)
                    {
                        sumi += (byte)(grid1 >> (8 * j)) * q8[q8Off + j] * ((signs & kmask[j]) != 0 ? -1 : 1);
                        sumi += (byte)(grid2 >> (8 * j)) * q8[q8Off + 4 + j] * ((signs & kmask[j + 4]) != 0 ? -1 : 1);
                    }
                    q8Off += 8;
                }
                bsum += sumi * (int)ls;
            }
            sumf += d * bsum;
        }
        return 0.25f * sumf;
    }

    // ================================================================
    //  IQ2_XXS / IQ3_S · Q8_K Dot Products  (one row, pre-quantized input)
    // ================================================================
    // 2026-08-28: same Q8_K-paired family and construction as IQ2_XS/IQ2_S/IQ3_XXS/IQ4_XS above —
    // both declare vec_dot_type=Q8_K in ggml-cpu.c (ggml_vec_dot_iq2_xxs_q8_K /
    // ggml_vec_dot_iq3_s_q8_K). Unlike those four, IQ2_XXS/IQ3_S already had real (non-fabricated)
    // grid tables and dequantizers from this session's earlier IqCodebooks.cs fix — only the fast
    // matvec path was missing, so this is the exact same technique applied to the two remaining
    // admitted-but-still-on-MatVecDequantFallback IQ formats found by auditing IsSupportedWeightDType
    // against SimdKernels.MatVec's dispatch switch (docs/4-performance/cpu/05-cpu-architecture-kernel-opportunities.md).
    // IQ2_XXS: single scale per 32-element group (like IQ4_XS/IQ3_XXS). IQ3_S: two scales per
    // 32-element group (like IQ2_XS/IQ2_S) plus a qh side-channel bit and RAW (non-ksigns-indexed)
    // sign bytes, structurally IQ3_XXS's grid-lookup shape combined with IQ2_S's qh/sign handling.

    public static void MatVecIq2Xxs(float* output, byte* weights, float* input, int rows, int cols) =>
        MatVecQ8KDispatch(output, weights, input, rows, cols, (cols / 256) * 66, &DotIq2Xxs_Q8K);

    public static float DotIq2Xxs_Q8K(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Avx.IsSupported && Fma.IsSupported)
            return DotIq2Xxs_Q8K_Avx2(row, scratch, cols);
        return DotIq2Xxs_Q8K_Scalar(row, scratch, cols);
    }

    /// <summary>
    /// ggml's <c>ggml_vec_dot_iq2_xxs_q8_K</c> structure: two 32-element groups per step, signs applied by one 64-bit <c>keven_signs_q2xs</c> load per 8 elements and
    /// <c>sign_epi8</c> on the activations, two integer accumulators (integer sums are exact, so order is free). Bit-identical to the previous shuffle/cmpeq version.
    /// </summary>
    private static float DotIq2Xxs_Q8K_Avx2(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var accum = Vector256<float>.Zero;

        fixed (ulong* grid = IqCodebooks.Iq2XxsGrid)
        fixed (ulong* signs64 = IqCodebooks.KevenSigns64)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 66;
                float d = HalfConv.ToFloat(blk) * dArr[i];
                uint* q2 = (uint*)(blk + 2);
                sbyte* q8 = qsArr + i * 256;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;

                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    var q8a = Avx.LoadVector256(q8);
                    var q8b = Avx.LoadVector256(q8 + 32);
                    q8 += 64;
                    uint a0 = q2[0], a1 = q2[1], a2 = q2[2], a3 = q2[3];
                    q2 += 4;
                    var g1 = Vector256.Create(grid[(byte)a0], grid[(byte)(a0 >> 8)], grid[(byte)(a0 >> 16)], grid[a0 >> 24]).AsByte();
                    var g2 = Vector256.Create(grid[(byte)a2], grid[(byte)(a2 >> 8)], grid[(byte)(a2 >> 16)], grid[a2 >> 24]).AsByte();
                    var s1 = Vector256.Create(signs64[a1 & 127], signs64[(a1 >> 7) & 127], signs64[(a1 >> 14) & 127], signs64[(a1 >> 21) & 127]).AsSByte();
                    var s2 = Vector256.Create(signs64[a3 & 127], signs64[(a3 >> 7) & 127], signs64[(a3 >> 14) & 127], signs64[(a3 >> 21) & 127]).AsSByte();
                    var dot1 = Avx2.MultiplyAddAdjacent(g1, Avx2.Sign(q8a, s1));
                    var dot2 = Avx2.MultiplyAddAdjacent(g2, Avx2.Sign(q8b, s2));
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(dot1, Vector256.Create((short)(2 * (a1 >> 28) + 1))));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(dot2, Vector256.Create((short)(2 * (a3 >> 28) + 1))));
                }

                accum = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(Avx2.Add(sumi1, sumi2)), accum);
            }
        }
        return 0.125f * HSum256(accum);
    }

    /// <summary>Scalar reference for <see cref="DotIq2Xxs_Q8K_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotIq2Xxs_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var grid = IqCodebooks.Iq2XxsGrid;
        var ksigns = IqCodebooks.KSignsIq2Xs;
        var kmask = IqCodebooks.KMaskIq2Xs;
        float sumf = 0f;

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 66;
            float d = HalfConv.ToFloat(blk) * dArr[i];
            byte* qs = blk + 2;
            sbyte* q8 = qsArr + i * 256;
            int bsum = 0;

            for (int ib32 = 0; ib32 < 8; ib32++)
            {
                int off = ib32 * 8;
                uint aux0 = (uint)(qs[off] | (qs[off + 1] << 8) | (qs[off + 2] << 16) | (qs[off + 3] << 24));
                uint aux1 = (uint)(qs[off + 4] | (qs[off + 5] << 8) | (qs[off + 6] << 16) | (qs[off + 7] << 24));
                int ls = (int)(2 * (aux1 >> 28) + 1);
                int sumi = 0;
                int q8Off = ib32 * 32;

                for (int l = 0; l < 4; l++)
                {
                    ulong gridVal = grid[(byte)(aux0 >> (8 * l))];
                    byte signs = ksigns[(int)((aux1 >> (7 * l)) & 127)];
                    for (int j = 0; j < 8; j++)
                        sumi += (byte)(gridVal >> (8 * j)) * q8[q8Off + j] * ((signs & kmask[j]) != 0 ? -1 : 1);
                    q8Off += 8;
                }
                bsum += sumi * ls;
            }
            sumf += d * bsum;
        }
        return 0.125f * sumf;
    }

    public static void MatVecIq3S(float* output, byte* weights, float* input, int rows, int cols) =>
        MatVecQ8KDispatch(output, weights, input, rows, cols, (cols / 256) * 110, &DotIq3S_Q8K);

    // ── IQ3_S shared-decode multi-input dots (MTP batched verify) ────────────────────────────────────────────────
    // Microbench 2026-10-08 (tools/kernel-bench-cs, iq3s-multi, one thread; hot and streaming timings identical => compute-bound):
    // reconstructing an IQ3_S weight group (9-bit index build, 16 scalar grid loads, vector assembly, sign-mask expansion) is
    // ~570 of the ~680 ns a row costs; each extra activation only adds ~110 ns. These kernels build the group once and apply
    // it to 2 or 4 Q8_K activations. Per-row integer arithmetic is that of DotIq3S_Q8K_Avx2, so results are bit-identical to
    // N separate single-input dots (verified: 0 relative error). Measured vs N separate dots: N=2 1.85x, N=4 2.70x.

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> Iq3SNegMask(uint signs4)
    {
        var bits = Avx2.And(Avx2.Shuffle(Vector256.Create(signs4).AsByte(), s_iqSignShuffle), s_iqSignBits);
        return Avx2.CompareEqual(bits, s_iqSignBits);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Iq3SMaddubs(Vector256<byte> grid, Vector256<byte> neg, sbyte* q8)
    {
        var q8s = Avx2.Subtract(Avx2.Xor(Avx.LoadVector256((byte*)q8), neg), neg).AsSByte();
        return Avx2.MultiplyAddAdjacent(grid, q8s);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Iq3SGroupPair(byte* qs, byte qh0, byte qh1, int ib32, uint* grid, uint* idx,
        Vector256<uint> idxShift, Vector256<uint> idxMask, out Vector256<byte> g1, out Vector256<byte> g2)
    {
        var lo1 = Avx2.ConvertToVector256Int32(qs + ib32 * 8).AsUInt32();
        var lo2 = Avx2.ConvertToVector256Int32(qs + ib32 * 8 + 8).AsUInt32();
        var hi1 = Avx2.And(Avx2.ShiftLeftLogicalVariable(Vector256.Create((uint)qh0), idxShift), idxMask);
        var hi2 = Avx2.And(Avx2.ShiftLeftLogicalVariable(Vector256.Create((uint)qh1), idxShift), idxMask);
        Avx.Store(idx, Avx2.Or(lo1, hi1));
        g1 = Vector256.Create(grid[idx[0]], grid[idx[1]], grid[idx[2]], grid[idx[3]],
            grid[idx[4]], grid[idx[5]], grid[idx[6]], grid[idx[7]]).AsByte();
        Avx.Store(idx + 8, Avx2.Or(lo2, hi2));
        g2 = Vector256.Create(grid[idx[8]], grid[idx[9]], grid[idx[10]], grid[idx[11]],
            grid[idx[12]], grid[idx[13]], grid[idx[14]], grid[idx[15]]).AsByte();
    }

    /// <summary>One IQ3_S row against two Q8_K activations; the weight group is reconstructed once.</summary>
    internal static void DotIq3S_Q8K_2In(byte* row, byte* s0, byte* s1, int cols, out float r0, out float r1)
    {
        int nb = cols / 256;
        float* d0 = (float*)s0; float* d1 = (float*)s1;
        sbyte* qa0 = (sbyte*)(s0 + nb * 4); sbyte* qa1 = (sbyte*)(s1 + nb * 4);
        var idxShift = Vector256.Create(8u, 7u, 6u, 5u, 4u, 3u, 2u, 1u);
        var idxMask = Vector256.Create(256u);
        uint* idx = stackalloc uint[16];
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        fixed (uint* grid = IqCodebooks.Iq3SGrid)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 110;
                float dh = HalfConv.ToFloat(blk);
                byte* qs = blk + 2, qh = blk + 66, signs = blk + 74, scales = blk + 106;
                sbyte* q0 = qa0 + i * 256; sbyte* q1 = qa1 + i * 256;
                var sum0 = Vector256<int>.Zero; var sum1 = Vector256<int>.Zero;
                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    int sc = scales[ib32 >> 1];
                    var ls1 = Vector256.Create((short)(2 * (sc & 0xF) + 1));
                    var ls2 = Vector256.Create((short)(2 * (sc >> 4) + 1));
                    Iq3SGroupPair(qs, qh[ib32], qh[ib32 + 1], ib32, grid, idx, idxShift, idxMask, out var g1, out var g2);
                    var n1 = Iq3SNegMask(*(uint*)(signs + ib32 * 4));
                    var n2 = Iq3SNegMask(*(uint*)(signs + ib32 * 4 + 4));
                    int o1 = ib32 * 32, o2 = o1 + 32;
                    sum0 = Avx2.Add(sum0, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q0 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q0 + o2), ls2)));
                    sum1 = Avx2.Add(sum1, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q1 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q1 + o2), ls2)));
                }
                acc0 = Fma.MultiplyAdd(Vector256.Create(dh * d0[i]), Avx.ConvertToVector256Single(sum0), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.Create(dh * d1[i]), Avx.ConvertToVector256Single(sum1), acc1);
            }
        }
        r0 = HSum256(acc0); r1 = HSum256(acc1);
    }

    /// <summary>One IQ3_S row against four Q8_K activations; the weight group is reconstructed once.</summary>
    internal static void DotIq3S_Q8K_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float r0, out float r1, out float r2, out float r3)
    {
        int nb = cols / 256;
        float* d0 = (float*)s0; float* d1 = (float*)s1; float* d2 = (float*)s2; float* d3 = (float*)s3;
        sbyte* qa0 = (sbyte*)(s0 + nb * 4); sbyte* qa1 = (sbyte*)(s1 + nb * 4);
        sbyte* qa2 = (sbyte*)(s2 + nb * 4); sbyte* qa3 = (sbyte*)(s3 + nb * 4);
        var idxShift = Vector256.Create(8u, 7u, 6u, 5u, 4u, 3u, 2u, 1u);
        var idxMask = Vector256.Create(256u);
        uint* idx = stackalloc uint[16];
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero; var acc3 = Vector256<float>.Zero;
        fixed (uint* grid = IqCodebooks.Iq3SGrid)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 110;
                float dh = HalfConv.ToFloat(blk);
                byte* qs = blk + 2, qh = blk + 66, signs = blk + 74, scales = blk + 106;
                sbyte* q0 = qa0 + i * 256; sbyte* q1 = qa1 + i * 256; sbyte* q2 = qa2 + i * 256; sbyte* q3 = qa3 + i * 256;
                var sum0 = Vector256<int>.Zero; var sum1 = Vector256<int>.Zero;
                var sum2 = Vector256<int>.Zero; var sum3 = Vector256<int>.Zero;
                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    int sc = scales[ib32 >> 1];
                    var ls1 = Vector256.Create((short)(2 * (sc & 0xF) + 1));
                    var ls2 = Vector256.Create((short)(2 * (sc >> 4) + 1));
                    Iq3SGroupPair(qs, qh[ib32], qh[ib32 + 1], ib32, grid, idx, idxShift, idxMask, out var g1, out var g2);
                    var n1 = Iq3SNegMask(*(uint*)(signs + ib32 * 4));
                    var n2 = Iq3SNegMask(*(uint*)(signs + ib32 * 4 + 4));
                    int o1 = ib32 * 32, o2 = o1 + 32;
                    sum0 = Avx2.Add(sum0, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q0 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q0 + o2), ls2)));
                    sum1 = Avx2.Add(sum1, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q1 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q1 + o2), ls2)));
                    sum2 = Avx2.Add(sum2, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q2 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q2 + o2), ls2)));
                    sum3 = Avx2.Add(sum3, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q3 + o1), ls1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q3 + o2), ls2)));
                }
                acc0 = Fma.MultiplyAdd(Vector256.Create(dh * d0[i]), Avx.ConvertToVector256Single(sum0), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.Create(dh * d1[i]), Avx.ConvertToVector256Single(sum1), acc1);
                acc2 = Fma.MultiplyAdd(Vector256.Create(dh * d2[i]), Avx.ConvertToVector256Single(sum2), acc2);
                acc3 = Fma.MultiplyAdd(Vector256.Create(dh * d3[i]), Avx.ConvertToVector256Single(sum3), acc3);
            }
        }
        r0 = HSum256(acc0); r1 = HSum256(acc1); r2 = HSum256(acc2); r3 = HSum256(acc3);
    }

    // ── IQ3_XXS / IQ2_S shared-decode multi-input dots: grid lookups and sign vectors built once per group, then applied to
    // N Q8_K activations. Same per-row arithmetic as DotIq3Xxs_Q8K_Avx2 / DotIq2S_Q8K_Avx2 (bit-identical, tested).

    /// <summary>One Iq3Xxs row against 2 Q8_K activations; the weight group is reconstructed once.</summary>
    internal static void DotIq3Xxs_Q8K_2In(byte* row, byte* s0, byte* s1, int cols, out float r0, out float r1)
    {
        int nb = cols / 256;
        float* d0 = (float*)s0; sbyte* qa0 = (sbyte*)(s0 + nb * 4); var acc0 = Vector256<float>.Zero;
        float* d1 = (float*)s1; sbyte* qa1 = (sbyte*)(s1 + nb * 4); var acc1 = Vector256<float>.Zero;
        fixed (uint* grid = IqCodebooks.Iq3XxsGrid)
        fixed (ulong* signs64 = IqCodebooks.KevenSigns64)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 98;
                float dh = HalfConv.ToFloat(blk);
                byte* qg = blk + 2;
                uint* gas = (uint*)(blk + 66);
                sbyte* q0 = qa0 + i * 256; var sum0 = Vector256<int>.Zero;
                sbyte* q1 = qa1 + i * 256; var sum1 = Vector256<int>.Zero;
                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    int o = ib32 * 32;
                    var g1 = Vector256.Create(grid[qg[0]], grid[qg[1]], grid[qg[2]], grid[qg[3]], grid[qg[4]], grid[qg[5]], grid[qg[6]], grid[qg[7]]).AsByte();
                    var g2 = Vector256.Create(grid[qg[8]], grid[qg[9]], grid[qg[10]], grid[qg[11]], grid[qg[12]], grid[qg[13]], grid[qg[14]], grid[qg[15]]).AsByte();
                    qg += 16;
                    uint a0 = gas[0], a1 = gas[1];
                    gas += 2;
                    var sg1 = Vector256.Create(signs64[a0 & 127], signs64[(a0 >> 7) & 127], signs64[(a0 >> 14) & 127], signs64[(a0 >> 21) & 127]).AsSByte();
                    var sg2 = Vector256.Create(signs64[a1 & 127], signs64[(a1 >> 7) & 127], signs64[(a1 >> 14) & 127], signs64[(a1 >> 21) & 127]).AsSByte();
                    var ls1 = Vector256.Create((short)(2 * (a0 >> 28) + 1));
                    var ls2 = Vector256.Create((short)(2 * (a1 >> 28) + 1));
                    sum0 = Avx2.Add(sum0, Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g1, Avx2.Sign(Avx.LoadVector256(q0 + o), sg1)), ls1), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g2, Avx2.Sign(Avx.LoadVector256(q0 + o + 32), sg2)), ls2)));
                    sum1 = Avx2.Add(sum1, Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g1, Avx2.Sign(Avx.LoadVector256(q1 + o), sg1)), ls1), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g2, Avx2.Sign(Avx.LoadVector256(q1 + o + 32), sg2)), ls2)));
                }
                acc0 = Fma.MultiplyAdd(Vector256.Create(dh * d0[i]), Avx.ConvertToVector256Single(sum0), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.Create(dh * d1[i]), Avx.ConvertToVector256Single(sum1), acc1);
            }
        }
        r0 = 0.25f * HSum256(acc0); r1 = 0.25f * HSum256(acc1); 
    }

    /// <summary>One Iq3Xxs row against 4 Q8_K activations; the weight group is reconstructed once.</summary>
    internal static void DotIq3Xxs_Q8K_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols, out float r0, out float r1, out float r2, out float r3)
    {
        int nb = cols / 256;
        float* d0 = (float*)s0; sbyte* qa0 = (sbyte*)(s0 + nb * 4); var acc0 = Vector256<float>.Zero;
        float* d1 = (float*)s1; sbyte* qa1 = (sbyte*)(s1 + nb * 4); var acc1 = Vector256<float>.Zero;
        float* d2 = (float*)s2; sbyte* qa2 = (sbyte*)(s2 + nb * 4); var acc2 = Vector256<float>.Zero;
        float* d3 = (float*)s3; sbyte* qa3 = (sbyte*)(s3 + nb * 4); var acc3 = Vector256<float>.Zero;
        fixed (uint* grid = IqCodebooks.Iq3XxsGrid)
        fixed (ulong* signs64 = IqCodebooks.KevenSigns64)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 98;
                float dh = HalfConv.ToFloat(blk);
                byte* qg = blk + 2;
                uint* gas = (uint*)(blk + 66);
                sbyte* q0 = qa0 + i * 256; var sum0 = Vector256<int>.Zero;
                sbyte* q1 = qa1 + i * 256; var sum1 = Vector256<int>.Zero;
                sbyte* q2 = qa2 + i * 256; var sum2 = Vector256<int>.Zero;
                sbyte* q3 = qa3 + i * 256; var sum3 = Vector256<int>.Zero;
                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    int o = ib32 * 32;
                    var g1 = Vector256.Create(grid[qg[0]], grid[qg[1]], grid[qg[2]], grid[qg[3]], grid[qg[4]], grid[qg[5]], grid[qg[6]], grid[qg[7]]).AsByte();
                    var g2 = Vector256.Create(grid[qg[8]], grid[qg[9]], grid[qg[10]], grid[qg[11]], grid[qg[12]], grid[qg[13]], grid[qg[14]], grid[qg[15]]).AsByte();
                    qg += 16;
                    uint a0 = gas[0], a1 = gas[1];
                    gas += 2;
                    var sg1 = Vector256.Create(signs64[a0 & 127], signs64[(a0 >> 7) & 127], signs64[(a0 >> 14) & 127], signs64[(a0 >> 21) & 127]).AsSByte();
                    var sg2 = Vector256.Create(signs64[a1 & 127], signs64[(a1 >> 7) & 127], signs64[(a1 >> 14) & 127], signs64[(a1 >> 21) & 127]).AsSByte();
                    var ls1 = Vector256.Create((short)(2 * (a0 >> 28) + 1));
                    var ls2 = Vector256.Create((short)(2 * (a1 >> 28) + 1));
                    sum0 = Avx2.Add(sum0, Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g1, Avx2.Sign(Avx.LoadVector256(q0 + o), sg1)), ls1), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g2, Avx2.Sign(Avx.LoadVector256(q0 + o + 32), sg2)), ls2)));
                    sum1 = Avx2.Add(sum1, Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g1, Avx2.Sign(Avx.LoadVector256(q1 + o), sg1)), ls1), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g2, Avx2.Sign(Avx.LoadVector256(q1 + o + 32), sg2)), ls2)));
                    sum2 = Avx2.Add(sum2, Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g1, Avx2.Sign(Avx.LoadVector256(q2 + o), sg1)), ls1), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g2, Avx2.Sign(Avx.LoadVector256(q2 + o + 32), sg2)), ls2)));
                    sum3 = Avx2.Add(sum3, Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g1, Avx2.Sign(Avx.LoadVector256(q3 + o), sg1)), ls1), Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(g2, Avx2.Sign(Avx.LoadVector256(q3 + o + 32), sg2)), ls2)));
                }
                acc0 = Fma.MultiplyAdd(Vector256.Create(dh * d0[i]), Avx.ConvertToVector256Single(sum0), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.Create(dh * d1[i]), Avx.ConvertToVector256Single(sum1), acc1);
                acc2 = Fma.MultiplyAdd(Vector256.Create(dh * d2[i]), Avx.ConvertToVector256Single(sum2), acc2);
                acc3 = Fma.MultiplyAdd(Vector256.Create(dh * d3[i]), Avx.ConvertToVector256Single(sum3), acc3);
            }
        }
        r0 = 0.25f * HSum256(acc0); r1 = 0.25f * HSum256(acc1); r2 = 0.25f * HSum256(acc2); r3 = 0.25f * HSum256(acc3); 
    }

    /// <summary>One Iq2S row against 2 Q8_K activations; the weight group is reconstructed once.</summary>
    internal static void DotIq2S_Q8K_2In(byte* row, byte* s0, byte* s1, int cols, out float r0, out float r1)
    {
        int nb = cols / 256;
        float* d0 = (float*)s0; sbyte* qa0 = (sbyte*)(s0 + nb * 4); var acc0 = Vector256<float>.Zero;
        float* d1 = (float*)s1; sbyte* qa1 = (sbyte*)(s1 + nb * 4); var acc1 = Vector256<float>.Zero;
        var laneStep = Vector256.Create(IqScaleLaneStep).AsUInt16();
        fixed (ulong* grid = IqCodebooks.Iq2SGrid)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 82;
                float dh = HalfConv.ToFloat(blk);
                byte* ql = blk + 2;
                byte* signs = blk + 34;
                byte* qh = blk + 66;
                byte* scales = blk + 74;
                sbyte* q0 = qa0 + i * 256; var sum0 = Vector256<int>.Zero;
                sbyte* q1 = qa1 + i * 256; var sum1 = Vector256<int>.Zero;
                var sc16 = IqScales16(scales).AsByte();
                var shuf = Vector256.Create((ushort)0x0100).AsByte();
                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    int o = ib32 * 32;
                    int h0 = qh[ib32], h1 = qh[ib32 + 1];
                    var g1 = Vector256.Create(grid[ql[0] | ((h0 << 8) & 0x300)], grid[ql[1] | ((h0 << 6) & 0x300)], grid[ql[2] | ((h0 << 4) & 0x300)], grid[ql[3] | ((h0 << 2) & 0x300)]).AsByte();
                    var g2 = Vector256.Create(grid[ql[4] | ((h1 << 8) & 0x300)], grid[ql[5] | ((h1 << 6) & 0x300)], grid[ql[6] | ((h1 << 4) & 0x300)], grid[ql[7] | ((h1 << 2) & 0x300)]).AsByte();
                    var n1 = Iq3SNegMask(*(uint*)signs);
                    var n2 = Iq3SNegMask(*(uint*)(signs + 4));
                    ql += 8; signs += 8;
                    var sv1 = Avx2.Shuffle(sc16, shuf).AsInt16();
                    shuf = Avx2.Add(shuf.AsUInt16(), laneStep).AsByte();
                    var sv2 = Avx2.Shuffle(sc16, shuf).AsInt16();
                    shuf = Avx2.Add(shuf.AsUInt16(), laneStep).AsByte();
                    sum0 = Avx2.Add(sum0, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q0 + o), sv1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q0 + o + 32), sv2)));
                    sum1 = Avx2.Add(sum1, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q1 + o), sv1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q1 + o + 32), sv2)));
                }
                acc0 = Fma.MultiplyAdd(Vector256.Create(dh * d0[i]), Avx.ConvertToVector256Single(sum0), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.Create(dh * d1[i]), Avx.ConvertToVector256Single(sum1), acc1);
            }
        }
        r0 = 0.125f * HSum256(acc0); r1 = 0.125f * HSum256(acc1); 
    }

    /// <summary>One Iq2S row against 4 Q8_K activations; the weight group is reconstructed once.</summary>
    internal static void DotIq2S_Q8K_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols, out float r0, out float r1, out float r2, out float r3)
    {
        int nb = cols / 256;
        float* d0 = (float*)s0; sbyte* qa0 = (sbyte*)(s0 + nb * 4); var acc0 = Vector256<float>.Zero;
        float* d1 = (float*)s1; sbyte* qa1 = (sbyte*)(s1 + nb * 4); var acc1 = Vector256<float>.Zero;
        float* d2 = (float*)s2; sbyte* qa2 = (sbyte*)(s2 + nb * 4); var acc2 = Vector256<float>.Zero;
        float* d3 = (float*)s3; sbyte* qa3 = (sbyte*)(s3 + nb * 4); var acc3 = Vector256<float>.Zero;
        var laneStep = Vector256.Create(IqScaleLaneStep).AsUInt16();
        fixed (ulong* grid = IqCodebooks.Iq2SGrid)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 82;
                float dh = HalfConv.ToFloat(blk);
                byte* ql = blk + 2;
                byte* signs = blk + 34;
                byte* qh = blk + 66;
                byte* scales = blk + 74;
                sbyte* q0 = qa0 + i * 256; var sum0 = Vector256<int>.Zero;
                sbyte* q1 = qa1 + i * 256; var sum1 = Vector256<int>.Zero;
                sbyte* q2 = qa2 + i * 256; var sum2 = Vector256<int>.Zero;
                sbyte* q3 = qa3 + i * 256; var sum3 = Vector256<int>.Zero;
                var sc16 = IqScales16(scales).AsByte();
                var shuf = Vector256.Create((ushort)0x0100).AsByte();
                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    int o = ib32 * 32;
                    int h0 = qh[ib32], h1 = qh[ib32 + 1];
                    var g1 = Vector256.Create(grid[ql[0] | ((h0 << 8) & 0x300)], grid[ql[1] | ((h0 << 6) & 0x300)], grid[ql[2] | ((h0 << 4) & 0x300)], grid[ql[3] | ((h0 << 2) & 0x300)]).AsByte();
                    var g2 = Vector256.Create(grid[ql[4] | ((h1 << 8) & 0x300)], grid[ql[5] | ((h1 << 6) & 0x300)], grid[ql[6] | ((h1 << 4) & 0x300)], grid[ql[7] | ((h1 << 2) & 0x300)]).AsByte();
                    var n1 = Iq3SNegMask(*(uint*)signs);
                    var n2 = Iq3SNegMask(*(uint*)(signs + 4));
                    ql += 8; signs += 8;
                    var sv1 = Avx2.Shuffle(sc16, shuf).AsInt16();
                    shuf = Avx2.Add(shuf.AsUInt16(), laneStep).AsByte();
                    var sv2 = Avx2.Shuffle(sc16, shuf).AsInt16();
                    shuf = Avx2.Add(shuf.AsUInt16(), laneStep).AsByte();
                    sum0 = Avx2.Add(sum0, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q0 + o), sv1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q0 + o + 32), sv2)));
                    sum1 = Avx2.Add(sum1, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q1 + o), sv1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q1 + o + 32), sv2)));
                    sum2 = Avx2.Add(sum2, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q2 + o), sv1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q2 + o + 32), sv2)));
                    sum3 = Avx2.Add(sum3, Avx2.Add(Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g1, n1, q3 + o), sv1), Avx2.MultiplyAddAdjacent(Iq3SMaddubs(g2, n2, q3 + o + 32), sv2)));
                }
                acc0 = Fma.MultiplyAdd(Vector256.Create(dh * d0[i]), Avx.ConvertToVector256Single(sum0), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.Create(dh * d1[i]), Avx.ConvertToVector256Single(sum1), acc1);
                acc2 = Fma.MultiplyAdd(Vector256.Create(dh * d2[i]), Avx.ConvertToVector256Single(sum2), acc2);
                acc3 = Fma.MultiplyAdd(Vector256.Create(dh * d3[i]), Avx.ConvertToVector256Single(sum3), acc3);
            }
        }
        r0 = 0.125f * HSum256(acc0); r1 = 0.125f * HSum256(acc1); r2 = 0.125f * HSum256(acc2); r3 = 0.125f * HSum256(acc3); 
    }


    /// <summary>True when <paramref name="dtype"/> has a shared-decode multi-input kernel (MatVec2In/MatVec4In amortise the
    /// weight reconstruction, not just the weight read) and the shape fits it. Per-row arithmetic equals the single-input dot's.</summary>
    public static bool HasSharedDecodeMultiInput(DType dtype, int cols) =>
        (dtype == DType.IQ3_S || dtype == DType.IQ4_XS || dtype == DType.IQ3_XXS || dtype == DType.IQ2_S) && cols % 256 == 0 && Avx2.IsSupported && Fma.IsSupported;

    public static float DotIq3S_Q8K(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Avx.IsSupported && Fma.IsSupported)
            return DotIq3S_Q8K_Avx2(row, scratch, cols);
        return DotIq3S_Q8K_Scalar(row, scratch, cols);
    }

    private static float DotIq3S_Q8K_Avx2(byte* row, byte* scratch, int cols)
    {
        // Mirrors ggml's AVX2 ggml_vec_dot_iq3_s_q8_K: the 9-bit grid indices of each 32-weight group are built in one
        // vector (qs bytes zero-extended, bit k of qh shifted to bit 8 of lane k), then looked up by pointer (ggml notes
        // a hardware gather is slower on Ryzen); signs go through IqSignedMaddubs.
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var idxShift = Vector256.Create(8u, 7u, 6u, 5u, 4u, 3u, 2u, 1u);
        var idxMask = Vector256.Create(256u);
        uint* idx = stackalloc uint[16];
        var accum = Vector256<float>.Zero;
        var signShuf = s_iqSignShuffle;
        var signBits = s_iqSignBits;

        fixed (uint* grid = IqCodebooks.Iq3SGrid)
        {
            for (int i = 0; i < nb; i++)
            {
                byte* blk = row + i * 110;
                float d = HalfConv.ToFloat(blk) * dArr[i];
                byte* qs = blk + 2;
                byte* qh = blk + 2 + 64;
                byte* signs = blk + 2 + 64 + 8;
                byte* scales = blk + 2 + 64 + 8 + 32;
                sbyte* q8 = qsArr + i * 256;
                var sumi1 = Vector256<int>.Zero;
                var sumi2 = Vector256<int>.Zero;

                for (int ib32 = 0; ib32 < 8; ib32 += 2)
                {
                    int sc = scales[ib32 >> 1];
                    int ls1 = 2 * (sc & 0xF) + 1, ls2 = 2 * (sc >> 4) + 1;
                    var lo1 = Avx2.ConvertToVector256Int32(qs + ib32 * 8).AsUInt32();
                    var lo2 = Avx2.ConvertToVector256Int32(qs + ib32 * 8 + 8).AsUInt32();
                    var hi1 = Avx2.And(Avx2.ShiftLeftLogicalVariable(Vector256.Create((uint)qh[ib32]), idxShift), idxMask);
                    var hi2 = Avx2.And(Avx2.ShiftLeftLogicalVariable(Vector256.Create((uint)qh[ib32 + 1]), idxShift), idxMask);
                    Avx.Store(idx, Avx2.Or(lo1, hi1));
                    var g1 = Vector256.Create(grid[idx[0]], grid[idx[1]], grid[idx[2]], grid[idx[3]],
                        grid[idx[4]], grid[idx[5]], grid[idx[6]], grid[idx[7]]).AsByte();
                    Avx.Store(idx + 8, Avx2.Or(lo2, hi2));
                    var g2 = Vector256.Create(grid[idx[8]], grid[idx[9]], grid[idx[10]], grid[idx[11]],
                        grid[idx[12]], grid[idx[13]], grid[idx[14]], grid[idx[15]]).AsByte();
                    var p1 = IqSignedMaddubs(g1, *(uint*)(signs + ib32 * 4), q8 + ib32 * 32, signShuf, signBits);
                    var p2 = IqSignedMaddubs(g2, *(uint*)(signs + ib32 * 4 + 4), q8 + ib32 * 32 + 32, signShuf, signBits);
                    sumi1 = Avx2.Add(sumi1, Avx2.MultiplyAddAdjacent(p1, Vector256.Create((short)ls1)));
                    sumi2 = Avx2.Add(sumi2, Avx2.MultiplyAddAdjacent(p2, Vector256.Create((short)ls2)));
                }

                accum = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(Avx2.Add(sumi1, sumi2)), accum);
            }
        }
        return HSum256(accum); // ggml_vec_dot_iq3_s_q8_K: *s = sumf (no 0.25, unlike IQ3_XXS)
    }

    /// <summary>Scalar reference for <see cref="DotIq3S_Q8K_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotIq3S_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var grid = IqCodebooks.Iq3SGrid;
        var kmask = IqCodebooks.KMaskIq2Xs;
        float sumf = 0f;

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 110;
            float d = HalfConv.ToFloat(blk) * dArr[i];
            byte* qs = blk + 2;
            byte* qh = blk + 2 + 64;
            byte* signs = blk + 2 + 64 + 8;
            byte* scales = blk + 2 + 64 + 8 + 32;
            sbyte* q8 = qsArr + i * 256;
            int bsum = 0;
            int qsOff = 0, signsOff = 0;

            for (int ib32 = 0; ib32 < 8; ib32 += 2)
            {
                int ls1 = 2 * (scales[ib32 / 2] & 0xF) + 1;
                int ls2 = 2 * (scales[ib32 / 2] >> 4) + 1;

                for (int half = 0; half < 2; half++)
                {
                    int ls = half == 0 ? ls1 : ls2;
                    byte qhByte = qh[ib32 + half];
                    int sumi = 0;
                    int q8Off = (ib32 + half) * 32;

                    for (int l = 0; l < 4; l++)
                    {
                        uint g1 = grid[qs[qsOff + 2 * l] | ((uint)(qhByte << (8 - 2 * l)) & 256)];
                        uint g2 = grid[qs[qsOff + 2 * l + 1] | ((uint)(qhByte << (7 - 2 * l)) & 256)];
                        byte s = signs[signsOff + l];
                        for (int j = 0; j < 4; j++)
                        {
                            sumi += (byte)(g1 >> (8 * j)) * q8[q8Off + j] * ((s & kmask[j]) != 0 ? -1 : 1);
                            sumi += (byte)(g2 >> (8 * j)) * q8[q8Off + 4 + j] * ((s & kmask[j + 4]) != 0 ? -1 : 1);
                        }
                        q8Off += 8;
                    }
                    bsum += sumi * ls;
                    qsOff += 8;
                    signsOff += 4;
                }
            }
            sumf += d * bsum;
        }
        return sumf; // ggml: *s = sumf
    }

    // ================================================================
    //  IQ1_S · Q8_K Dot Product (Backlog A, docs/4-performance/cpu/05-cpu-architecture-kernel-opportunities.md)
    // ================================================================
    // Mirrors ggml_vec_dot_iq1_s_q8_K (examples/ggml/src/ggml-cpu/quants.c). Same Q8_K family as
    // the six kernels above, and reuses their QuantizeRowToQ8K/Q8KScratchBytes scratch directly --
    // no new activation-quant infra needed, unlike IQ1_S's dequant/grid work (IqCodebooks.Iq1sGrid,
    // Dequantize.DequantIq1S). Two things distinguish this format from the IQ2/IQ3 family it
    // otherwise resembles: (1) grid entries are already-signed int8 values, so the AVX2 gather
    // step is a plain copy, no per-element sign lookup/negate; (2) the dot has a second summand
    // (`sumi1`) built from the Q8_K activation's precomputed `bsums` field (one 16-bit sum per
    // 16-element sub-group) and a single global-sign `delta` per 32-element group -- this is a
    // per-group scalar correction, not a per-element one, so it's computed alongside the
    // vectorized main term rather than needing its own reduction.

    public static void MatVecIq1S(float* output, byte* weights, float* input, int rows, int cols) =>
        MatVecQ8KDispatch(output, weights, input, rows, cols, (cols / 256) * 50, &DotIq1S_Q8K);

    public static float DotIq1S_Q8K(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Avx.IsSupported)
            return DotIq1S_Q8K_Avx2(row, scratch, cols);
        return DotIq1S_Q8K_Scalar(row, scratch, cols);
    }

    private static float DotIq1S_Q8K_Avx2(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        short* bsumsArr = (short*)(scratch + nb * 4 + nb * 256);
        var grid = IqCodebooks.Iq1sGrid;
        float accum = 0f;
        sbyte* gbuf = stackalloc sbyte[32];

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 50;
            float dW = HalfConv.ToFloat(blk);
            byte* qs = blk + 2;
            byte* qh = blk + 34;
            sbyte* q8 = qsArr + i * 256;
            short* bsums = bsumsArr + i * 16;
            float dA = dArr[i];

            var sumiVec = Vector256<int>.Zero;
            int sumi1 = 0;
            int qsOff = 0;

            for (int ib = 0; ib < 8; ib++)
            {
                int qhVal = qh[ib * 2] | (qh[ib * 2 + 1] << 8);
                int ls = 2 * ((qhVal >> 12) & 7) + 1;
                int delta = (qhVal & 0x8000) != 0 ? -1 : 1;

                for (int l = 0; l < 4; l++)
                {
                    int idx = qs[qsOff + l] | (((qhVal >> (3 * l)) & 7) << 8);
                    ulong gridVal = grid[idx];
                    for (int j = 0; j < 8; j++)
                        gbuf[l * 8 + j] = (sbyte)(byte)(gridVal >> (8 * j));
                }

                var gridVec = Avx.LoadVector256(gbuf);
                var q8Vec = Avx.LoadVector256((sbyte*)(q8 + ib * 32));
                var ax = Avx2.Abs(gridVec);
                var sy = Avx2.Sign(q8Vec, gridVec);
                var p16 = Avx2.MultiplyAddAdjacent(ax, sy);
                sumiVec = Avx2.Add(sumiVec, Avx2.MultiplyAddAdjacent(p16, Vector256.Create((short)ls)));

                sumi1 += ls * delta * (bsums[2 * ib] + bsums[2 * ib + 1]);
                qsOff += 4;
            }

            int sumi = HSumI32_256(sumiVec);
            accum += dW * dA * (sumi + IqCodebooks.Iq1sDelta * sumi1);
        }
        return accum;
    }

    /// <summary>Scalar reference for <see cref="DotIq1S_Q8K_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotIq1S_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        short* bsumsArr = (short*)(scratch + nb * 4 + nb * 256);
        var grid = IqCodebooks.Iq1sGrid;
        float accum = 0f;

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 50;
            float dW = HalfConv.ToFloat(blk);
            byte* qs = blk + 2;
            byte* qh = blk + 34;
            sbyte* q8 = qsArr + i * 256;
            short* bsums = bsumsArr + i * 16;
            float dA = dArr[i];

            int sumi = 0, sumi1 = 0;
            int qsOff = 0, q8Off = 0;
            for (int ib = 0; ib < 8; ib++)
            {
                int qhVal = qh[ib * 2] | (qh[ib * 2 + 1] << 8);
                int ls = 2 * ((qhVal >> 12) & 7) + 1;
                int delta = (qhVal & 0x8000) != 0 ? -1 : 1;
                int lsum = 0;
                for (int l = 0; l < 4; l++)
                {
                    int idx = qs[qsOff + l] | (((qhVal >> (3 * l)) & 7) << 8);
                    ulong gridVal = grid[idx];
                    for (int j = 0; j < 8; j++)
                        lsum += q8[q8Off + j] * (sbyte)(byte)(gridVal >> (8 * j));
                    q8Off += 8;
                }
                sumi += ls * lsum;
                sumi1 += ls * delta * (bsums[2 * ib] + bsums[2 * ib + 1]);
                qsOff += 4;
            }
            accum += dW * dA * (sumi + IqCodebooks.Iq1sDelta * sumi1);
        }
        return accum;
    }

    // ================================================================
    //  IQ1_M · Q8_K Dot Product (Backlog A) — SCALAR-ONLY, deliberately.
    // ================================================================
    // Mirrors ggml_vec_dot_iq1_m_q8_K exactly, used ONLY as the independent cross-check oracle
    // for Dequantize.DequantIq1M (see SimdKernelsIq1MTests.cs) — NOT wired into
    // SimdKernels.MatVec's dispatch, and no AVX2 version was written. This is a deliberate
    // efficiency call, not an oversight: IQ1_S (same 2048-entry grid, same per-element gather
    // shape, LESS bookkeeping than IQ1_M needs) measured a real, repeated ~0.80-0.86x vs
    // MatVecDequantFallback and was declined for the same reason (see IQ1_S's dispatch-switch
    // comment). IQ1_M needs strictly more per-group work than IQ1_S (two sub-scales instead of
    // one, an extra `sum2`/delta reduction alongside the grid dot, twice as many qh-derived grid
    // indices to compute), so it would need to overcome a bigger overhead gap to win where IQ1_S
    // already lost by a comfortable margin -- not impossible, but unlikely enough that writing
    // and measuring a full AVX2 port isn't a good use of time on the evidence already in hand.
    // Unlike IQ1_S, IQ1_M's dequantizer never gets a fast-matvec companion at all here; the
    // correctness deliverable (the format loads and runs via MatVecDequantFallback) stands on its
    // own. Revisit if a real IQ1_M checkpoint's profile ever shows this mattering.
    internal static float DotIq1M_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        var grid = IqCodebooks.Iq1sGrid;
        float accum = 0f;

        int* idx = stackalloc int[4];
        int* delta = stackalloc int[4];

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 56;
            byte* qs = blk;
            byte* qh = blk + 32;
            byte* scalesBytes = blk + 48;
            sbyte* q8 = qsArr + i * 256;
            float dA = dArr[i];

            int sc0 = scalesBytes[0] | (scalesBytes[1] << 8);
            int sc1 = scalesBytes[2] | (scalesBytes[3] << 8);
            int sc2 = scalesBytes[4] | (scalesBytes[5] << 8);
            int sc3 = scalesBytes[6] | (scalesBytes[7] << 8);
            int scaleBits = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
            float dW = HalfToFloat((byte)(scaleBits & 0xFF), (byte)((scaleBits >> 8) & 0xFF));

            int sumi1 = 0, sumi2 = 0;
            int qsOff = 0, qhOff = 0, q8Off = 0;

            for (int ib = 0; ib < 8; ib++)
            {
                byte qh0 = qh[qhOff];
                byte qh1 = qh[qhOff + 1];
                idx[0] = qs[qsOff] | ((qh0 << 8) & 0x700);
                idx[1] = qs[qsOff + 1] | ((qh0 << 4) & 0x700);
                idx[2] = qs[qsOff + 2] | ((qh1 << 8) & 0x700);
                idx[3] = qs[qsOff + 3] | ((qh1 << 4) & 0x700);
                delta[0] = (qh0 & 0x08) != 0 ? -1 : 1;
                delta[1] = (qh0 & 0x80) != 0 ? -1 : 1;
                delta[2] = (qh1 & 0x08) != 0 ? -1 : 1;
                delta[3] = (qh1 & 0x80) != 0 ? -1 : 1;

                int sum1_0 = 0, sum1_1 = 0, sum2_0 = 0, sum2_1 = 0;
                for (int l = 0; l < 4; l++)
                {
                    ulong gv = grid[idx[l]];
                    int lsum1 = 0, lsum2 = 0;
                    for (int j = 0; j < 8; j++)
                    {
                        sbyte gvj = (sbyte)(byte)(gv >> (8 * j));
                        lsum1 += q8[q8Off + j] * gvj;
                        lsum2 += q8[q8Off + j];
                    }
                    q8Off += 8;
                    if (l < 2) { sum1_0 += lsum1; sum2_0 += lsum2 * delta[l]; }
                    else { sum1_1 += lsum1; sum2_1 += lsum2 * delta[l]; }
                }

                int scWord = (ib / 2) switch { 0 => sc0, 1 => sc1, 2 => sc2, _ => sc3 };
                int shift = 6 * (ib % 2);
                int ls1 = 2 * ((scWord >> (shift + 0)) & 7) + 1;
                int ls2 = 2 * ((scWord >> (shift + 3)) & 7) + 1;

                sumi1 += sum1_0 * ls1 + sum1_1 * ls2;
                sumi2 += sum2_0 * ls1 + sum2_1 * ls2;

                qsOff += 4;
                qhOff += 2;
            }
            accum += dW * dA * (sumi1 + IqCodebooks.Iq1sDelta * sumi2);
        }
        return accum;
    }

    // ================================================================
    //  TQ2_0 / TQ1_0 · Q8_K Dot Products (Backlog C, docs/4-performance/cpu/05-cpu-architecture-kernel-opportunities.md)
    // ================================================================
    // Weights of three values, 256 to a block with one scale. Both pair with Q8_K inputs (ggml_vec_dot_tq{1,2}_0_q8_K).

    public static void MatVecTq2_0(float* output, byte* weights, float* input, int rows, int cols)
    {
        byte* scratch = stackalloc byte[Q8KScratchBytes(cols)];
        QuantizeRowToQ8K(input, cols, scratch);
        int bytesPerRow = cols / 256 * 66;
        // A row of 1,536 takes some 15 ns, so rows are handed out many at a time, and a small matrix is done sooner by one thread.
        if ((long)rows * cols < 1 << 19)
        {
            for (int r = 0; r < rows; r++) output[r] = DotTq2_0_Q8K(weights + (long)r * bytesPerRow, scratch, cols);
            return;
        }
        const int RowsAtOnce = 32;
        KernelFor(0, (rows + RowsAtOnce - 1) / RowsAtOnce, block =>
        {
            int end = Math.Min(rows, (block + 1) * RowsAtOnce);
            for (int r = block * RowsAtOnce; r < end; r++) output[r] = DotTq2_0_Q8K(weights + (long)r * bytesPerRow, scratch, cols);
        });
    }

    public static float DotTq2_0_Q8K(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Fma.IsSupported)
            return DotTq2_0_Q8K_Avx2(row, scratch, cols);
        return DotTq2_0_Q8K_Scalar(row, scratch, cols);
    }

    /// <summary>
    /// The stored values are 0, 1 and 2 for -1, 0 and 1. They are multiplied as they are, and the sum of the inputs, which the
    /// quantizer has already taken, comes off at the end of the block. Each 32 bytes hold four runs of 32 values, two bits apart.
    /// The eight products of a lane add up to at most 8 * 2 * 3 * 127, so 16 bits are enough for a whole block.
    /// </summary>
    private static float DotTq2_0_Q8K_Avx2(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* scales = (float*)scratch;
        sbyte* q = (sbyte*)(scratch + nb * 4);
        short* sums = (short*)(scratch + nb * 260);
        var mask = Vector256.Create((byte)3);
        var total = Vector256<float>.Zero;
        for (int b = 0; b < nb; b++, row += 66, q += 256, sums += 16)
        {
            var sum = Vector256<short>.Zero;
            for (int half = 0; half < 2; half++)
            {
                var w = Avx.LoadVector256(row + half * 32).AsUInt16();
                sbyte* x = q + half * 128;
                var a = Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.And(w.AsByte(), mask), Avx.LoadVector256(x)),
                    Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(w, 2).AsByte(), mask), Avx.LoadVector256(x + 32)));
                var c = Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(w, 4).AsByte(), mask), Avx.LoadVector256(x + 64)),
                    Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(w, 6).AsByte(), mask), Avx.LoadVector256(x + 96)));
                sum = Avx2.Add(sum, Avx2.Add(a, c));
            }
            total = AddTernaryBlock(total, sum, sums, HalfConv.ToFloat(row + 64) * scales[b]);
        }
        return HSum256(total);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> AddTernaryBlock(Vector256<float> total, Vector256<short> sum, short* inputSums, float scale) =>
        Fma.MultiplyAdd(Vector256.Create(scale),
            Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.Subtract(sum, Avx.LoadVector256(inputSums)), Vector256<short>.One)), total);

    /// <summary>One row against four inputs, the same to the last bit as <see cref="DotTq2_0_Q8K"/> on each. The weights are read and unpacked once.</summary>
    public static void DotTq2_0_Q8K_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float o0, out float o1, out float o2, out float o3)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            o0 = DotTq2_0_Q8K_Scalar(row, s0, cols);
            o1 = DotTq2_0_Q8K_Scalar(row, s1, cols);
            o2 = DotTq2_0_Q8K_Scalar(row, s2, cols);
            o3 = DotTq2_0_Q8K_Scalar(row, s3, cols);
            return;
        }
        int nb = cols / 256;
        int toValues = nb * 4, toSums = nb * 260;
        var mask = Vector256.Create((byte)3);
        Vector256<float> t0 = default, t1 = default, t2 = default, t3 = default;
        for (int b = 0; b < nb; b++, row += 66)
        {
            Vector256<short> a0 = default, a1 = default, a2 = default, a3 = default;
            for (int half = 0; half < 2; half++)
            {
                var w = Avx.LoadVector256(row + half * 32).AsUInt16();
                var w0 = Avx2.And(w.AsByte(), mask);
                var w1 = Avx2.And(Avx2.ShiftRightLogical(w, 2).AsByte(), mask);
                var w2 = Avx2.And(Avx2.ShiftRightLogical(w, 4).AsByte(), mask);
                var w3 = Avx2.And(Avx2.ShiftRightLogical(w, 6).AsByte(), mask);
                int at = toValues + b * 256 + half * 128;
                a0 = AddTernaryRuns(a0, w0, w1, w2, w3, (sbyte*)(s0 + at));
                a1 = AddTernaryRuns(a1, w0, w1, w2, w3, (sbyte*)(s1 + at));
                a2 = AddTernaryRuns(a2, w0, w1, w2, w3, (sbyte*)(s2 + at));
                a3 = AddTernaryRuns(a3, w0, w1, w2, w3, (sbyte*)(s3 + at));
            }
            float scale = HalfConv.ToFloat(row + 64);
            int sums = toSums + b * 32;
            t0 = AddTernaryBlock(t0, a0, (short*)(s0 + sums), scale * ((float*)s0)[b]);
            t1 = AddTernaryBlock(t1, a1, (short*)(s1 + sums), scale * ((float*)s1)[b]);
            t2 = AddTernaryBlock(t2, a2, (short*)(s2 + sums), scale * ((float*)s2)[b]);
            t3 = AddTernaryBlock(t3, a3, (short*)(s3 + sums), scale * ((float*)s3)[b]);
        }
        o0 = HSum256(t0);
        o1 = HSum256(t1);
        o2 = HSum256(t2);
        o3 = HSum256(t3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> AddTernaryRuns(Vector256<short> sum, Vector256<byte> w0, Vector256<byte> w1, Vector256<byte> w2, Vector256<byte> w3, sbyte* x)
    {
        sum = Avx2.Add(sum, Avx2.MultiplyAddAdjacent(w0, Avx.LoadVector256(x)));
        sum = Avx2.Add(sum, Avx2.MultiplyAddAdjacent(w1, Avx.LoadVector256(x + 32)));
        sum = Avx2.Add(sum, Avx2.MultiplyAddAdjacent(w2, Avx.LoadVector256(x + 64)));
        return Avx2.Add(sum, Avx2.MultiplyAddAdjacent(w3, Avx.LoadVector256(x + 96)));
    }

    /// <summary>Scalar reference for <see cref="DotTq2_0_Q8K_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotTq2_0_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        float accum = 0f;

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 66;
            byte* qs = blk;
            float dW = HalfConv.ToFloat(blk + 64);
            sbyte* q8 = qsArr + i * 256;
            float dA = dArr[i];

            int sumi = 0;
            int qIdx = 0;
            for (int j = 0; j < 64; j += 32)
            {
                for (int l = 0; l < 4; l++)
                {
                    for (int k = 0; k < 32; k++)
                    {
                        int val = ((qs[j + k] >> (l * 2)) & 3) - 1;
                        sumi += q8[qIdx] * val;
                        qIdx++;
                    }
                }
            }
            accum += dW * dA * sumi;
        }
        return accum;
    }

    /// <summary>
    /// TQ1_0's dot kernel, scalar only. Mirrors ggml_vec_dot_tq1_0_q8_K's base-3 digit-extraction trick exactly
    /// (see Dequantize.DequantTq1_0's remarks for how <c>(qs[m]*pow3[l]*3)&gt;&gt;8</c> pulls out
    /// one ternary digit without a division) — used here purely as the dequant's independent
    /// cross-check oracle, matching the IQ1_M pattern, plus as a documented, correct (if
    /// unoptimized) fallback-quality reference if this format is ever admitted for real use.
    /// </summary>
    internal static float DotTq1_0_Q8K_Scalar(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        ReadOnlySpan<byte> pow3 = [1, 3, 9, 27, 81, 243];
        float accum = 0f;

        for (int i = 0; i < nb; i++)
        {
            byte* blk = row + i * 54;
            byte* qs = blk;
            byte* qh = blk + 48;
            float dW = HalfConv.ToFloat(blk + 52);
            sbyte* q8 = qsArr + i * 256;
            float dA = dArr[i];

            int sum = 0;
            for (int n = 0; n < 5; n++)
            {
                for (int m = 0; m < 32; m++)
                {
                    byte q = (byte)(qs[m] * pow3[n]);
                    int xi = (q * 3) >> 8;
                    sum += (xi - 1) * q8[n * 32 + m];
                }
            }
            int tailBase = 32 * 5;
            for (int n = 0; n < 5; n++)
            {
                for (int m = 0; m < 16; m++)
                {
                    byte q = (byte)(qs[32 + m] * pow3[n]);
                    int xi = (q * 3) >> 8;
                    sum += (xi - 1) * q8[tailBase + n * 16 + m];
                }
            }
            int qhBase = tailBase + 16 * 5;
            for (int n = 0; n < 4; n++)
            {
                for (int m = 0; m < 4; m++)
                {
                    byte q = (byte)(qh[m] * pow3[n]);
                    int xi = (q * 3) >> 8;
                    sum += (xi - 1) * q8[qhBase + n * 4 + m];
                }
            }
            accum += dW * dA * sum;
        }
        return accum;
    }

    // ================================================================
    //  Backlog B (docs/4-performance/cpu/05-cpu-architecture-kernel-opportunities.md): Q5_0, Q1_0, Q2_0, MXFP4 ·
    //  Q8_0 Dot Products. All four were admitted (working dequantizers) but fell through
    //  MatVecDequantFallback with no dedicated kernel. All four pair with Q8_0 in ggml's own
    //  dispatch table (ggml_vec_dot_{q5_0,q1_0,q2_0,mxfp4}_q8_0), reusing this file's existing
    //  QuantizeRowToQ8_0/Q8_0ScratchBytes — no new activation-quant infra needed. Uses the same
    //  general technique as the Q8_K-paired IQ kernels: unpack the (small, signed-range) weight
    //  values for one 32-element chunk into a scratch sbyte buffer via the exact formula each
    //  format's Dequantize.cs decoder already uses (just without the final float multiply), then
    //  reduce with the abs/sign maddubs trick this file already established (DotQ8_0_Q8_0_Avx2,
    //  the Q8_K-paired kernels above). Q1_0 (128 elem) and Q2_0 (64 elem) span multiple Q8_0
    //  activation sub-blocks per weight block, each with its own scale, so their FP accumulation
    //  is per-chunk rather than deferred to one multiply at the end — see each kernel's remarks.
    // ================================================================

    /// <summary>
    /// One 32-element chunk's signed weight buffer (magnitudes proportional to the true weight
    /// value, NOT yet scaled by any per-block d) dotted against a Q8_0 activation chunk via the
    /// abs/sign maddubs trick, reduced to 8 int32 lanes. Caller applies the FP scale(s).
    /// <paramref name="q8Chunk"/> is one <see cref="Q8_0ScratchBytes"/> entry: 4 bytes F32 scale
    /// then 32 signed int8 activations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> DotSignedBytesVsQ8_0Chunk(sbyte* wbuf, byte* q8Chunk)
    {
        var wVec = Avx.LoadVector256(wbuf);
        var qVec = Avx.LoadVector256((sbyte*)(q8Chunk + 4));
        var ax = Avx2.Abs(wVec);
        var sy = Avx2.Sign(qVec, wVec);
        var p16 = Avx2.MultiplyAddAdjacent(ax, sy);
        return Avx2.MultiplyAddAdjacent(p16, Vector256.Create((short)1));
    }

    /// <summary>
    /// Repacks Q5_0 blocks (22 bytes: fp16 scale, qh, qs) into 24-byte blocks: float32 scale, qh, qs. The scale is converted
    /// once with <see cref="HalfConv"/>, the conversion the 22-byte dot uses, so the repacked dot reads identical floats and
    /// gives bit-identical results. <paramref name="dst"/> must hold <paramref name="blockCount"/> * 24 bytes.
    /// </summary>
    public static void RepackQ5_0Blocks(byte* src, byte* dst, long blockCount)
    {
        for (long b = 0; b < blockCount; b++)
        {
            byte* s = src + b * 22;
            byte* d = dst + b * 24;
            *(float*)d = HalfConv.ToFloat(s);
            Buffer.MemoryCopy(s + 2, d + 4, 20, 20);
        }
    }

    /// <summary>
    /// Q5_0 x Q8_0 dot over repacked (24-byte) blocks. Same operations, in the same order, as <see cref="DotQ5_0_Q8_0"/>,
    /// so the result is bit-identical to the dot over the original bytes.
    /// </summary>
    public static float DotQ5_0_Q8_0_Repacked(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ5_0_Q8_0_Repacked_Avx2(row, scratch, cols);
        return DotQ5_0_Q8_0_Repacked_Scalar(row, scratch, cols);
    }

    private static float DotQ5_0_Q8_0_Repacked_Avx2(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        var acc = Vector256<float>.Zero;
        var lowMask = Vector256.Create((byte)0x0F);
        var hiFill = Vector256.Create((byte)0xF0);
        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 24;
            byte* q8Chunk = scratch + b * 36;
            float d = *(float*)blk * *(float*)q8Chunk;
            var q128 = Sse2.LoadVector128(blk + 8);
            var qx = Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()) & lowMask;
            var bitSet = BytesFromBits32(Unsafe.ReadUnaligned<uint>(blk + 4));
            qx |= Avx2.AndNot(bitSet, hiFill);
            var w = qx.AsSByte();
            var y = Avx.LoadVector256((sbyte*)(q8Chunk + 4));
            var p16 = Avx2.MultiplyAddAdjacent(Avx2.Abs(w), Avx2.Sign(y, w));
            var p32 = Avx2.MultiplyAddAdjacent(p16, Vector256.Create((short)1));
            acc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(p32), Vector256.Create(d), acc);
        }
        return Vector256.Sum(acc);
    }

    /// <summary>Scalar reference for <see cref="DotQ5_0_Q8_0_Repacked"/>; mirrors <see cref="DotQ5_0_Q8_0_Scalar"/> step for step.</summary>
    internal static float DotQ5_0_Q8_0_Repacked_Scalar(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        float accum = 0f;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 24;
            float dW = *(float*)blk;
            uint qh = (uint)(blk[4] | (blk[5] << 8) | (blk[6] << 16) | (blk[7] << 24));
            byte* qs = blk + 8;
            byte* q8Chunk = scratch + b * 36;
            float dA = *(float*)q8Chunk;
            sbyte* q8 = (sbyte*)(q8Chunk + 4);

            int sumi = 0;
            for (int j = 0; j < 16; j++)
            {
                int xh0 = (int)((qh >> j) & 1) << 4;
                int xh1 = (int)((qh >> (j + 16)) & 1) << 4;
                int x0 = ((qs[j] & 0xF) | xh0) - 16;
                int x1 = ((qs[j] >> 4) | xh1) - 16;
                sumi += x0 * q8[j] + x1 * q8[j + 16];
            }
            accum += dW * dA * sumi;
        }
        return accum;
    }

    /// <summary>
    /// Four Q8_0 activation rows against one repacked Q5_0 weight row (see <see cref="RepackQ5_0Blocks"/>). Mirrors
    /// <see cref="DotQ5_0_Q8_0_4In"/> step for step, so each output is bit-identical to the original-layout 4-input dot
    /// and to <see cref="DotQ5_0_Q8_0_Repacked"/> on the same row.
    /// </summary>
    public static void DotQ5_0_Q8_0_Repacked_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float o0, out float o1, out float o2, out float o3)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            o0 = DotQ5_0_Q8_0_Repacked_Scalar(row, s0, cols);
            o1 = DotQ5_0_Q8_0_Repacked_Scalar(row, s1, cols);
            o2 = DotQ5_0_Q8_0_Repacked_Scalar(row, s2, cols);
            o3 = DotQ5_0_Q8_0_Repacked_Scalar(row, s3, cols);
            return;
        }

        int numBlocks = cols / 32;
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero; var acc3 = Vector256<float>.Zero;
        var lowMask = Vector256.Create((byte)0x0F);
        var hiFill = Vector256.Create((byte)0xF0);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 24;
            float dW = *(float*)blk;
            var q128 = Sse2.LoadVector128(blk + 8);
            var qx = Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()) & lowMask;
            qx |= Avx2.AndNot(BytesFromBits32(Unsafe.ReadUnaligned<uint>(blk + 4)), hiFill);
            var w = qx.AsSByte();
            var ax = Avx2.Abs(w);

            int off = b * 36;
            acc0 = Q5BlockFma(ax, w, dW, s0 + off, acc0);
            acc1 = Q5BlockFma(ax, w, dW, s1 + off, acc1);
            acc2 = Q5BlockFma(ax, w, dW, s2 + off, acc2);
            acc3 = Q5BlockFma(ax, w, dW, s3 + off, acc3);
        }
        o0 = Vector256.Sum(acc0); o1 = Vector256.Sum(acc1);
        o2 = Vector256.Sum(acc2); o3 = Vector256.Sum(acc3);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Q5BlockFma(Vector256<byte> ax, Vector256<sbyte> w, float dW, byte* q8Chunk, Vector256<float> acc)
        {
            float d = dW * *(float*)q8Chunk;
            var y = Avx.LoadVector256((sbyte*)(q8Chunk + 4));
            var p16 = Avx2.MultiplyAddAdjacent(ax, Avx2.Sign(y, w));
            var p32 = Avx2.MultiplyAddAdjacent(p16, Vector256.Create((short)1));
            return Fma.MultiplyAdd(Avx.ConvertToVector256Single(p32), Vector256.Create(d), acc);
        }
    }

    /// <summary>
    /// y = W x for a Q5_0 matrix already repacked by <see cref="RepackQ5_0Blocks"/>. Same dispatch as <see cref="MatVecQ5_0"/>;
    /// every row is bit-identical to the original-layout result. The caller owns <paramref name="repacked"/> and must keep it
    /// alive while the call runs.
    /// </summary>
    public static void MatVecQ5_0Repacked(float* output, byte* repacked, float* input, int rows, int cols)
    {
        int bytesPerRowR = (cols / 32) * 24;
        int scratchBytes = Q8_0ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_0(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = repacked; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ5_0_Q8_0_Repacked(w + (long)i * bytesPerRowR, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ5_0_Q8_0_Repacked(repacked + (long)i * bytesPerRowR, scratch, cols);
        }
    }

    public static void MatVecQ5_0(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 32) * 22;
        int scratchBytes = Q8_0ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_0(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ5_0_Q8_0(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ5_0_Q8_0(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    public static float DotQ5_0_Q8_0(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ5_0_Q8_0_Avx2(row, scratch, cols);
        return DotQ5_0_Q8_0_Scalar(row, scratch, cols);
    }

    /// <summary>
    /// Port of ggml's <c>ggml_vec_dot_q5_0_q8_0</c> AVX2 path (examples/ggml/src/ggml-cpu/arch/x86/quants.c).
    /// The fifth bit is expanded for all 32 weights at once (<see cref="BytesFromBits32"/>) and OR-ed
    /// in as 0xF0 where it is clear, which yields the signed value nibble - 16 directly; the earlier
    /// version unpacked each weight with scalar shifts into a stack buffer and lost to the dequantize
    /// fallback. Per-block int sums are converted to float and accumulated with one FMA per block.
    /// </summary>
    private static float DotQ5_0_Q8_0_Avx2(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        var acc = Vector256<float>.Zero;
        var lowMask = Vector256.Create((byte)0x0F);
        var hiFill = Vector256.Create((byte)0xF0);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 22;
            byte* q8Chunk = scratch + b * 36;
            float dW = HalfConv.ToFloat(blk);
            float d = dW * *(float*)q8Chunk;

            // Low 16 bytes: low nibbles (weights 0..15); high 16 bytes: high nibbles (16..31).
            var q128 = Sse2.LoadVector128(blk + 6);
            var qx = Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()) & lowMask;
            var bitSet = BytesFromBits32(Unsafe.ReadUnaligned<uint>(blk + 2));
            qx |= Avx2.AndNot(bitSet, hiFill);

            var w = qx.AsSByte();
            var y = Avx.LoadVector256((sbyte*)(q8Chunk + 4));
            var p16 = Avx2.MultiplyAddAdjacent(Avx2.Abs(w), Avx2.Sign(y, w));
            var p32 = Avx2.MultiplyAddAdjacent(p16, Vector256.Create((short)1));
            acc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(p32), Vector256.Create(d), acc);
        }
        return Vector256.Sum(acc);
    }

    /// <summary>
    /// Four Q8_0 activation rows against one Q5_0 weight row: the weight block is unpacked once and
    /// reused for all four. Per output this is the same arithmetic, in the same order, as
    /// <see cref="DotQ5_0_Q8_0_Avx2"/>, so a token's result does not depend on whether it was dotted
    /// alone or in a group of four (decode, chunked and unchunked prefill agree bit for bit).
    /// </summary>
    public static void DotQ5_0_Q8_0_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float o0, out float o1, out float o2, out float o3)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            o0 = DotQ5_0_Q8_0_Scalar(row, s0, cols);
            o1 = DotQ5_0_Q8_0_Scalar(row, s1, cols);
            o2 = DotQ5_0_Q8_0_Scalar(row, s2, cols);
            o3 = DotQ5_0_Q8_0_Scalar(row, s3, cols);
            return;
        }

        int numBlocks = cols / 32;
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero; var acc3 = Vector256<float>.Zero;
        var lowMask = Vector256.Create((byte)0x0F);
        var hiFill = Vector256.Create((byte)0xF0);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 22;
            float dW = HalfConv.ToFloat(blk);
            var q128 = Sse2.LoadVector128(blk + 6);
            var qx = Vector256.Create(q128, Sse2.ShiftRightLogical(q128.AsUInt16(), 4).AsByte()) & lowMask;
            qx |= Avx2.AndNot(BytesFromBits32(Unsafe.ReadUnaligned<uint>(blk + 2)), hiFill);
            var w = qx.AsSByte();
            var ax = Avx2.Abs(w);

            int off = b * 36;
            acc0 = Q5BlockFma(ax, w, dW, s0 + off, acc0);
            acc1 = Q5BlockFma(ax, w, dW, s1 + off, acc1);
            acc2 = Q5BlockFma(ax, w, dW, s2 + off, acc2);
            acc3 = Q5BlockFma(ax, w, dW, s3 + off, acc3);
        }
        o0 = Vector256.Sum(acc0); o1 = Vector256.Sum(acc1);
        o2 = Vector256.Sum(acc2); o3 = Vector256.Sum(acc3);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Q5BlockFma(Vector256<byte> ax, Vector256<sbyte> w, float dW, byte* q8Chunk, Vector256<float> acc)
        {
            float d = dW * *(float*)q8Chunk;
            var y = Avx.LoadVector256((sbyte*)(q8Chunk + 4));
            var p16 = Avx2.MultiplyAddAdjacent(ax, Avx2.Sign(y, w));
            var p32 = Avx2.MultiplyAddAdjacent(p16, Vector256.Create((short)1));
            return Fma.MultiplyAdd(Avx.ConvertToVector256Single(p32), Vector256.Create(d), acc);
        }
    }

    /// <summary>
    /// ggml's <c>bytes_from_bits_32</c>: byte i of the result is 0xFF when bit i of
    /// <paramref name="bits"/> is set, else 0.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> BytesFromBits32(uint bits)
    {
        var shuffle = Vector256.Create(0x0000000000000000UL, 0x0101010101010101UL, 0x0202020202020202UL, 0x0303030303030303UL).AsByte();
        var bytes = Avx2.Shuffle(Vector256.Create(bits).AsByte(), shuffle);
        bytes |= Vector256.Create(0x7fbfdfeff7fbfdfeUL).AsByte();
        return Avx2.CompareEqual(bytes, Vector256<byte>.AllBitsSet);
    }

    /// <summary>Scalar reference for <see cref="DotQ5_0_Q8_0_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotQ5_0_Q8_0_Scalar(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        float accum = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 22;
            float dW = HalfConv.ToFloat(blk);
            uint qh = (uint)(blk[2] | (blk[3] << 8) | (blk[4] << 16) | (blk[5] << 24));
            byte* qs = blk + 6;
            byte* q8Chunk = scratch + b * 36;
            float dA = *(float*)q8Chunk;
            sbyte* q8 = (sbyte*)(q8Chunk + 4);

            int sumi = 0;
            for (int j = 0; j < 16; j++)
            {
                int xh0 = (int)((qh >> j) & 1) << 4;
                int xh1 = (int)((qh >> (j + 16)) & 1) << 4;
                int x0 = ((qs[j] & 0xF) | xh0) - 16;
                int x1 = ((qs[j] >> 4) | xh1) - 16;
                sumi += x0 * q8[j] + x1 * q8[j + 16];
            }
            accum += dW * dA * sumi;
        }
        return accum;
    }

    public static void MatVecQ1_0(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 128) * 18;
        int scratchBytes = Q8_0ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_0(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ1_0_Q8_0(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ1_0_Q8_0(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    /// <summary>
    /// Q1_0's 128-element block spans 4 Q8_0 activation sub-blocks, each with its own scale — the
    /// weight has ONE scale for the whole 128 elements, so FP accumulation happens per 32-element
    /// chunk (dW is hoisted, dA varies per chunk), not deferred to a single multiply at the end.
    /// </summary>
    public static float DotQ1_0_Q8_0(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Avx.IsSupported)
            return DotQ1_0_Q8_0_Avx2(row, scratch, cols);
        return DotQ1_0_Q8_0_Scalar(row, scratch, cols);
    }

    private static float DotQ1_0_Q8_0_Avx2(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 128;
        float accum = 0f;
        sbyte* wbuf = stackalloc sbyte[32];

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 18;
            float dW = HalfConv.ToFloat(blk);
            byte* mask = blk + 2;

            for (int c = 0; c < 4; c++)
            {
                // Read each mask byte once and emit all 8 bits from it, instead of re-reading
                // mask[bitIdx/8] (with a division) 8 times per byte — the repeated-read version
                // measured a net wash / slightly slower vs MatVecDequantFallback (~0.92-0.98x
                // across 3 runs) on a real rows=17408/cols=5120 microbenchmark, the same class of
                // regression the Q2_0 kernel had for the same reason; this is the same fix,
                // re-measured before being trusted (see SimdKernelsLegacyQ8_0Tests.cs).
                byte* maskChunk = mask + c * 4;
                for (int byteIdx = 0; byteIdx < 4; byteIdx++)
                {
                    byte bits = maskChunk[byteIdx];
                    int i0 = byteIdx * 8;
                    for (int bit = 0; bit < 8; bit++)
                        wbuf[i0 + bit] = (sbyte)((bits & (1 << bit)) != 0 ? 1 : -1);
                }
                byte* q8Chunk = scratch + (long)(b * 4 + c) * 36;
                float dA = *(float*)q8Chunk;
                var sumVec = DotSignedBytesVsQ8_0Chunk(wbuf, q8Chunk);
                accum += dW * dA * HSumI32_256(sumVec);
            }
        }
        return accum;
    }

    /// <summary>Scalar reference for <see cref="DotQ1_0_Q8_0_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotQ1_0_Q8_0_Scalar(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 128;
        float accum = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 18;
            float dW = HalfConv.ToFloat(blk);
            byte* mask = blk + 2;

            for (int c = 0; c < 4; c++)
            {
                byte* q8Chunk = scratch + (long)(b * 4 + c) * 36;
                float dA = *(float*)q8Chunk;
                sbyte* q8 = (sbyte*)(q8Chunk + 4);
                int sumi = 0;
                for (int i = 0; i < 32; i++)
                {
                    int bitIdx = c * 32 + i;
                    int w = (mask[bitIdx / 8] & (1 << (bitIdx % 8))) != 0 ? 1 : -1;
                    sumi += w * q8[i];
                }
                accum += dW * dA * sumi;
            }
        }
        return accum;
    }

    public static void MatVecQ2_0(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 64) * 18;
        int scratchBytes = Q8_0ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_0(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ2_0_Q8_0(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ2_0_Q8_0(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    /// <summary>Q2_0's 64-element block spans 2 Q8_0 activation sub-blocks — same per-chunk FP
    /// accumulation reasoning as <see cref="DotQ1_0_Q8_0"/>.</summary>
    public static float DotQ2_0_Q8_0(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Avx.IsSupported)
            return DotQ2_0_Q8_0_Avx2(row, scratch, cols);
        return DotQ2_0_Q8_0_Scalar(row, scratch, cols);
    }

    private static float DotQ2_0_Q8_0_Avx2(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 64;
        float accum = 0f;
        sbyte* wbuf = stackalloc sbyte[32];

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 18;
            float dW = HalfConv.ToFloat(blk);
            byte* qs = blk + 2;

            for (int c = 0; c < 2; c++)
            {
                // Read each source byte once and emit all 4 packed 2-bit values from it,
                // instead of re-reading qs[idx/4] (with a division) up to 4 times per byte —
                // that repeated-read version measured SLOWER than MatVecDequantFallback
                // (0.92x) on a real rows=17408/cols=5120 microbenchmark; this version is the
                // fix, re-measured before being trusted (see SimdKernelsLegacyQ8_0Tests.cs).
                byte* qsChunk = qs + c * 8;
                for (int byteIdx = 0; byteIdx < 8; byteIdx++)
                {
                    byte packed = qsChunk[byteIdx];
                    int i0 = byteIdx * 4;
                    wbuf[i0]     = (sbyte)((packed & 3) - 1);
                    wbuf[i0 + 1] = (sbyte)(((packed >> 2) & 3) - 1);
                    wbuf[i0 + 2] = (sbyte)(((packed >> 4) & 3) - 1);
                    wbuf[i0 + 3] = (sbyte)(((packed >> 6) & 3) - 1);
                }
                byte* q8Chunk = scratch + (long)(b * 2 + c) * 36;
                float dA = *(float*)q8Chunk;
                var sumVec = DotSignedBytesVsQ8_0Chunk(wbuf, q8Chunk);
                accum += dW * dA * HSumI32_256(sumVec);
            }
        }
        return accum;
    }

    /// <summary>Scalar reference for <see cref="DotQ2_0_Q8_0_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotQ2_0_Q8_0_Scalar(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 64;
        float accum = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 18;
            float dW = HalfConv.ToFloat(blk);
            byte* qs = blk + 2;

            for (int c = 0; c < 2; c++)
            {
                byte* q8Chunk = scratch + (long)(b * 2 + c) * 36;
                float dA = *(float*)q8Chunk;
                sbyte* q8 = (sbyte*)(q8Chunk + 4);
                int sumi = 0;
                for (int i = 0; i < 32; i++)
                {
                    int idx = c * 32 + i;
                    byte packed = qs[idx / 4];
                    int w = ((packed >> ((idx % 4) * 2)) & 3) - 1;
                    sumi += w * q8[i];
                }
                accum += dW * dA * sumi;
            }
        }
        return accum;
    }

    public static void MatVecMxfp4(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 32) * 17;
        int scratchBytes = Q8_0ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_0(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotMxfp4_Q8_0(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotMxfp4_Q8_0(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    public static void MatVecMxfp4PreQuantized(float* output, byte* weights, byte* scratch, int rows, int cols)
    {
        int bytesPerRow = (cols / 32) * 17;
        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotMxfp4_Q8_0(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotMxfp4_Q8_0(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    public static void MatVecDualMxfp4(
        float* output1, byte* weights1,
        float* output2, byte* weights2,
        byte* scratch, int rows, int cols)
    {
        int bytesPerRow = (cols / 32) * 17;
        if (rows >= MinRowsForParallel)
        {
            var w1 = weights1; var w2 = weights2; var s = scratch;
            var o1 = output1; var o2 = output2; int c = cols;
            KernelFor(0, rows, i =>
            {
                o1[i] = DotMxfp4_Q8_0(w1 + (long)i * bytesPerRow, s, c);
                o2[i] = DotMxfp4_Q8_0(w2 + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
            {
                output1[i] = DotMxfp4_Q8_0(weights1 + (long)i * bytesPerRow, scratch, cols);
                output2[i] = DotMxfp4_Q8_0(weights2 + (long)i * bytesPerRow, scratch, cols);
            }
        }
    }

    private static readonly sbyte[] s_mxfp4Codebook =
        [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

    public static float DotMxfp4_Q8_0(byte* row, byte* scratch, int cols)
    {
        if (Avx2.IsSupported && Avx.IsSupported)
            return DotMxfp4_Q8_0_Avx2(row, scratch, cols);
        return DotMxfp4_Q8_0_Scalar(row, scratch, cols);
    }

    private static float DotMxfp4_Q8_0_Avx2(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        float accum = 0f;

        var cb = Vector128.Create((sbyte)0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12).AsByte();
        var lowMask = Vector128.Create((byte)0x0F);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* blk = row + b * 17;
            float dW = E8M0ToSingle(blk[0]);
            byte* qs = blk + 1;

            var raw16 = Sse2.LoadVector128(qs);
            var lo = Sse2.And(raw16, lowMask);
            var hi = Sse2.And(Sse2.ShiftRightLogical(raw16.AsInt16(), 4).AsByte(), lowMask);

            var wLo = Ssse3.Shuffle(cb, lo).AsSByte();
            var wHi = Ssse3.Shuffle(cb, hi).AsSByte();
            var wVec = Vector256.Create(wLo, wHi);

            byte* q8Chunk = scratch + b * 36;
            float dA = *(float*)q8Chunk;

            var qVec = Avx.LoadVector256((sbyte*)(q8Chunk + 4));
            var ax = Avx2.Abs(wVec);
            var sy = Avx2.Sign(qVec, wVec);
            var p16 = Avx2.MultiplyAddAdjacent(ax, sy);
            var sumVec = Avx2.MultiplyAddAdjacent(p16, Vector256.Create((short)1));

            accum += dW * dA * HSumI32_256(sumVec);
        }
        return accum;
    }

    /// <summary>Scalar reference for <see cref="DotMxfp4_Q8_0_Avx2"/>; also the non-AVX2 fallback.</summary>
    internal static float DotMxfp4_Q8_0_Scalar(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        float accum = 0f;

        fixed (sbyte* cb = s_mxfp4Codebook)
        {
            for (int b = 0; b < numBlocks; b++)
            {
                byte* blk = row + b * 17;
                float dW = E8M0ToSingle(blk[0]);
                byte* qs = blk + 1;
                byte* q8Chunk = scratch + b * 36;
                float dA = *(float*)q8Chunk;
                sbyte* q8 = (sbyte*)(q8Chunk + 4);

                int sumi = 0;
                for (int j = 0; j < 16; j++)
                    sumi += cb[qs[j] & 0xF] * q8[j] + cb[qs[j] >> 4] * q8[j + 16];
                accum += dW * dA * sumi;
            }
        }
        return accum;
    }

    /// <summary>
    /// Unsigned E4M3 scale with ggml's required half-scale convention (0x7f is reserved NaN).
    /// Mirrors <see cref="Dequantize"/>'s private copy exactly — duplicated here (not shared)
    /// because Dequantize.cs's version is private and this is a different assembly-internal
    /// surface; keep both in sync if either changes.
    /// </summary>
    private static float E8M0ToSingle(byte value)
    {
        uint bits = value < 2 ? 0x00200000u << value : ((uint)value - 1u) << 23;
        return BitConverter.Int32BitsToSingle((int)bits);
    }

    /// <summary>
    /// Four activation rows against ONE Q4_0 weight row. The weight nibbles are unpacked once and
    /// reused across all four, which is the entire point of the batched prefill path — the weight
    /// matrix is read once per four tokens instead of four times.
    /// </summary>
    public static void DotQ4_0_Q8_0_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float o0, out float o1, out float o2, out float o3)
    {
        int numBlocks = cols / 32;
        if (!Avx2.IsSupported || !Ssse3.IsSupported)
        {
            o0 = DotQ4_0_Q8_0_Scalar(row, s0, numBlocks);
            o1 = DotQ4_0_Q8_0_Scalar(row, s1, numBlocks);
            o2 = DotQ4_0_Q8_0_Scalar(row, s2, numBlocks);
            o3 = DotQ4_0_Q8_0_Scalar(row, s3, numBlocks);
            return;
        }

        var nibbleMask = Vector128.Create((byte)0x0F);
        var onesB = Vector128.Create((byte)1);
        float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* wb = row + b * 18;
            float d4 = HalfConv.ToFloat(wb);

            var packed = Sse2.LoadVector128(wb + 2);
            var lowNib = Sse2.And(packed, nibbleMask);
            var highNib = Sse2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), nibbleMask);

            a0 += d4 * BlockDot(lowNib, highNib, onesB, s0 + b * 36);
            a1 += d4 * BlockDot(lowNib, highNib, onesB, s1 + b * 36);
            a2 += d4 * BlockDot(lowNib, highNib, onesB, s2 + b * 36);
            a3 += d4 * BlockDot(lowNib, highNib, onesB, s3 + b * 36);
        }
        o0 = a0; o1 = a1; o2 = a2; o3 = a3;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static float BlockDot(Vector128<byte> lowNib, Vector128<byte> highNib, Vector128<byte> onesB,
            byte* sb)
        {
            float d8 = *(float*)sb;
            var q8lo = Sse2.LoadVector128((sbyte*)(sb + 4));
            var q8hi = Sse2.LoadVector128((sbyte*)(sb + 4 + 16));
            var p = Ssse3.MultiplyAddAdjacent(lowNib, q8lo);
            p = Sse2.Add(p, Ssse3.MultiplyAddAdjacent(highNib, q8hi));
            var s = Ssse3.MultiplyAddAdjacent(onesB, q8lo);
            s = Sse2.Add(s, Ssse3.MultiplyAddAdjacent(onesB, q8hi));
            return d8 * (HSumInt16To32(p) - 8 * HSumInt16To32(s));
        }
    }

    /// <summary>
    /// Fused Q4_0 weight row x FP32 activation dot product — the Q4_0 sibling of
    /// <see cref="DotQ8_0"/>.
    /// <para>Q4_0 previously had NO fused CPU kernel of any kind (0 references in this file against
    /// 37 for Q4_K), so every Q4_0 matmul dequantized a whole tensor to fp32 through
    /// <c>Dequantize.DequantQ4_0</c> and then ran the generic float path — an entire extra pass over
    /// the weights, plus 8x the bytes touched, before a single multiply-add.</para>
    /// <para>Block layout, 18 bytes per 32 elements: <c>[d:FP16][qs:16 x uint8]</c>, two signed
    /// nibbles per byte, value = <c>(nibble - 8) * d</c>. Element order matters and is NOT
    /// interleaved: <c>qs[j]</c>'s LOW nibble is element <c>j</c> and its HIGH nibble is element
    /// <c>j + 16</c> (see <c>Dequantize.DequantQ4_0</c>, which is the authority this must match).
    /// That is why the high-nibble FMAs below read <c>inp + 16</c>, not interleaved offsets.</para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DotQ4_0(byte* row, float* input, int cols)
    {
        const int QK = 32;
        const int bytesPerBlock = 18;
        int numBlocks = cols / QK;

        if (!Avx2.IsSupported || !Fma.IsSupported)
            return DotQ4_0_Scalar(row, input, cols, numBlocks);

        var acc = Vector256<float>.Zero;
        var nibbleMask = Vector128.Create((byte)0x0F);
        var eight = Vector128.Create((byte)8);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* block = row + b * bytesPerBlock;
            float d = HalfConv.ToFloat(block);
            var dvec = Vector256.Create(d);
            float* inp = input + b * QK;

            var packed = Sse2.LoadVector128(block + 2);            // 16 bytes = 32 nibbles

            // Low nibbles -> elements 0..15, high nibbles -> elements 16..31.
            // There is no byte-wise shift in SSE2/AVX2, so shift as u16 and mask.
            var lowNib = Sse2.And(packed, nibbleMask);
            var highNib = Sse2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), nibbleMask);

            // Bias by -8 with byte arithmetic: 0..15 minus 8 wraps to the correct two's-complement
            // sbyte for -8..7, so no widening is needed before the sign-extending convert below.
            var lowS = Sse2.Subtract(lowNib, eight).AsSByte();
            var highS = Sse2.Subtract(highNib, eight).AsSByte();

            AccumulateHalf(lowS, inp, dvec, ref acc);
            AccumulateHalf(highS, inp + 16, dvec, ref acc);
        }
        return HSum256(acc);

        // 16 sbytes -> two 8-wide f32 FMAs against 16 contiguous activations.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void AccumulateHalf(Vector128<sbyte> q, float* inp, Vector256<float> dvec,
            ref Vector256<float> acc)
        {
            var lo32 = Avx2.ConvertToVector256Int32(q);
            var hi32 = Avx2.ConvertToVector256Int32(
                Sse2.ShiftRightLogical128BitLane(q.AsByte(), 8).AsSByte());
            var loF = Avx.ConvertToVector256Single(lo32);
            var hiF = Avx.ConvertToVector256Single(hi32);
            acc = Fma.MultiplyAdd(Avx.Multiply(loF, dvec), Avx.LoadVector256(inp), acc);
            acc = Fma.MultiplyAdd(Avx.Multiply(hiF, dvec), Avx.LoadVector256(inp + 8), acc);
        }
    }

    /// <summary>
    /// Q4_0 batch product: <c>output[t * rows + r]</c> is <see cref="DotQ4_0"/> of weight row <c>r</c> and input <c>t</c>,
    /// bit for bit. A row's blocks are decoded once per group of tokens (eight, then four) instead of once per token. The
    /// per-token arithmetic is unchanged: for each block, the same four fused multiply-adds, into that token's own
    /// accumulator, in the same lane order as <see cref="DotQ4_0"/>. Tokens left over after the groups call
    /// <see cref="DotQ4_0"/> directly. Used by the batched MoE expert runs.
    /// </summary>
    public static void MatMulBatchedQ4_0(float* output, byte* weights, float* input, int batchSize, int rows, int cols)
    {
        if (batchSize <= 0 || rows <= 0) return;
        int bytesPerRow = (cols / 32) * 18;
        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            for (int t = 0; t < batchSize; t++)
                for (int r = 0; r < rows; r++)
                    output[(long)t * rows + r] = DotQ4_0(weights + (long)r * bytesPerRow, input + (long)t * cols, cols);
            return;
        }
        if (rows >= MinRowsForParallel)
        {
            var w = weights; var inp = input; var outp = output; int bpr = bytesPerRow, nb = batchSize, c = cols, nr = rows;
            KernelFor(0, rows, r => Q4_0RowTokens(w + (long)r * bpr, inp, c, nb, outp + r, nr));
        }
        else
        {
            for (int r = 0; r < rows; r++)
                Q4_0RowTokens(weights + (long)r * bytesPerRow, input, cols, batchSize, output + r, rows);
        }
    }

    /// <summary>One weight row against <paramref name="batch"/> inputs of <paramref name="cols"/> values: writes <c>outBase[t * outStride]</c>.</summary>
    private static void Q4_0RowTokens(byte* row, float* input, int cols, int batch, float* outBase, int outStride)
    {
        int blocks = cols / 32;
        int t0 = 0;
        for (; t0 + 8 <= batch; t0 += 8)
        {
            float* x = input + (long)t0 * cols;
            var a0 = Vector256<float>.Zero; var a1 = a0; var a2 = a0; var a3 = a0;
            var a4 = a0; var a5 = a0; var a6 = a0; var a7 = a0;
            for (int b = 0; b < blocks; b++)
            {
                Q4_0DecodeBlock(row + b * 18, out var w0, out var w1, out var w2, out var w3);
                int o = b * 32;
                a0 = Q4_0Accum(w0, w1, w2, w3, x + o, a0);
                a1 = Q4_0Accum(w0, w1, w2, w3, x + cols + o, a1);
                a2 = Q4_0Accum(w0, w1, w2, w3, x + 2L * cols + o, a2);
                a3 = Q4_0Accum(w0, w1, w2, w3, x + 3L * cols + o, a3);
                a4 = Q4_0Accum(w0, w1, w2, w3, x + 4L * cols + o, a4);
                a5 = Q4_0Accum(w0, w1, w2, w3, x + 5L * cols + o, a5);
                a6 = Q4_0Accum(w0, w1, w2, w3, x + 6L * cols + o, a6);
                a7 = Q4_0Accum(w0, w1, w2, w3, x + 7L * cols + o, a7);
            }
            outBase[(long)t0 * outStride] = HSum256(a0);
            outBase[(long)(t0 + 1) * outStride] = HSum256(a1);
            outBase[(long)(t0 + 2) * outStride] = HSum256(a2);
            outBase[(long)(t0 + 3) * outStride] = HSum256(a3);
            outBase[(long)(t0 + 4) * outStride] = HSum256(a4);
            outBase[(long)(t0 + 5) * outStride] = HSum256(a5);
            outBase[(long)(t0 + 6) * outStride] = HSum256(a6);
            outBase[(long)(t0 + 7) * outStride] = HSum256(a7);
        }
        for (; t0 + 4 <= batch; t0 += 4)
        {
            float* x = input + (long)t0 * cols;
            var a0 = Vector256<float>.Zero; var a1 = a0; var a2 = a0; var a3 = a0;
            for (int b = 0; b < blocks; b++)
            {
                Q4_0DecodeBlock(row + b * 18, out var w0, out var w1, out var w2, out var w3);
                int o = b * 32;
                a0 = Q4_0Accum(w0, w1, w2, w3, x + o, a0);
                a1 = Q4_0Accum(w0, w1, w2, w3, x + cols + o, a1);
                a2 = Q4_0Accum(w0, w1, w2, w3, x + 2L * cols + o, a2);
                a3 = Q4_0Accum(w0, w1, w2, w3, x + 3L * cols + o, a3);
            }
            outBase[(long)t0 * outStride] = HSum256(a0);
            outBase[(long)(t0 + 1) * outStride] = HSum256(a1);
            outBase[(long)(t0 + 2) * outStride] = HSum256(a2);
            outBase[(long)(t0 + 3) * outStride] = HSum256(a3);
        }
        for (; t0 < batch; t0++)
            outBase[(long)t0 * outStride] = DotQ4_0(row, input + (long)t0 * cols, cols);
    }

    /// <summary>The 32 pre-scaled weights of one Q4_0 block as four vectors, in <see cref="DotQ4_0"/>'s element order (0-7, 8-15, 16-23, 24-31).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q4_0DecodeBlock(byte* block, out Vector256<float> w0, out Vector256<float> w1,
        out Vector256<float> w2, out Vector256<float> w3)
    {
        var dvec = Vector256.Create(HalfConv.ToFloat(block));
        var nibbleMask = Vector128.Create((byte)0x0F);
        var eight = Vector128.Create((byte)8);
        var packed = Sse2.LoadVector128(block + 2);
        var lowS = Sse2.Subtract(Sse2.And(packed, nibbleMask), eight).AsSByte();
        var highS = Sse2.Subtract(Sse2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), nibbleMask), eight).AsSByte();
        Q4_0Convert(lowS, dvec, out w0, out w1);
        Q4_0Convert(highS, dvec, out w2, out w3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q4_0Convert(Vector128<sbyte> q, Vector256<float> dvec, out Vector256<float> lo, out Vector256<float> hi)
    {
        var lo32 = Avx2.ConvertToVector256Int32(q);
        var hi32 = Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(q.AsByte(), 8).AsSByte());
        lo = Avx.Multiply(Avx.ConvertToVector256Single(lo32), dvec);
        hi = Avx.Multiply(Avx.ConvertToVector256Single(hi32), dvec);
    }

    /// <summary>The four fused multiply-adds <see cref="DotQ4_0"/> makes for one block, in its order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Q4_0Accum(Vector256<float> w0, Vector256<float> w1, Vector256<float> w2,
        Vector256<float> w3, float* p, Vector256<float> acc)
    {
        acc = Fma.MultiplyAdd(w0, Avx.LoadVector256(p), acc);
        acc = Fma.MultiplyAdd(w1, Avx.LoadVector256(p + 8), acc);
        acc = Fma.MultiplyAdd(w2, Avx.LoadVector256(p + 16), acc);
        return Fma.MultiplyAdd(w3, Avx.LoadVector256(p + 24), acc);
    }

    /// <summary>
    /// Scalar reference for <see cref="DotQ4_0"/>. Mirrors <c>Dequantize.DequantQ4_0</c> element for
    /// element so parity tests have an independent oracle that shares no SIMD code.
    /// </summary>
    private static float DotQ4_0_Scalar(byte* row, float* input, int cols, int numBlocks)
    {
        const int QK = 32;
        const int bytesPerBlock = 18;
        double acc = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* block = row + b * bytesPerBlock;
            float d = HalfConv.ToFloat(block);
            byte* qs = block + 2;
            float* inp = input + b * QK;
            for (int j = 0; j < QK / 2; j++)
            {
                acc += ((qs[j] & 0xF) - 8) * d * inp[j];
                acc += ((qs[j] >> 4) - 8) * d * inp[j + QK / 2];
            }
        }
        return (float)acc;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DotQ8_0(byte* row, float* input, int cols)
    {
        const int QK = 32;
        const int bytesPerBlock = 34;
        int numBlocks = cols / QK;

        if (!Fma.IsSupported)
            return DotQ8_0_Scalar(row, input, cols, numBlocks);

        // Four sums side by side: with one, each addition waits for the one before it (24 matrices of 6144 x 2048: 8.4 ms, 8.0 with four; 2 rows 15.7 and 11.9).
        Vector256<float> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* block = row + b * bytesPerBlock;
            var scale = Vector256.Create(HalfConv.ToFloat(block));
            sbyte* qs = (sbyte*)(block + 2);
            float* inp = input + b * QK;
            acc0 = Fma.MultiplyAdd(Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs)), scale), Avx.LoadVector256(inp), acc0);
            acc1 = Fma.MultiplyAdd(Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs + 8)), scale), Avx.LoadVector256(inp + 8), acc1);
            acc2 = Fma.MultiplyAdd(Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs + 16)), scale), Avx.LoadVector256(inp + 16), acc2);
            acc3 = Fma.MultiplyAdd(Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs + 24)), scale), Avx.LoadVector256(inp + 24), acc3);
        }
        return HSum256(Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3)));
    }

    /// <summary><see cref="DotQ8_0"/> of one row with two inputs, to the same bits: the weights are turned into floats once for both.</summary>
    internal static void DotQ8_0_2In(byte* row, float* input0, float* input1, int cols, out float sum0, out float sum1)
    {
        if (!Fma.IsSupported)
        {
            sum0 = DotQ8_0(row, input0, cols);
            sum1 = DotQ8_0(row, input1, cols);
            return;
        }
        Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default, b0 = default, b1 = default, b2 = default, b3 = default;
        for (int b = 0; b < cols / 32; b++)
        {
            byte* block = row + b * 34;
            var scale = Vector256.Create(HalfConv.ToFloat(block));
            sbyte* qs = (sbyte*)(block + 2);
            float* x = input0 + b * 32, y = input1 + b * 32;
            Vector256<float> w = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs)), scale);
            a0 = Fma.MultiplyAdd(w, Avx.LoadVector256(x), a0);
            b0 = Fma.MultiplyAdd(w, Avx.LoadVector256(y), b0);
            w = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs + 8)), scale);
            a1 = Fma.MultiplyAdd(w, Avx.LoadVector256(x + 8), a1);
            b1 = Fma.MultiplyAdd(w, Avx.LoadVector256(y + 8), b1);
            w = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs + 16)), scale);
            a2 = Fma.MultiplyAdd(w, Avx.LoadVector256(x + 16), a2);
            b2 = Fma.MultiplyAdd(w, Avx.LoadVector256(y + 16), b2);
            w = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs + 24)), scale);
            a3 = Fma.MultiplyAdd(w, Avx.LoadVector256(x + 24), a3);
            b3 = Fma.MultiplyAdd(w, Avx.LoadVector256(y + 24), b3);
        }
        sum0 = HSum256(Avx.Add(Avx.Add(a0, a1), Avx.Add(a2, a3)));
        sum1 = HSum256(Avx.Add(Avx.Add(b0, b1), Avx.Add(b2, b3)));
    }

    private static float DotQ8_0_Scalar(byte* row, float* input, int cols, int numBlocks)
    {
        const int QK = 32;
        const int bytesPerBlock = 34;
        double acc = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* block = row + b * bytesPerBlock;
            float d = HalfConv.ToFloat(block);
            sbyte* qs = (sbyte*)(block + 2);
            float* inp = input + b * QK;
            float blockSum = 0;
            for (int i = 0; i < QK; i++)
                blockSum += qs[i] * inp[i];
            acc += d * blockSum;
        }
        return (float)acc;
    }

    // ================================================================
    //  Q8_0 x Q8_0 integer dot -- ggml_vec_dot_q8_0_q8_0 parity
    // ================================================================
    // docs/1-correctness/bugstofix.md (ModelCompatibility.cs:461): the ONLY ggml-matching Q8_0-weight dot in
    // this codebase -- see MatVecQ8_0's doc comment for why DotQ8_0/DotQ8_0_Q8K were NOT this.

    public static float DotQ8_0_Q8_0(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 32;
        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ8_0_Q8_0_Avx2(row, scratch, numBlocks);
        return DotQ8_0_Q8_0_Scalar(row, scratch, numBlocks);
    }

    public static float DotQ8_0_Q8_0(byte* row, float* input, int cols)
    {
        int scratchBytes = Q8_0ScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8_0(input, cols, scratch);
        return DotQ8_0_Q8_0(row, scratch, cols);
    }

    internal static float DotQ8_0_Q8_0_Scalar(byte* row, byte* scratch, int numBlocks)
    {
        const int bytesPerBlock = 34; // on-disk weight block: fp16 d[2] + qs[32]
        float sumf = 0f;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* wb = row + b * bytesPerBlock;
            byte* sb = scratch + b * 36; // scratch activation block: fp32 d[4] + qs[32]
            float d = HalfConv.ToFloat(wb) * *(float*)sb;
            sbyte* qw = (sbyte*)(wb + 2);
            sbyte* qa = (sbyte*)(sb + 4);
            int isum = 0;
            for (int i = 0; i < 32; i++) isum += qw[i] * qa[i];
            sumf += d * isum;
        }
        return sumf;
    }

    /// <summary>
    /// Instruction-for-instruction port of ggml's real AVX2 <c>ggml_vec_dot_q8_0_q8_0</c> --
    /// per-block scale FMA'd into one running Vector256&lt;float&gt; accumulator across the WHOLE
    /// row, one hsum at the very end (not a per-block scalar sum), matching
    /// <c>mul_sum_i8_pairs_float</c>'s sign/abs-based unsigned-times-signed maddubs trick exactly.
    /// </summary>
    internal static float DotQ8_0_Q8_0_Avx2(byte* row, byte* scratch, int numBlocks)
    {
        const int bytesPerBlock = 34;
        var acc = Vector256<float>.Zero;
        var ones16 = Vector256.Create((short)1);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* wb = row + b * bytesPerBlock;
            byte* sb = scratch + b * 36;
            float d = HalfConv.ToFloat(wb) * *(float*)sb;

            var qw = Vector256.LoadUnsafe(ref *(wb + 2)).AsSByte();
            var qa = Vector256.LoadUnsafe(ref *(sb + 4)).AsSByte();

            // mul_sum_i8_pairs_float(qw, qa): ax = |qw|, sy = sign(qa, qw) -- converts a
            // signed*signed dot into the unsigned*signed shape maddubs (VPMADDUBSW) requires.
            var ax = Avx2.Abs(qw);
            var sy = Avx2.Sign(qa, qw);
            var dot16 = Avx2.MultiplyAddAdjacent(ax, sy);
            var dot32 = Avx2.MultiplyAddAdjacent(dot16, ones16);
            var q = Avx.ConvertToVector256Single(dot32);
            acc = Fma.MultiplyAdd(Vector256.Create(d), q, acc);
        }
        return HSum256(acc);
    }

    /// <summary>
    /// Two <see cref="DotQ8_0_Q8_0_Avx2"/> dots against one weight row in a single pass: each weight
    /// block, its fp16 scale and |w| are loaded once, and the two tokens run as independent FMA
    /// chains instead of one serial chain each. Every token's operations and their order are exactly
    /// those of the single dot, so each result is bit-identical to it (pinned by
    /// <c>SimdKernelsQ8KSTests.MatVec4In_BitwiseMatchesSingleMatVec</c> and <c>BatchedMatVecTierTests</c>).
    /// </summary>
    internal static void DotQ8_0_Q8_0_2In_Avx2(byte* row, byte* s0, byte* s1, int numBlocks,
        out float r0, out float r1)
    {
        const int bytesPerBlock = 34;
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        var ones16 = Vector256.Create((short)1);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* wb = row + b * bytesPerBlock;
            int so = b * 36;
            float dw = HalfConv.ToFloat(wb);
            var qw = Vector256.LoadUnsafe(ref *(wb + 2)).AsSByte();
            var ax = Avx2.Abs(qw);

            var q0 = Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ax,
                Avx2.Sign(Vector256.LoadUnsafe(ref *(s0 + so + 4)).AsSByte(), qw)), ones16));
            var q1 = Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ax,
                Avx2.Sign(Vector256.LoadUnsafe(ref *(s1 + so + 4)).AsSByte(), qw)), ones16));

            acc0 = Fma.MultiplyAdd(Vector256.Create(dw * *(float*)(s0 + so)), q0, acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(dw * *(float*)(s1 + so)), q1, acc1);
        }
        r0 = HSum256(acc0); r1 = HSum256(acc1);
    }

    /// <summary>
    /// Four <see cref="DotQ8_0_Q8_0_Avx2"/> dots against one weight row in a single pass: each weight
    /// block, its fp16 scale and |w| are loaded once, and the four tokens run as independent FMA
    /// chains instead of one serial chain each. Every token's operations and their order are exactly
    /// those of the single dot, so each result is bit-identical to it (pinned by
    /// <c>SimdKernelsQ8KSTests.MatVec4In_BitwiseMatchesSingleMatVec</c>).
    /// </summary>
    /// <summary><see cref="DotQ8_0_Q8_0_4In_Avx2"/> with a scalar fallback, in the <c>FourInDot</c> shape the batched Q8
    /// prefill dispatch uses. Each output is bit-identical to <see cref="DotQ8_0_Q8_0"/> on the same scratch row.</summary>
    internal static void DotQ8_0_Q8_0_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float r0, out float r1, out float r2, out float r3)
    {
        int nb = cols / 32;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ8_0_Q8_0_4In_Avx2(row, s0, s1, s2, s3, nb, out r0, out r1, out r2, out r3);
            return;
        }
        r0 = DotQ8_0_Q8_0_Scalar(row, s0, nb);
        r1 = DotQ8_0_Q8_0_Scalar(row, s1, nb);
        r2 = DotQ8_0_Q8_0_Scalar(row, s2, nb);
        r3 = DotQ8_0_Q8_0_Scalar(row, s3, nb);
    }

    internal static void DotQ8_0_Q8_0_4In_Avx2(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int numBlocks,
        out float r0, out float r1, out float r2, out float r3)
    {
        const int bytesPerBlock = 34;
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero; var acc3 = Vector256<float>.Zero;
        var ones16 = Vector256.Create((short)1);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* wb = row + b * bytesPerBlock;
            int so = b * 36;
            float dw = HalfConv.ToFloat(wb);
            var qw = Vector256.LoadUnsafe(ref *(wb + 2)).AsSByte();
            var ax = Avx2.Abs(qw);

            var q0 = Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ax,
                Avx2.Sign(Vector256.LoadUnsafe(ref *(s0 + so + 4)).AsSByte(), qw)), ones16));
            var q1 = Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ax,
                Avx2.Sign(Vector256.LoadUnsafe(ref *(s1 + so + 4)).AsSByte(), qw)), ones16));
            var q2 = Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ax,
                Avx2.Sign(Vector256.LoadUnsafe(ref *(s2 + so + 4)).AsSByte(), qw)), ones16));
            var q3 = Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ax,
                Avx2.Sign(Vector256.LoadUnsafe(ref *(s3 + so + 4)).AsSByte(), qw)), ones16));

            acc0 = Fma.MultiplyAdd(Vector256.Create(dw * *(float*)(s0 + so)), q0, acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(dw * *(float*)(s1 + so)), q1, acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(dw * *(float*)(s2 + so)), q2, acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(dw * *(float*)(s3 + so)), q3, acc3);
        }
        r0 = HSum256(acc0); r1 = HSum256(acc1); r2 = HSum256(acc2); r3 = HSum256(acc3);
    }

    // ================================================================
    //  Q3_K Fused MatVec
    // ================================================================

    public static void MatVecQ3K(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 256) * 110;
        int scratchBytes = Q8KScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8K(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ3K_Q8K(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ3K_Q8K(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    /// <summary>
    /// Fused Q3_K dequant-dot with AVX2.
    /// Block = 110 bytes / 256 elements: [hmask:32][qs:64][scales:12][d:FP16].
    /// Uses aux[] uint32 scale unpacking matching ggml exactly.
    /// </summary>
    public static float DotQ3K(byte* row, float* input, int cols)
    {
        int numBlocks = cols / 256;

        if (!Fma.IsSupported)
            return DotQ3K_Scalar(row, input, cols, numBlocks);

        const uint kmask1 = 0x03030303;
        const uint kmask2 = 0x0f0f0f0f;

        var acc = Vector256<float>.Zero;
        var mask03 = Vector256.Create(0x03);
        var four = Vector256.Create(4);
        int elemOff = 0;

        Span<uint> aux = stackalloc uint[4];
        Span<sbyte> scales = stackalloc sbyte[16];

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dAll = HalfConv.ToFloat(x + 108);

            // Unpack scales using aux[] manipulation (matching ggml)
            aux[0] = *(uint*)(x + 96);
            aux[1] = *(uint*)(x + 100);
            uint tmp = *(uint*)(x + 104);
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

            // Extract 16 scale bytes from aux
            for (int i = 0; i < 4; i++)
            {
                scales[i * 4 + 0] = (sbyte)(byte)(aux[i] >> 0);
                scales[i * 4 + 1] = (sbyte)(byte)(aux[i] >> 8);
                scales[i * 4 + 2] = (sbyte)(byte)(aux[i] >> 16);
                scales[i * 4 + 3] = (sbyte)(byte)(aux[i] >> 24);
            }

            byte* qs = x + 32; // qs at byte 32
            byte* hm = x;       // hmask at byte 0
            int qOff = 0;
            int isIdx = 0;
            byte m = 1;

            for (int n = 0; n < 256; n += 128)
            {
                for (int j = 0; j < 4; j++)
                {
                    float dl = dAll * (scales[isIdx++] - 32);
                    var vDl = Vector256.Create(dl);

                    // First 16 elements
                    for (int l = 0; l < 16; l += 8)
                    {
                        var qBytes = LoadBytes8(qs + qOff + l);
                        var qInts = Avx2.ConvertToVector256Int32(qBytes);
                        var shifted = j switch {
                            0 => qInts,
                            1 => Avx2.ShiftRightLogical(qInts, 2),
                            2 => Avx2.ShiftRightLogical(qInts, 4),
                            _ => Avx2.ShiftRightLogical(qInts, 6),
                        };
                        var q2 = Avx2.And(shifted, mask03);

                        // High bit from hmask: subtract 4 if hmask bit is NOT set
                        var hmBytes = LoadBytes8(hm + l);
                        var hmInts = Avx2.ConvertToVector256Int32(hmBytes);
                        var hmBit = Avx2.And(hmInts, Vector256.Create((int)m));
                        // If bit set → 0, if not set → 4
                        var sub = Avx2.And(Avx2.CompareEqual(hmBit, Vector256<int>.Zero), four);
                        var q3 = Avx2.Subtract(q2, sub);

                        var deq = Avx.Multiply(vDl, Avx.ConvertToVector256Single(q3));
                        acc = Fma.MultiplyAdd(deq, Avx.LoadVector256(input + elemOff), acc);
                        elemOff += 8;
                    }

                    // Second 16 elements (qs + 16, hm + 16)
                    dl = dAll * (scales[isIdx++] - 32);
                    vDl = Vector256.Create(dl);

                    for (int l = 0; l < 16; l += 8)
                    {
                        var qBytes = LoadBytes8(qs + qOff + 16 + l);
                        var qInts = Avx2.ConvertToVector256Int32(qBytes);
                        var shifted = j switch {
                            0 => qInts,
                            1 => Avx2.ShiftRightLogical(qInts, 2),
                            2 => Avx2.ShiftRightLogical(qInts, 4),
                            _ => Avx2.ShiftRightLogical(qInts, 6),
                        };
                        var q2 = Avx2.And(shifted, mask03);

                        var hmBytes = LoadBytes8(hm + 16 + l);
                        var hmInts = Avx2.ConvertToVector256Int32(hmBytes);
                        var hmBit = Avx2.And(hmInts, Vector256.Create((int)m));
                        var sub = Avx2.And(Avx2.CompareEqual(hmBit, Vector256<int>.Zero), four);
                        var q3 = Avx2.Subtract(q2, sub);

                        var deq = Avx.Multiply(vDl, Avx.ConvertToVector256Single(q3));
                        acc = Fma.MultiplyAdd(deq, Avx.LoadVector256(input + elemOff), acc);
                        elemOff += 8;
                    }

                    m <<= 1;
                }
                qOff += 32;
            }
        }

        return HSum256(acc);
    }

    private static float DotQ3K_Scalar(byte* row, float* input, int cols, int numBlocks)
    {
        const uint kmask1 = 0x03030303;
        const uint kmask2 = 0x0f0f0f0f;
        float acc = 0;
        int elemOff = 0;
        Span<uint> aux = stackalloc uint[4];

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dAll = HalfConv.ToFloat(x + 108);

            aux[0] = *(uint*)(x + 96); aux[1] = *(uint*)(x + 100);
            uint tmp = *(uint*)(x + 104);
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

            byte* qs = x + 32; byte* hm = x;
            int qOff = 0; int isIdx = 0; byte m = 1;

            for (int n = 0; n < 256; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; j++)
                {
                    int scByte = (int)(byte)((aux[isIdx / 4] >> ((isIdx % 4) * 8)) & 0xFF);
                    float dl = dAll * (scByte - 32); isIdx++;
                    for (int l = 0; l < 16; l++)
                    {
                        int q = ((qs[qOff + l] >> shift) & 3) - ((hm[l] & m) != 0 ? 0 : 4);
                        acc += dl * q * input[elemOff++];
                    }
                    scByte = (int)(byte)((aux[isIdx / 4] >> ((isIdx % 4) * 8)) & 0xFF);
                    dl = dAll * (scByte - 32); isIdx++;
                    for (int l = 0; l < 16; l++)
                    {
                        int q = ((qs[qOff + l + 16] >> shift) & 3) - ((hm[l + 16] & m) != 0 ? 0 : 4);
                        acc += dl * q * input[elemOff++];
                    }
                    shift += 2; m <<= 1;
                }
                qOff += 32;
            }
        }
        return acc;
    }

    // ================================================================
    //  Q2_K Fused MatVec
    // ================================================================

    public static void MatVecQ2K(float* output, byte* weights, float* input, int rows, int cols)
    {
        int bytesPerRow = (cols / 256) * 84;
        int scratchBytes = Q8KScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8K(input, cols, scratch);

        if (rows >= MinRowsForParallel)
        {
            var w = weights; var s = scratch; var outp = output; int c = cols;
            KernelFor(0, rows, i =>
            {
                outp[i] = DotQ2K_Q8K(w + (long)i * bytesPerRow, s, c);
            });
        }
        else
        {
            for (int i = 0; i < rows; i++)
                output[i] = DotQ2K_Q8K(weights + (long)i * bytesPerRow, scratch, cols);
        }
    }

    // ================================================================
    //  Q2_K Fused Dequant-Dot  (one row)
    // ================================================================

    /// <summary>
    /// Fused Q2_K dequant-dot with AVX2. Block = 84 bytes / 256 elements.
    /// Layout: [scales:16][qs:64][d:FP16][dmin:FP16].
    /// The 64 qs bytes are read 4 times with shifts 0,2,4,6 per 128-element group.
    /// </summary>
    public static float DotQ2K(byte* row, float* input, int cols)
    {
        int numBlocks = cols / 256;

        if (!Fma.IsSupported)
            return DotQ2K_Scalar(row, input, cols, numBlocks);

        var acc = Vector256<float>.Zero;
        var mask03 = Vector256.Create(0x03);
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 84;
            float d = HalfConv.ToFloat(x + 80);
            float min = HalfConv.ToFloat(x + 82);
            byte* sc = x;       // scales at byte 0
            byte* qs = x + 16;  // qs at byte 16

            int qOff = 0;
            int isIdx = 0;
            for (int n = 0; n < 256; n += 128)
            {
                // Unrolled: 4 shifts (0, 2, 4, 6) as constants
                for (int j = 0; j < 4; j++)
                {
                    byte scByte = sc[isIdx++];
                    var dl = Vector256.Create(d * (scByte & 0xF));
                    var negMl = Vector256.Create(-(min * (scByte >> 4)));

                    for (int l = 0; l < 16; l += 8)
                    {
                        var bytes = LoadBytes8(qs + qOff + l);
                        var ints = Avx2.ConvertToVector256Int32(bytes);
                        // Shift by constant: j=0→0, j=1→2, j=2→4, j=3→6
                        var shifted = j switch {
                            0 => ints,
                            1 => Avx2.ShiftRightLogical(ints, 2),
                            2 => Avx2.ShiftRightLogical(ints, 4),
                            _ => Avx2.ShiftRightLogical(ints, 6),
                        };
                        var q = Avx2.And(shifted, mask03);
                        var deq = Fma.MultiplyAdd(dl, Avx.ConvertToVector256Single(q), negMl);
                        acc = Fma.MultiplyAdd(deq, Avx.LoadVector256(input + elemOff + n + j * 32 + l), acc);
                    }

                    scByte = sc[isIdx++];
                    dl = Vector256.Create(d * (scByte & 0xF));
                    negMl = Vector256.Create(-(min * (scByte >> 4)));

                    for (int l = 0; l < 16; l += 8)
                    {
                        var bytes = LoadBytes8(qs + qOff + 16 + l);
                        var ints = Avx2.ConvertToVector256Int32(bytes);
                        var shifted = j switch {
                            0 => ints,
                            1 => Avx2.ShiftRightLogical(ints, 2),
                            2 => Avx2.ShiftRightLogical(ints, 4),
                            _ => Avx2.ShiftRightLogical(ints, 6),
                        };
                        var q = Avx2.And(shifted, mask03);
                        var deq = Fma.MultiplyAdd(dl, Avx.ConvertToVector256Single(q), negMl);
                        acc = Fma.MultiplyAdd(deq, Avx.LoadVector256(input + elemOff + n + j * 32 + 16 + l), acc);
                    }
                }
                qOff += 32;
            }
            elemOff += 256;
        }

        return HSum256(acc);
    }

    private static float DotQ2K_Scalar(byte* row, float* input, int cols, int numBlocks)
    {
        float acc = 0;
        int elemOff = 0;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 84;
            float d = HalfConv.ToFloat(x + 80);
            float min = HalfConv.ToFloat(x + 82);
            byte* sc = x;
            byte* qs = x + 16;

            int qOff = 0;
            int isIdx = 0;
            int yOff = elemOff;
            for (int n = 0; n < 256; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; j++)
                {
                    byte scByte = sc[isIdx++];
                    float dl = d * (scByte & 0xF);
                    float ml = min * (scByte >> 4);
                    for (int l = 0; l < 16; l++)
                        acc += (dl * ((qs[qOff + l] >> shift) & 3) - ml) * input[yOff++];

                    scByte = sc[isIdx++];
                    dl = d * (scByte & 0xF);
                    ml = min * (scByte >> 4);
                    for (int l = 0; l < 16; l++)
                        acc += (dl * ((qs[qOff + l + 16] >> shift) & 3) - ml) * input[yOff++];

                    shift += 2;
                }
                qOff += 32;
            }
            elemOff += 256;
        }
        return acc;
    }

    // ================================================================
    //  Q2_K · Q8_K Dot Product  (one row, pre-quantized input)
    // ================================================================
    // Mirrors ggml_vec_dot_q2_K_q8_K exactly (examples/ggml/src/ggml-cpu/quants.c). Unlike
    // DotQ2K's per-element float dequant-then-FMA, this quantizes the activation to int8 ONCE
    // per super-block (via QuantizeRowToQ8K -- same scratch this file already builds for
    // DotQ6K_Q8K/DotQ3K_Q8K), then keeps the whole 256-element reduction in INTEGER (isum, isuml)
    // domain, applying the two FP scale corrections (dall, dmin) only once per super-block at
    // the very end. This is not merely "more precise" or "less precise" than the float path --
    // it is ggml's actual arithmetic, bit-for-bit reproducible, whereas the float path's
    // per-element rounding order can never exactly match it. See docs/1-correctness/bugstofix.md's 2026-08-21
    // deepseek2 investigation for the full derivation of why this matters for greedy-parity.
    public static float DotQ2K_Q8K(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported && Ssse3.IsSupported)
            return DotQ2K_Q8K_Avx2(row, scratch, numBlocks);
        return DotQ2K_Q8K_Scalar(row, scratch, numBlocks);
    }

    /// <summary>
    /// docs/1-correctness/bugstofix.md (ModelCompatibility.cs:461, deepseek2 investigation): this scalar loop
    /// mirrors ggml's <c>ggml_vec_dot_q2_K_q8_K_generic</c> exactly — correct in isolation, but NOT
    /// what a real x86 llama.cpp build actually executes. ggml dispatches to a hand-written AVX2
    /// kernel (examples/ggml/src/ggml-cpu/arch/x86/quants.c) that sums in a fundamentally different
    /// order: 8 parallel float32 SIMD lanes accumulated across ALL super-blocks with ONE horizontal
    /// reduction at the very end, versus this loop's per-block sequential scalar
    /// <c>sumf += dall*isum - dmin*summs</c>. Floating-point addition is not associative, so the two
    /// orders round differently at the ULP level — exactly the kind of "SIMD reduction order"
    /// residual the activation-precision-matching fix (see the bugstofix entry above) could not
    /// close on its own. <see cref="DotQ2K_Q8K_Avx2"/> replicates ggml's real AVX2 kernel
    /// instruction-for-instruction (same lane accumulation, same single end-of-loop horizontal sum)
    /// for exactly this reason. This scalar version remains the correct, portable fallback for
    /// non-AVX2 hardware — it is not being deleted, just no longer the path a real x86 build takes.
    /// </summary>
    internal static float DotQ2K_Q8K_Scalar(byte* row, byte* scratch, int numBlocks)
    {
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 4);
        short* bsumsArr = (short*)(scratch + numBlocks * 4 + numBlocks * 256);

        float sumf = 0f;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 84;
            byte* sc = x;       // scales[16]
            byte* q2 = x + 16;  // qs[64]
            float dw = HalfConv.ToFloat(x + 80);
            float dminW = HalfConv.ToFloat(x + 82);
            float dy = dArr[b];

            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            int summs = 0;
            for (int j = 0; j < 16; j++)
                summs += bsums[j] * (sc[j] >> 4);

            float dall = dy * dw;
            float dmin = dy * dminW;

            int isum = 0;
            int isIdx = 0;
            int q2Off = 0;
            int q8Off = 0;
            for (int k = 0; k < 2; k++) // QK_K/128 = 256/128
            {
                int shift = 0;
                for (int j = 0; j < 4; j++)
                {
                    int d0 = sc[isIdx++] & 0xF;
                    int isuml = 0;
                    for (int l = 0; l < 16; l++) isuml += q8[q8Off + l] * ((q2[q2Off + l] >> shift) & 3);
                    isum += d0 * isuml;

                    int d1 = sc[isIdx++] & 0xF;
                    isuml = 0;
                    for (int l = 0; l < 16; l++) isuml += q8[q8Off + 16 + l] * ((q2[q2Off + 16 + l] >> shift) & 3);
                    isum += d1 * isuml;

                    shift += 2;
                    q8Off += 32;
                }
                q2Off += 32;
            }
            sumf += dall * isum - dmin * summs;
        }
        return sumf;
    }

    // Byte-shuffle tables replicating one 16-bit scale lane across 8 output lanes each, matching
    // ggml's get_scale_shuffle_q3k(0..3) exactly (examples/ggml/src/ggml-cpu/arch/x86/quants.c).
    // scales[j] (see DotQ2K_Q8K_Avx2) holds 8 real int16 scale values duplicated into both 128-bit
    // halves; shuffle i selects the byte-pair for scale index 2*i (low 8 lanes) and 2*i+1 (high 8
    // lanes) and broadcasts each across 8 lanes so it lines up with MultiplyAddAdjacent's pairing.
    private static readonly Vector256<byte> s_q2kScaleShuffle0 = Vector256.Create(
        (byte)0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3);
    private static readonly Vector256<byte> s_q2kScaleShuffle1 = Vector256.Create(
        (byte)4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7);
    private static readonly Vector256<byte> s_q2kScaleShuffle2 = Vector256.Create(
        (byte)8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11);
    private static readonly Vector256<byte> s_q2kScaleShuffle3 = Vector256.Create(
        (byte)12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15);

    /// <summary>
    /// Instruction-for-instruction port of ggml's real AVX2 <c>ggml_vec_dot_q2_K_q8_K</c> — same
    /// operation order and lane-parallel accumulation, not just the same formula. See the doc
    /// comment on <see cref="DotQ2K_Q8K_Scalar"/> for why order (not just correctness) matters here.
    /// </summary>
    /// <summary>One 128-weight half of a Q2_K super-block (ggml's inner <c>j</c> iteration): 4 x 32 two-bit weights against 4 x 32 activations, each product pair scaled by
    /// its shuffled scale lane. Written out per half, with the shuffle masks as arguments, because RyuJIT does not unroll the 2-iteration loop and then reloads the
    /// static masks (behind a class-init check) on every pass.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Q2KHalf(byte* q2p, sbyte* q8p, Vector256<byte> scaleV, Vector256<byte> m3,
        Vector256<byte> sh0, Vector256<byte> sh1, Vector256<byte> sh2, Vector256<byte> sh3)
    {
        var q2bits = Avx.LoadVector256(q2p);
        var pw0 = Avx2.MultiplyAddAdjacent(Avx2.And(q2bits, m3), Avx.LoadVector256(q8p));
        var pw1 = Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(q2bits.AsUInt16(), 2).AsByte(), m3), Avx.LoadVector256(q8p + 32));
        var pw2 = Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(q2bits.AsUInt16(), 4).AsByte(), m3), Avx.LoadVector256(q8p + 64));
        var pw3 = Avx2.MultiplyAddAdjacent(Avx2.And(Avx2.ShiftRightLogical(q2bits.AsUInt16(), 6).AsByte(), m3), Avx.LoadVector256(q8p + 96));
        var p0 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(scaleV, sh0).AsInt16(), pw0);
        var p1 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(scaleV, sh1).AsInt16(), pw1);
        var p2 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(scaleV, sh2).AsInt16(), pw2);
        var p3 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(scaleV, sh3).AsInt16(), pw3);
        return Avx2.Add(Avx2.Add(p0, p1), Avx2.Add(p2, p3));
    }

    internal static float DotQ2K_Q8K_Avx2(byte* row, byte* scratch, int numBlocks)
    {
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 4);
        short* bsumsArr = (short*)(scratch + numBlocks * 4 + numBlocks * 256);

        var m3 = Vector256.Create((byte)3);
        var m4 = Vector128.Create((byte)0xF);
        var acc = Vector256<float>.Zero;
        var sh0 = s_q2kScaleShuffle0; var sh1 = s_q2kScaleShuffle1; var sh2 = s_q2kScaleShuffle2; var sh3 = s_q2kScaleShuffle3;

        for (int i = 0; i < numBlocks; i++)
        {
            byte* x = row + i * 84;
            byte* sc = x;       // scales[16]: low nibble = scale, high nibble = min
            byte* q2 = x + 16;  // qs[64]
            float d = dArr[i] * HalfConv.ToFloat(x + 80);
            float dmin = -dArr[i] * HalfConv.ToFloat(x + 82);

            sbyte* q8 = qsArr + i * 256;
            short* bsums = bsumsArr + i * 16;

            var minsAndScales = Vector128.LoadUnsafe(ref *sc);
            var scales8 = Sse2.And(minsAndScales, m4);
            var mins8 = Sse2.And(Sse2.ShiftRightLogical(minsAndScales.AsUInt16(), 4).AsByte(), m4);
            var mins = Avx2.ConvertToVector256Int16(mins8.AsSByte());
            var prod = Avx2.MultiplyAddAdjacent(mins, Vector256.LoadUnsafe(ref *bsums));
            acc = Fma.MultiplyAdd(Vector256.Create(dmin), Avx.ConvertToVector256Single(prod), acc);

            var allScales = Avx2.ConvertToVector256Int16(scales8.AsSByte());
            var lScales = allScales.GetLower();
            var hScales = allScales.GetUpper();
            var scales0 = Vector256.Create(lScales, lScales).AsByte();
            var scales1 = Vector256.Create(hScales, hScales).AsByte();

            // scales[j] supplies the 8 scale values of half j; shuffle masks 0..3 pick the pair for each of its four 32-weight groups (ggml: get_scale_shuffle_q3k(0..3)).
            var sumi = Avx2.Add(Q2KHalf(q2, q8, scales0, m3, sh0, sh1, sh2, sh3), Q2KHalf(q2 + 32, q8 + 128, scales1, m3, sh0, sh1, sh2, sh3));

            acc = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(sumi), acc);
        }
        return HSum256(acc);
    }

    // ================================================================
    //  Q8_K Input Quantization (used by Q6_K dot for parity with ggml)
    // ================================================================
    // Scratch layout, one entry per super-block of 256 input floats (nb = cols/256):
    //   [0 .. nb*4):                          float d[nb]
    //   [nb*4 .. nb*4 + nb*256):              sbyte qs[nb*256]
    //   [nb*4 + nb*256 .. nb*4 + nb*256 + nb*32):  short bsums[nb*16]
    //
    // Mirrors ggml's block_q8_K but laid out as SoA so each array is contiguous
    // across super-blocks (cheaper to load in the dot kernel).

    public static int Q8KScratchBytes(int cols)
    {
        int nb = cols / 256;
        return nb * 4 + nb * 256 + nb * 32;
    }

    /// <summary>
    /// Quantize a row of float input to Q8_K format, mirroring ggml's
    /// quantize_row_q8_K_ref. Scale is iscale = -127/max where max is the
    /// signed element with largest |·|. Single FP rounding per element.
    /// </summary>
    public static void QuantizeRowToQ8K(float* input, int cols, byte* scratch)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        short* bsumsArr = (short*)(scratch + nb * 4 + nb * 256);

        for (int b = 0; b < nb; b++)
        {
            float* x = input + b * 256;
            sbyte* qs = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            if (Avx2.IsSupported)
            {
                dArr[b] = QuantizeBlockToQ8K(x, qs, bsums);
                continue;
            }

            float max = 0f, amax = 0f;
            for (int j = 0; j < 256; j++)
            {
                float ax = MathF.Abs(x[j]);
                if (ax > amax) { amax = ax; max = x[j]; }
            }

            if (amax == 0f)
            {
                dArr[b] = 0f;
                for (int j = 0; j < 256; j++) qs[j] = 0;
                for (int j = 0; j < 16; j++) bsums[j] = 0;
                continue;
            }

            float iscale = -127.0f / max;
            for (int j = 0; j < 256; j++)
            {
                int v = (int)MathF.Round(iscale * x[j], MidpointRounding.ToEven);
                if (v > 127) v = 127;
                qs[j] = (sbyte)v;
            }
            for (int j = 0; j < 16; j++)
            {
                int sum = 0;
                for (int ii = 0; ii < 16; ii++) sum += qs[j * 16 + ii];
                bsums[j] = (short)sum;
            }
            dArr[b] = 1.0f / iscale;
        }
    }

    /// <summary>One block of <see cref="QuantizeRowToQ8K"/>, with the same bits; returns its scale.</summary>
    private static float QuantizeBlockToQ8K(float* x, sbyte* qs, short* bsums)
    {
        var size = Vector256.Create(0x7FFFFFFF).AsSingle();
        var most = Vector256<float>.Zero;
        for (int j = 0; j < 256; j += 8) most = Avx.Max(Avx.And(Avx.LoadVector256(x + j), size), most);
        var half = Sse.Max(most.GetLower(), most.GetUpper());
        half = Sse.Max(half, Sse.MoveHighToLow(half, half));
        float amax = Sse.MaxScalar(half, Sse.Shuffle(half, half, 1)).ToScalar();
        if (amax == 0f)
        {
            new Span<sbyte>(qs, 256).Clear();
            new Span<short>(bsums, 16).Clear();
            return 0f;
        }
        // The first of the largest values gives the sign.
        var largest = Vector256.Create(amax);
        int first = 0, found;
        while ((found = Avx.MoveMask(Avx.CompareEqual(Avx.And(Avx.LoadVector256(x + first), size), largest))) == 0) first += 8;
        float iscale = -127.0f / x[first + System.Numerics.BitOperations.TrailingZeroCount(found)];

        var scale = Vector256.Create(iscale);
        var order = Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7);
        var shift = Vector256.Create((byte)0x80); // makes them unsigned, for the instruction that adds eight bytes
        for (int j = 0; j < 256; j += 32)
        {
            var low = Avx2.PackSignedSaturate(Rounded(x + j), Rounded(x + j + 8));
            var high = Avx2.PackSignedSaturate(Rounded(x + j + 16), Rounded(x + j + 24));
            var values = Avx2.PermuteVar8x32(Avx2.PackSignedSaturate(low, high).AsInt32(), order).AsSByte();
            values.Store(qs + j);
            var sums = Avx2.SumAbsoluteDifferences(Avx2.Xor(values.AsByte(), shift), Vector256<byte>.Zero);
            bsums[j / 16] = (short)(sums.GetElement(0) + sums.GetElement(4) - 16 * 128);
            bsums[j / 16 + 1] = (short)(sums.GetElement(8) + sums.GetElement(12) - 16 * 128);
        }
        return 1.0f / iscale;

        Vector256<int> Rounded(float* from) => Avx.ConvertToVector256Int32(Avx.Multiply(scale, Avx.LoadVector256(from)));
    }

    /// <summary>
    /// Quantizes N prompt activation tokens (input: [batchSize, cols]) into Q8_K scratch blocks in parallel.
    /// </summary>
    public static void QuantizePromptToQ8K(float* input, int batchSize, int cols, byte* scratchBase)
    {
        long bytesPerRow = Q8KScratchBytes(cols);
        Parallel.For(0, batchSize, n =>
        {
            QuantizeRowToQ8K(input + (long)n * cols, cols, scratchBase + (long)n * bytesPerRow);
        });
    }

    // ================================================================
    //  Q6_K · Q8_K Dot Product  (one row, pre-quantized input)
    // ================================================================
    // Mirrors ggml_vec_dot_q6_K_q8_K. The crucial difference vs the legacy
    // dequant-FMA path is that the input is quantized to int8 once per super-
    // block (one FP rounding per input element), then the inner dot is done
    // entirely in int domain (u8·i8 → i16 via maddubs, ×i8 scale → i32 via
    // madd), with a single FP multiply by d_super = d_w * d_y at the end.
    // This collapses 256 per-element FP rounding steps to ~1 per super-block,
    // which matches what llama.cpp produces and removes the Q6_K direction
    // drift that caused the Qwen3.6-27B-MTP pos-12 argmax flip.

    public static float DotQ6K_Q8K(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 256;

        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ6K_Q8K_Avx2(row, scratch, cols, numBlocks);

        return DotQ6K_Q8K_Scalar(row, scratch, numBlocks);
    }

    public static float DotQ6K(byte* row, float* input, int cols)
    {
        int scratchBytes = Q8KScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8K(input, cols, scratch);
        return DotQ6K_Q8K(row, scratch, cols);
    }

    private static float DotQ6K_Q8K_Scalar(byte* row, byte* scratch, int numBlocks)
    {
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 4);
        short* bsumsArr = (short*)(scratch + numBlocks * 4 + numBlocks * 256);

        float acc = 0f;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 210;
            byte* ql = x;
            byte* qh = x + 128;
            sbyte* sc = (sbyte*)(x + 192);
            float dw = HalfConv.ToFloat(x + 208);
            float dy = dArr[b];
            float dSuper = dw * dy;

            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            // Integer accumulator over the whole super-block
            int sumi = 0;
            // -32 offset correction: sum(32 * sc[i] * bsums[i]) over 16 sub-groups
            int offsetCorr = 0;
            for (int g = 0; g < 16; g++)
                offsetCorr += (int)sc[g] * bsums[g];
            offsetCorr <<= 5;  // × 32

            int qlOff = 0, qhOff = 0, scBase = 0, qOff = 0;
            for (int half = 0; half < 2; half++)
            {
                for (int l = 0; l < 32; l++)
                {
                    int isc = l / 16;
                    // Unsigned 6-bit reconstruction (no -32 offset; subtracted via offsetCorr)
                    int q1u = (ql[qlOff + l] & 0xF) | (((qh[qhOff + l] >> 0) & 3) << 4);
                    int q2u = (ql[qlOff + l + 32] & 0xF) | (((qh[qhOff + l] >> 2) & 3) << 4);
                    int q3u = (ql[qlOff + l] >> 4) | (((qh[qhOff + l] >> 4) & 3) << 4);
                    int q4u = (ql[qlOff + l + 32] >> 4) | (((qh[qhOff + l] >> 6) & 3) << 4);

                    sumi += (int)sc[scBase + isc] * q1u * q8[qOff + l];
                    sumi += (int)sc[scBase + isc + 2] * q2u * q8[qOff + 32 + l];
                    sumi += (int)sc[scBase + isc + 4] * q3u * q8[qOff + 64 + l];
                    sumi += (int)sc[scBase + isc + 6] * q4u * q8[qOff + 96 + l];
                }
                qOff += 128;
                qlOff += 64;
                qhOff += 32;
                scBase += 8;
            }

            acc += dSuper * (sumi - offsetCorr);
        }
        return acc;
    }

    /// <summary>
    /// Expand a Q6_K super-block's sixteen int8 scales into the eight <c>Vector256&lt;short&gt;</c>
    /// vectors its dot loop multiplies by — vector <c>k</c> holding <c>scales[2k]</c> in lanes 0-7
    /// and <c>scales[2k+1]</c> in lanes 8-15.
    ///
    /// <para><b>Why this exists.</b> The previous shape built each vector inside the <c>j</c> loop as
    /// <c>Vector256.Create(Vector128.Create((short)sc[n]), Vector128.Create((short)sc[n+1]))</c>.
    /// From a <i>runtime scalar</i> that is a byte load, a sign-extend and a <c>vpbroadcastw</c>,
    /// twice, then a <c>vinsertf128</c> — roughly 5-7 instructions per scale, re-reading
    /// <c>sc[]</c> from memory on every iteration. llama.cpp's <c>ggml_vec_dot_q6_K_q8_K</c> spends
    /// <b>two</b>: one <c>pshufb</c> against a register-resident <c>scales</c>, one
    /// <c>vpmovsxbw</c>. That difference was measured as the bulk of a 1.71x isolated gap on a
    /// kernel otherwise instruction-for-instruction identical.</para>
    ///
    /// <para><b>Why the masks are written out longhand.</b> They must be JIT constants. The earlier
    /// attempt at this (documented as a 6.3x regression) held them in a
    /// <c>static readonly Vector128&lt;byte&gt;[]</c> — a managed array, so every access in the
    /// innermost loop paid a static-field load plus a bounds check, swamping the two instructions it
    /// saved. Written as literal <c>Vector128.Create</c> calls they fold into a data-section load
    /// with no array and no bounds check. Do not refactor these into a table.</para>
    ///
    /// <para><b>Bit-identical to what it replaces</b>, not merely close: <c>pshufb</c> yields
    /// <c>[sc[2k] x8, sc[2k+1] x8]</c> and <c>cvtepi8_epi16</c> sign-extends lane-for-lane, which is
    /// exactly the old pair-of-broadcasts. The kernel-bench checksum gate is what proves it.</para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q6KBuildScaleVectors(Vector128<sbyte> scales, Vector256<short>* dst)
    {
        dst[0] = Avx2.ConvertToVector256Int16(Ssse3.Shuffle(scales, Vector128.Create(
            (sbyte)0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1)));
        dst[1] = Avx2.ConvertToVector256Int16(Ssse3.Shuffle(scales, Vector128.Create(
            (sbyte)2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3)));
        dst[2] = Avx2.ConvertToVector256Int16(Ssse3.Shuffle(scales, Vector128.Create(
            (sbyte)4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5)));
        dst[3] = Avx2.ConvertToVector256Int16(Ssse3.Shuffle(scales, Vector128.Create(
            (sbyte)6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7)));
        dst[4] = Avx2.ConvertToVector256Int16(Ssse3.Shuffle(scales, Vector128.Create(
            (sbyte)8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9)));
        dst[5] = Avx2.ConvertToVector256Int16(Ssse3.Shuffle(scales, Vector128.Create(
            (sbyte)10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11)));
        dst[6] = Avx2.ConvertToVector256Int16(Ssse3.Shuffle(scales, Vector128.Create(
            (sbyte)12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13)));
        dst[7] = Avx2.ConvertToVector256Int16(Ssse3.Shuffle(scales, Vector128.Create(
            (sbyte)14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15)));
    }

    private static float DotQ6K_Q8K_Avx2(byte* row, byte* scratch, int cols, int numBlocks)
    {
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 4);
        short* bsumsArr = (short*)(scratch + numBlocks * 4 + numBlocks * 256);

        var m3 = Vector256.Create((byte)0x03);
        var m12 = Vector256.Create((byte)0x0C);
        var m48 = Vector256.Create((byte)0x30);
        var m192 = Vector256.Create((byte)0xC0);
        var m15 = Vector256.Create((byte)0x0F);
        var acc = Vector256<float>.Zero;

        // The eight per-16-element scale vectors of the current super-block. Built once per block
        // (see Q6KBuildScaleVectors) and read back as a plain 32-byte stack load inside the j loop,
        // instead of being reconstructed from scalar memory on every iteration. Hoisted out of the
        // block loop so the stackalloc happens once, not numBlocks times.
        Vector256<short>* scv = stackalloc Vector256<short>[8];

        for (int i = 0; i < numBlocks; i++)
        {
            byte* x = row + i * 210;
            byte* ql = x;
            byte* qh = x + 128;
            sbyte* sc = (sbyte*)(x + 192);
            float dw = HalfConv.ToFloat(x + 208);
            float dSuper = dw * dArr[i];

            // q8sclsub = (bsums · scales_int16) << 5  →  8 int32
            // bsums: 16 int16. scales: 16 int8 → cvtepi8_epi16 → 16 int16.
            var q8sums = Vector256.LoadUnsafe(ref *(bsumsArr + i * 16));
            var scales128 = Vector128.LoadUnsafe(ref *(byte*)sc).AsSByte();
            Q6KBuildScaleVectors(scales128, scv);
            var scales16 = Avx2.ConvertToVector256Int16(scales128);
            var q8sclsub = Avx2.ShiftLeftLogical(
                Avx2.MultiplyAddAdjacent(q8sums, scales16), 5);

            var sumi = Vector256<int>.Zero;
            sbyte* q8 = (sbyte*)(qsArr + i * 256);

            for (int j = 0; j < 2; j++)
            {
                var q4bits1 = Vector256.LoadUnsafe(ref *(ql + j * 64));
                var q4bits2 = Vector256.LoadUnsafe(ref *(ql + j * 64 + 32));
                var q4bitsH = Vector256.LoadUnsafe(ref *(qh + j * 32));

                // Reconstruct 4 sets of 32 unsigned 6-bit values
                var q4h_0 = Avx2.ShiftLeftLogical(
                    Avx2.And(q4bitsH, m3).AsInt16(), 4).AsByte();
                var q4h_1 = Avx2.ShiftLeftLogical(
                    Avx2.And(q4bitsH, m12).AsInt16(), 2).AsByte();
                var q4h_2 = Avx2.And(q4bitsH, m48);
                var q4h_3 = Avx2.ShiftRightLogical(
                    Avx2.And(q4bitsH, m192).AsInt16(), 2).AsByte();

                var q4_0 = Avx2.Or(Avx2.And(q4bits1, m15), q4h_0);
                var q4_1 = Avx2.Or(Avx2.And(q4bits2, m15), q4h_1);
                var q4_2 = Avx2.Or(
                    Avx2.And(Avx2.ShiftRightLogical(q4bits1.AsInt16(), 4).AsByte(), m15),
                    q4h_2);
                var q4_3 = Avx2.Or(
                    Avx2.And(Avx2.ShiftRightLogical(q4bits2.AsInt16(), 4).AsByte(), m15),
                    q4h_3);

                var q8_0 = Vector256.LoadUnsafe(ref *(q8 + j * 128)).AsSByte();
                var q8_1 = Vector256.LoadUnsafe(ref *(q8 + j * 128 + 32)).AsSByte();
                var q8_2 = Vector256.LoadUnsafe(ref *(q8 + j * 128 + 64)).AsSByte();
                var q8_3 = Vector256.LoadUnsafe(ref *(q8 + j * 128 + 96)).AsSByte();

                // u8 × i8 → i16 pairs (no saturation: |u6×i8| ≤ 63×127 = 8001, pairs ≤ 16002)
                var p16_0 = Avx2.MultiplyAddAdjacent(q4_0, q8_0);
                var p16_1 = Avx2.MultiplyAddAdjacent(q4_1, q8_1);
                var p16_2 = Avx2.MultiplyAddAdjacent(q4_2, q8_2);
                var p16_3 = Avx2.MultiplyAddAdjacent(q4_3, q8_3);

                // Apply 8 per-16-element scales (2 per q4_k). Each scale broadcast
                // to 8 int16 lanes; madd pairs adjacent lanes → 4 int32 outputs
                // per q4_k all sharing the same scale within a 16-elem sub-group.
                int isc = j * 4;
                var sc16_0 = scv[isc + 0];
                var sc16_1 = scv[isc + 1];
                var sc16_2 = scv[isc + 2];
                var sc16_3 = scv[isc + 3];

                var s0 = Avx2.MultiplyAddAdjacent(sc16_0, p16_0);
                var s1 = Avx2.MultiplyAddAdjacent(sc16_1, p16_1);
                var s2 = Avx2.MultiplyAddAdjacent(sc16_2, p16_2);
                var s3 = Avx2.MultiplyAddAdjacent(sc16_3, p16_3);

                sumi = Avx2.Add(sumi, Avx2.Add(Avx2.Add(s0, s1), Avx2.Add(s2, s3)));
            }

            acc = Fma.MultiplyAdd(
                Vector256.Create(dSuper),
                Avx.ConvertToVector256Single(Avx2.Subtract(sumi, q8sclsub)),
                acc);
        }
        return HSum256(acc);
    }

    // ================================================================
    //  Q3_K · Q8_K Dot Product  (one row, pre-quantized input)
    // ================================================================
    // Mirrors ggml_vec_dot_q3_K_q8_K. Same int-domain strategy as
    // DotQ6K_Q8K: weights are reconstructed as unsigned 3-bit values
    // (qu ∈ [0,7]) and the signed offset is amortised across the super-
    // block via the Q8_K bsums. The per-sub-group dl factor in scalar
    // Q3_K is `dAll * (scales[is] - 32)`; here we bake the -32 into the
    // i8 scale so the inner dot stays in int domain.
    //
    // Decomposition:
    //   q3 = qu - 4    (qu = ((qs>>shift)&3) + 4*hmask_bit, in [0,7])
    //   dl * q3 * y    = dl*qu*y  -  4*dl*y
    //   Sum over a 16-element sub-group:
    //     dl * (Σ qu·y)  -  4 * dl * bsums_is
    //   With dl = dAll*(scale-32):
    //     dAll * [(scale-32)*Σ(qu·y)  -  4*(scale-32)*bsums_is]
    //   The second term, summed over all 16 sub-blocks, is the
    //   `q8sclsub` correction = ((bsums·scales_adj) << 2).
    //
    // The auto-on parity gap that #103 surfaced was NOT in this dot —
    // per-kernel int-domain reference matches ggml at 1e-4 rel. The gap
    // is in the Q8_K input quantization itself (per-256-element single
    // scale). The Q8_KS-input variant (Q3K_Q8KS) ships alongside and
    // is what the gated MoE path actually dispatches when both gates
    // resolve to on; see DotQ3K_Q8KS in this file for the per-32 scale
    // path and HybridGdnForwardPass for the routing.

    public static float DotQ3K_Q8K(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 256;

        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ3K_Q8K_Avx2(row, scratch, numBlocks);

        return DotQ3K_Q8K_Scalar(row, scratch, numBlocks);
    }

    public static float DotQ3K_Q8K(byte* row, float* input, int cols)
    {
        int scratchBytes = Q8KScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8K(input, cols, scratch);
        return DotQ3K_Q8K(row, scratch, cols);
    }

    internal static float DotQ3K_Q8K_Scalar(byte* row, byte* scratch, int numBlocks)
    {
        const uint kmask1 = 0x03030303;
        const uint kmask2 = 0x0f0f0f0f;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 4);
        short* bsumsArr = (short*)(scratch + numBlocks * 4 + numBlocks * 256);

        float acc = 0f;
        Span<uint> aux = stackalloc uint[4];
        Span<sbyte> scales = stackalloc sbyte[16];

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dAll = HalfConv.ToFloat(x + 108);
            float dy = dArr[b];
            float dSuper = dAll * dy;

            // Unpack 16 6-bit scales via the ggml aux[] pattern.
            aux[0] = *(uint*)(x + 96);
            aux[1] = *(uint*)(x + 100);
            uint tmp = *(uint*)(x + 104);
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            for (int i = 0; i < 4; i++)
            {
                scales[i * 4 + 0] = (sbyte)(byte)(aux[i] >> 0);
                scales[i * 4 + 1] = (sbyte)(byte)(aux[i] >> 8);
                scales[i * 4 + 2] = (sbyte)(byte)(aux[i] >> 16);
                scales[i * 4 + 3] = (sbyte)(byte)(aux[i] >> 24);
            }

            byte* qs = x + 32;
            byte* hm = x;
            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            // -32 offset correction: 4 * Σ (scale-32) * bsums_is, scaled by dSuper.
            int offsetCorr = 0;
            for (int g = 0; g < 16; g++)
                offsetCorr += ((int)scales[g] - 32) * bsums[g];
            offsetCorr <<= 2; // × 4

            int sumi = 0;
            int qOff = 0;
            int isIdx = 0;
            int qOut = 0;
            byte m = 1;
            for (int half = 0; half < 2; half++)
            {
                int shift = 0;
                for (int j = 0; j < 4; j++)
                {
                    int sc0 = (int)scales[isIdx++] - 32;
                    for (int l = 0; l < 16; l++)
                    {
                        int qu = ((qs[qOff + l] >> shift) & 3) + ((hm[l] & m) != 0 ? 4 : 0);
                        sumi += sc0 * qu * q8[qOut + l];
                    }
                    int sc1 = (int)scales[isIdx++] - 32;
                    for (int l = 0; l < 16; l++)
                    {
                        int qu = ((qs[qOff + 16 + l] >> shift) & 3) + ((hm[16 + l] & m) != 0 ? 4 : 0);
                        sumi += sc1 * qu * q8[qOut + 16 + l];
                    }
                    qOut += 32;
                    shift += 2;
                    m <<= 1;
                }
                qOff += 32;
            }

            acc += dSuper * (sumi - offsetCorr);
        }
        return acc;
    }

    // Shape of ggml_vec_dot_q3_K_q8_K's AVX2 path: SIMD scale unpack, pshufb scale broadcast,
    // high bit as `ql·q8 - 4·(1-h)·q8` (no bsums correction), fully unrolled constant shifts.
    // The block's integer total equals the scalar reference's `qu·q8 - 4·Σscale·bsums`, but it is
    // spread over the 8 i32 lanes as ggml spreads it (the old bsums form subtracted a differently
    // laid-out correction vector), so the per-lane float conversion and FMA round like ggml's and
    // can differ from the previous version in the last bit. See docs/4-performance/perf-sweep-plan.md 10.2.
    private static float DotQ3K_Q8K_Avx2(byte* row, byte* scratch, int numBlocks)
    {
        const uint kmask1 = 0x03030303;
        const uint kmask2 = 0x0f0f0f0f;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 4);

        var m32 = Vector128.Create((sbyte)32);
        var acc = Vector256<float>.Zero;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dSuper = HalfConv.ToFloat(x + 108) * dArr[b];

            // 16 6-bit scales (ggml aux[] pattern), minus 32, widened to i16: the low half's
            // 8 scales broadcast to both lanes for half 0, the high half's for half 1.
            uint a0 = *(uint*)(x + 96), a1 = *(uint*)(x + 100), a2 = *(uint*)(x + 104);
            var sc8 = Vector128.Create(
                (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4),
                (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4),
                ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4),
                ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4)).AsSByte() - m32;
            var sc16 = Avx2.ConvertToVector256Int16(sc8);
            var scLo = Vector256.Create(sc16.GetLower(), sc16.GetLower()).AsByte();
            var scHi = Vector256.Create(sc16.GetUpper(), sc16.GetUpper()).AsByte();

            var hbits = Vector256.LoadUnsafe(ref *x);
            var mbit = Vector256.Create((byte)1);
            sbyte* q8 = qsArr + b * 256;

            var sumi = Q3KHalf(Vector256.LoadUnsafe(ref *(x + 32)), hbits, ref mbit, q8, scLo);
            sumi = Avx2.Add(sumi, Q3KHalf(Vector256.LoadUnsafe(ref *(x + 64)), hbits, ref mbit, q8 + 128, scHi));

            acc = Fma.MultiplyAdd(Vector256.Create(dSuper), Avx.ConvertToVector256Single(sumi), acc);
        }
        return HSum256(acc);
    }

    /// <summary>
    /// Two-input Q3_K · Q8_K: the weight block is loaded and its scales unpacked ONCE and applied to two activations. Per input the arithmetic is
    /// exactly <see cref="DotQ3K_Q8K_Avx2"/> (same group order, same FMA), so each result is bit-identical to the single-input dot. Q3_K had no
    /// shared-decode kernel for the CPU verify path: <c>MatVec2In</c>/<c>MatVec4In</c> fell back to one full pass over the weights per token.
    /// </summary>
    public static void DotQ3K_Q8K_2In(byte* row, byte* s0, byte* s1, int cols, out float r0, out float r1)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported) { DotQ3K_Q8K_Multi_Avx2(row, numBlocks, s0, s1, null, null, out r0, out r1, out _, out _); return; }
        r0 = DotQ3K_Q8K_Scalar(row, s0, numBlocks);
        r1 = DotQ3K_Q8K_Scalar(row, s1, numBlocks);
    }

    /// <summary>Four-input form of <see cref="DotQ3K_Q8K_2In"/>; each result is bit-identical to the single-input dot.</summary>
    public static void DotQ3K_Q8K_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float r0, out float r1, out float r2, out float r3)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported) { DotQ3K_Q8K_Multi_Avx2(row, numBlocks, s0, s1, s2, s3, out r0, out r1, out r2, out r3); return; }
        r0 = DotQ3K_Q8K_Scalar(row, s0, numBlocks);
        r1 = DotQ3K_Q8K_Scalar(row, s1, numBlocks);
        r2 = DotQ3K_Q8K_Scalar(row, s2, numBlocks);
        r3 = DotQ3K_Q8K_Scalar(row, s3, numBlocks);
    }

    // Two inputs when s2 and s3 are null, four otherwise. The per-input body is the loop body of DotQ3K_Q8K_Avx2 verbatim, run on the shared weight load.
    private static void DotQ3K_Q8K_Multi_Avx2(byte* row, int numBlocks, byte* s0, byte* s1, byte* s2, byte* s3,
        out float r0, out float r1, out float r2, out float r3)
    {
        const uint kmask1 = 0x03030303;
        const uint kmask2 = 0x0f0f0f0f;
        bool four = s2 is not null;
        float* d0 = (float*)s0; sbyte* q0 = (sbyte*)(s0 + numBlocks * 4);
        float* d1 = (float*)s1; sbyte* q1 = (sbyte*)(s1 + numBlocks * 4);
        float* d2 = (float*)s2; sbyte* q2 = (sbyte*)(s2 + numBlocks * 4);
        float* d3 = (float*)s3; sbyte* q3 = (sbyte*)(s3 + numBlocks * 4);

        var m32 = Vector128.Create((sbyte)32);
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero; var acc3 = Vector256<float>.Zero;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dw = HalfConv.ToFloat(x + 108);

            uint a0 = *(uint*)(x + 96), a1 = *(uint*)(x + 100), a2 = *(uint*)(x + 104);
            var sc8 = Vector128.Create(
                (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4),
                (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4),
                ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4),
                ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4)).AsSByte() - m32;
            var sc16 = Avx2.ConvertToVector256Int16(sc8);
            var scLo = Vector256.Create(sc16.GetLower(), sc16.GetLower()).AsByte();
            var scHi = Vector256.Create(sc16.GetUpper(), sc16.GetUpper()).AsByte();

            var hbits = Vector256.LoadUnsafe(ref *x);
            var bitsLo = Vector256.LoadUnsafe(ref *(x + 32));
            var bitsHi = Vector256.LoadUnsafe(ref *(x + 64));

            {
                var mbit = Vector256.Create((byte)1);
                var sumi = Q3KHalf(bitsLo, hbits, ref mbit, q0 + b * 256, scLo);
                sumi = Avx2.Add(sumi, Q3KHalf(bitsHi, hbits, ref mbit, q0 + b * 256 + 128, scHi));
                acc0 = Fma.MultiplyAdd(Vector256.Create(dw * d0[b]), Avx.ConvertToVector256Single(sumi), acc0);
            }
            {
                var mbit = Vector256.Create((byte)1);
                var sumi = Q3KHalf(bitsLo, hbits, ref mbit, q1 + b * 256, scLo);
                sumi = Avx2.Add(sumi, Q3KHalf(bitsHi, hbits, ref mbit, q1 + b * 256 + 128, scHi));
                acc1 = Fma.MultiplyAdd(Vector256.Create(dw * d1[b]), Avx.ConvertToVector256Single(sumi), acc1);
            }
            if (four)
            {
                {
                    var mbit = Vector256.Create((byte)1);
                    var sumi = Q3KHalf(bitsLo, hbits, ref mbit, q2 + b * 256, scLo);
                    sumi = Avx2.Add(sumi, Q3KHalf(bitsHi, hbits, ref mbit, q2 + b * 256 + 128, scHi));
                    acc2 = Fma.MultiplyAdd(Vector256.Create(dw * d2[b]), Avx.ConvertToVector256Single(sumi), acc2);
                }
                {
                    var mbit = Vector256.Create((byte)1);
                    var sumi = Q3KHalf(bitsLo, hbits, ref mbit, q3 + b * 256, scLo);
                    sumi = Avx2.Add(sumi, Q3KHalf(bitsHi, hbits, ref mbit, q3 + b * 256 + 128, scHi));
                    acc3 = Fma.MultiplyAdd(Vector256.Create(dw * d3[b]), Avx.ConvertToVector256Single(sumi), acc3);
                }
            }
        }
        r0 = HSum256(acc0); r1 = HSum256(acc1);
        r2 = four ? HSum256(acc2) : 0f; r3 = four ? HSum256(acc3) : 0f;
    }

    /// <summary>
    /// One 128-element half of a Q3_K block against Q8_K: four 32-wide groups at qs shifts
    /// 0/2/4/6 and hmask bits <paramref name="mbit"/>, ×2, ×4, ×8 (advanced in place for the next
    /// half). Each group's lanes 0-15 / 16-31 take consecutive scales out of <paramref name="sc"/>
    /// (8 i16 scales, both lanes).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Q3KHalf(Vector256<byte> q3bits, Vector256<byte> hbits,
        ref Vector256<byte> mbit, sbyte* q8, Vector256<byte> sc)
    {
        var m3 = Vector256.Create((byte)3);
        var p0 = Q3KGroup(Avx2.And(q3bits, m3), hbits, ref mbit, q8);
        var p1 = Q3KGroup(Avx2.And(Avx2.ShiftRightLogical(q3bits.AsInt16(), 2).AsByte(), m3), hbits, ref mbit, q8 + 32);
        var p2 = Q3KGroup(Avx2.And(Avx2.ShiftRightLogical(q3bits.AsInt16(), 4).AsByte(), m3), hbits, ref mbit, q8 + 64);
        var p3 = Q3KGroup(Avx2.And(Avx2.ShiftRightLogical(q3bits.AsInt16(), 6).AsByte(), m3), hbits, ref mbit, q8 + 96);
        var s0 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(sc, Q3KScaleShuffle(0)).AsInt16(), p0);
        var s1 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(sc, Q3KScaleShuffle(1)).AsInt16(), p1);
        var s2 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(sc, Q3KScaleShuffle(2)).AsInt16(), p2);
        var s3 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(sc, Q3KScaleShuffle(3)).AsInt16(), p3);
        return Avx2.Add(Avx2.Add(s0, s1), Avx2.Add(s2, s3));
    }

    /// <summary>ql·q8 − 4·(1−h)·q8 as i16 pairs (no saturation: |pair| ≤ 2·4·127).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Q3KGroup(Vector256<byte> ql, Vector256<byte> hbits,
        ref Vector256<byte> mbit, sbyte* q8)
    {
        var qh = Avx2.And(Avx2.CompareEqual(Avx2.And(hbits, mbit), Vector256<byte>.Zero), Vector256.Create((byte)4));
        mbit = Avx2.Add(mbit, mbit);
        var y = Vector256.LoadUnsafe(ref *q8);
        return Avx2.Subtract(Avx2.MultiplyAddAdjacent(ql, y), Avx2.MultiplyAddAdjacent(qh, y));
    }

    /// <summary>pshufb control picking i16 scale 2k into lanes 0-7 and 2k+1 into lanes 8-15.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> Q3KScaleShuffle(int k) => Vector256.Create(
        Vector128.Create((ushort)((4 * k) | ((4 * k + 1) << 8))).AsByte(),
        Vector128.Create((ushort)((4 * k + 2) | ((4 * k + 3) << 8))).AsByte());

    // ================================================================
    //  Q8_0 · Q8_K Dot Product  (one row, pre-quantized input)
    // ================================================================
    // Q8_0 is a 32-element / 34-byte block: [d:FP16 | qs:32×int8]. The
    // legacy DotQ8_0(float* input) path dequant-expands each block to 32
    // FP32 lanes and FMAs against the f32 input — that's 32 FP multiplies
    // and 4 widen-and-convert sequences per block (256 FP rounding events
    // per 256-element super-block).
    //
    // The Q8_K-input fusion keeps the inner dot entirely in int domain:
    //   - 32 i8·i8 products per sub-block via two VPMADDWD chains
    //     (16 i16 + 16 i16 → 8 i32 + 8 i32 → lane-add to 8 i32 partials)
    //   - one FP multiply per Q8_0 sub-block (d_w[sub] × 8-lane int partials)
    //   - one FP multiply per Q8_K super-block (d_y[b] × Σ_sub)
    // Eight Q8_0 weight blocks span one Q8_K super-block (8 × 32 = 256
    // elements), so we collapse 256 FP roundings to 9 (8 inner + 1 outer)
    // per super-block — same direction-of-improvement as DotQ6K_Q8K and
    // DotQ3K_Q8K. cols must be a multiple of 256 (every model dim in
    // the codebase already satisfies this).
    //
    // The Q8_K bsums region is intentionally unused: Q8_0 is signed-
    // symmetric with no -32 offset to amortise, so no `q8sclsub`
    // correction is needed (cf. DotQ6K/DotQ3K which both subtract a
    // bsums-based correction). The bsums bytes are dead weight in this
    // path — see briefing notes for rank-2 design.
    //
    // Dual-acc-chain VPMADDWD pattern: each Q8_0 sub-block reduces its
    // 32 i8·i8 products via two independent MultiplyAddAdjacent chains
    // (low 16 + high 16 of the sub-block), matching the throughput
    // template of DotQ6K_Q8K_Avx2 / DotQ3K_Q8K_Avx2.

    public static float DotQ8_0_Q8K(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 256;

        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ8_0_Q8K_Avx2(row, scratch, numBlocks);

        return DotQ8_0_Q8K_Scalar(row, scratch, numBlocks);
    }

    public static float DotQ8_0_Q8K(byte* row, float* input, int cols)
    {
        int scratchBytes = Q8KScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8K(input, cols, scratch);
        return DotQ8_0_Q8K(row, scratch, cols);
    }

    internal static float DotQ8_0_Q8K_Scalar(byte* row, byte* scratch, int numBlocks)
    {
        const int bytesPerBlock = 34;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 4);
        // bsums region after qsArr is unused for Q8_0 — see header.

        double acc = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            float dy = dArr[b];
            sbyte* q8 = qsArr + b * 256;
            byte* superBase = row + (long)b * 8 * bytesPerBlock;

            float subAcc = 0f;
            for (int sub = 0; sub < 8; sub++)
            {
                byte* block = superBase + sub * bytesPerBlock;
                float dw = HalfConv.ToFloat(block);
                sbyte* qw = (sbyte*)(block + 2);
                sbyte* qy = q8 + sub * 32;

                int intDot = 0;
                for (int i = 0; i < 32; i++)
                    intDot += qw[i] * qy[i];

                subAcc += dw * intDot;
            }

            acc += dy * subAcc;
        }
        return (float)acc;
    }

    private static float DotQ8_0_Q8K_Avx2(byte* row, byte* scratch, int numBlocks)
    {
        const int bytesPerBlock = 34;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 4);

        var acc = Vector256<float>.Zero;

        for (int b = 0; b < numBlocks; b++)
        {
            float dy = dArr[b];
            sbyte* q8 = qsArr + b * 256;
            byte* superBase = row + (long)b * 8 * bytesPerBlock;

            // 8 inner i32 dots → scale by d_w[sub] into subAccF; one outer
            // FMA by d_y[b] folds in the Q8_K super-block scale (see header).
            var subAccF = Vector256<float>.Zero;
            for (int sub = 0; sub < 8; sub++)
            {
                byte* block = superBase + sub * bytesPerBlock;
                float dw = HalfConv.ToFloat(block);
                sbyte* qw = (sbyte*)(block + 2);
                sbyte* qy = q8 + sub * 32;

                // 32 i8 → two halves of 16 i8 → widen to i16. AVX2 path:
                // SSE2 load 128b → ConvertToVector256Int16 sign-extends.
                var qw_lo128 = Sse2.LoadVector128((byte*)qw).AsSByte();           // lanes 0..15
                var qw_hi128 = Sse2.LoadVector128((byte*)(qw + 16)).AsSByte();    // lanes 16..31
                var qy_lo128 = Sse2.LoadVector128((byte*)qy).AsSByte();
                var qy_hi128 = Sse2.LoadVector128((byte*)(qy + 16)).AsSByte();

                var qw_lo = Avx2.ConvertToVector256Int16(qw_lo128);
                var qw_hi = Avx2.ConvertToVector256Int16(qw_hi128);
                var qy_lo = Avx2.ConvertToVector256Int16(qy_lo128);
                var qy_hi = Avx2.ConvertToVector256Int16(qy_hi128);

                // Two independent VPMADDWD chains: i16·i16 → i32 pair-sum.
                // |i16·i16| ≤ 127·127 = 16129; pair ≤ 32258, no saturation.
                var p_lo = Avx2.MultiplyAddAdjacent(qw_lo, qy_lo); // 8 i32
                var p_hi = Avx2.MultiplyAddAdjacent(qw_hi, qy_hi); // 8 i32
                var p_sum = Avx2.Add(p_lo, p_hi);                  // 8 i32 partials

                // Scale this sub-block's 8 i32 partials by d_w[sub] and
                // accumulate into the super-block FP accumulator.
                var pF = Avx.ConvertToVector256Single(p_sum);
                subAccF = Fma.MultiplyAdd(Vector256.Create(dw), pF, subAccF);
            }

            // Fold in the Q8_K super-block input scale d_y[b].
            acc = Fma.MultiplyAdd(Vector256.Create(dy), subAccF, acc);
        }
        return HSum256(acc);
    }

    // ================================================================
    //  Q8_KS — Q8_K with per-32-element sub-block scales (issue #107)
    // ================================================================
    // Same int8 qs as Q8_K, but eight FP scales per 256-element super-
    // block (one per 32-element sub-block) instead of a single per-256
    // scale. Each sub-block's iscale is computed from its own amax, so
    // sub-blocks of low dynamic range get higher resolution (qs fills
    // more of [-127, +127]).
    //
    // Motivation (validation log docs/q8k-validation-*.md): the Q8_K
    // per-256 scale loses precision on inputs with non-uniform magnitude
    // across the super-block (post-SiLU activations, attention outputs).
    // Per-kernel parity vs ggml matches at 1e-4 rel; the trunk drift
    // that flips occasional argmaxes lives entirely in the input
    // quantization step. Per-32 scales cut the quantization-noise
    // envelope ~4× on Carnice (validation envelope was ±13 pp with
    // plain Q8_K, drops to ±3 pp with Q8_KS). A per-16 variant matching
    // Q3_K's scale-lane granularity was tried; it shuffles FP rounding
    // noise to different prompts (mathreason and factual lose what
    // techexplain gains) and was not strictly better — see
    // bench-q8k-validation-per16.csv for the comparison. Per-32 is the
    // local optimum until a finer-grained approach (e.g. Q8_1 with
    // per-block min offset) is investigated.
    //
    // Scratch layout, one entry per 256-input-float super-block (nb = cols/256):
    //   [0 .. nb*32):                                float d[nb*8]    (per-32 scales)
    //   [nb*32 .. nb*32 + nb*256):                    sbyte qs[nb*256]
    //   [nb*32 + nb*256 .. nb*32 + nb*256 + nb*32):   short bsums[nb*16]  (per-16 sums, for Q3K -32 offset)
    //
    // Total: nb * 320 bytes (vs nb * 292 for Q8_K). The extra 28 B/sb
    // is comfortably under the routed-MoE expert-scratch budget.

    public static int Q8KSScratchBytes(int cols)
    {
        int nb = cols / 256;
        return nb * 32 + nb * 256 + nb * 32;
    }

    /// <summary>
    /// Quantize a row of float input to Q8_KS format (per-32-element
    /// sub-block scales). Each 32-element sub-block computes its own
    /// iscale = -127 / max_signed_amax_sub, single FP rounding per element.
    /// bsums[g] keeps the unscaled int-sum over each 16-element sub-group
    /// so the Q3_K -32 offset correction can fold across two adjacent
    /// sub-groups per sub-block.
    /// </summary>
    public static void QuantizeRowToQ8KS(float* input, int cols, byte* scratch)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 32);
        short* bsumsArr = (short*)(scratch + nb * 32 + nb * 256);

        for (int b = 0; b < nb; b++)
        {
            float* x = input + b * 256;
            sbyte* qs = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;
            float* d = dArr + b * 8;

            for (int sub = 0; sub < 8; sub++)
            {
                float* subX = x + sub * 32;
                sbyte* subQs = qs + sub * 32;
                float max = 0f, amax = 0f;
                for (int j = 0; j < 32; j++)
                {
                    float val = subX[j];
                    float ax = MathF.Abs(val);
                    if (ax > amax) { amax = ax; max = val; }
                }

                if (amax == 0f)
                {
                    d[sub] = 0f;
                    new Span<sbyte>(subQs, 32).Clear();
                }
                else
                {
                    float iscale = -127.0f / max;
                    for (int j = 0; j < 32; j++)
                    {
                        int v = (int)MathF.Round(iscale * subX[j], MidpointRounding.ToEven);
                        if (v > 127) v = 127;
                        subQs[j] = (sbyte)v;
                    }
                    d[sub] = 1.0f / iscale;
                }
            }

            for (int g = 0; g < 16; g++)
            {
                sbyte* gqs = qs + g * 16;
                int sum = (gqs[0] + gqs[1]) + (gqs[2] + gqs[3]) +
                          (gqs[4] + gqs[5]) + (gqs[6] + gqs[7]) +
                          (gqs[8] + gqs[9]) + (gqs[10] + gqs[11]) +
                          (gqs[12] + gqs[13]) + (gqs[14] + gqs[15]);
                bsums[g] = (short)sum;
            }
        }
    }

    // ================================================================
    //  Q3_K · Q8_KS Dot Product  (one row, per-32 prequantized input)
    // ================================================================
    // Same int-domain strategy as Q3K_Q8K but each 32-element sub-block
    // (= 2 Q3_K 16-element sub-groups) has its own FP scale d_y[sub] in
    // place of the single per-super-block d_y. Per-sub-block FMA pattern
    // is identical to DotQ8_0_Q8K (which already accumulates per-sub),
    // so the extra cost is 7 extra FP FMAs per super-block — invisible
    // against the inner u3·i8/i16·i16 work.

    public static float DotQ3K_Q8KS(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 256;

        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ3K_Q8KS_Avx2(row, scratch, numBlocks);

        return DotQ3K_Q8KS_Scalar(row, scratch, numBlocks);
    }

    public static float DotQ3K_Q8KS(byte* row, float* input, int cols)
    {
        int scratchBytes = Q8KSScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8KS(input, cols, scratch);
        return DotQ3K_Q8KS(row, scratch, cols);
    }

    internal static float DotQ3K_Q8KS_Scalar(byte* row, byte* scratch, int numBlocks)
    {
        const uint kmask1 = 0x03030303;
        const uint kmask2 = 0x0f0f0f0f;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 32);
        short* bsumsArr = (short*)(scratch + numBlocks * 32 + numBlocks * 256);

        float acc = 0f;
        Span<uint> aux = stackalloc uint[4];
        Span<sbyte> scales = stackalloc sbyte[16];

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dAll = HalfConv.ToFloat(x + 108);
            float* dSub = dArr + b * 8;

            aux[0] = *(uint*)(x + 96);
            aux[1] = *(uint*)(x + 100);
            uint tmp = *(uint*)(x + 104);
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            for (int i = 0; i < 4; i++)
            {
                scales[i * 4 + 0] = (sbyte)(byte)(aux[i] >> 0);
                scales[i * 4 + 1] = (sbyte)(byte)(aux[i] >> 8);
                scales[i * 4 + 2] = (sbyte)(byte)(aux[i] >> 16);
                scales[i * 4 + 3] = (sbyte)(byte)(aux[i] >> 24);
            }

            byte* qs = x + 32;
            byte* hm = x;
            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            int qOff = 0;
            int isIdx = 0;
            int qOut = 0;
            byte m = 1;
            for (int half = 0; half < 2; half++)
            {
                int shift = 0;
                for (int j = 0; j < 4; j++)
                {
                    int sub = half * 4 + j;
                    int sc0 = (int)scales[isIdx++] - 32;
                    int sub0 = 0;
                    for (int l = 0; l < 16; l++)
                    {
                        int qu = ((qs[qOff + l] >> shift) & 3) + ((hm[l] & m) != 0 ? 4 : 0);
                        sub0 += qu * q8[qOut + l];
                    }
                    int sc1 = (int)scales[isIdx++] - 32;
                    int sub1 = 0;
                    for (int l = 0; l < 16; l++)
                    {
                        int qu = ((qs[qOff + 16 + l] >> shift) & 3) + ((hm[16 + l] & m) != 0 ? 4 : 0);
                        sub1 += qu * q8[qOut + 16 + l];
                    }

                    int subInt = sc0 * sub0 + sc1 * sub1
                               - 4 * (sc0 * bsums[isIdx - 2] + sc1 * bsums[isIdx - 1]);
                    acc += (dAll * dSub[sub]) * subInt;

                    qOut += 32;
                    shift += 2;
                    m <<= 1;
                }
                qOff += 32;
            }
        }
        return acc;
    }

    /// <summary>The 16 6-bit Q3_K scales of block <paramref name="x"/> (ggml aux[] pattern), minus 32,
    /// stored to <paramref name="scales"/>. Same values as the scalar unpack.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q3KScalesMinus32(byte* x, sbyte* scales)
    {
        const uint kmask1 = 0x03030303;
        const uint kmask2 = 0x0f0f0f0f;
        uint a0 = *(uint*)(x + 96), a1 = *(uint*)(x + 100), a2 = *(uint*)(x + 104);
        (Vector128.Create(
            (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4),
            (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4),
            ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4),
            ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4)).AsSByte() - Vector128.Create((sbyte)32)).Store(scales);
    }

    private static float DotQ3K_Q8KS_Avx2(byte* row, byte* scratch, int numBlocks)
    {
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 32);
        short* bsumsArr = (short*)(scratch + numBlocks * 32 + numBlocks * 256);

        var m3 = Vector256.Create((byte)0x03);
        var acc = Vector256<float>.Zero;
        sbyte* scales = stackalloc sbyte[16];
        var four = Vector256.Create((byte)4);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dAll = HalfConv.ToFloat(x + 108);
            float* dSub = dArr + b * 8;

            Q3KScalesMinus32(x, scales);

            short* bsums = bsumsArr + b * 16;
            var hm_v = Vector256.LoadUnsafe(ref *(x + 0));
            var mbit = Vector256.Create((byte)1);
            sbyte* q8 = qsArr + b * 256;
            byte* qs = x + 32;

            for (int half = 0; half < 2; half++)
            {
                var qsCur = Vector256.LoadUnsafe(ref *(qs + half * 32));

                for (int j = 0; j < 4; j++)
                {
                    int sub = half * 4 + j;

                    // u3 = (qs >> 2j) & 3 | 4·hbit, from running state (no per-j switch on the shift).
                    var qlo = Avx2.And(qsCur, m3);
                    qsCur = Avx2.ShiftRightLogical(qsCur.AsInt16(), 2).AsByte();
                    var hbit = Avx2.And(Avx2.CompareEqual(Avx2.And(hm_v, mbit), mbit), four);
                    mbit = Avx2.Add(mbit, mbit);
                    var q3u = Avx2.Or(qlo, hbit);

                    var q8_v = Vector256.LoadUnsafe(ref *(q8 + half * 128 + j * 32)).AsSByte();
                    var p16 = Avx2.MultiplyAddAdjacent(q3u, q8_v);

                    int isc = half * 8 + 2 * j;
                    sbyte scA = scales[isc + 0];
                    sbyte scB = scales[isc + 1];
                    var sc16 = Vector256.Create(
                        Vector128.Create((short)scA),
                        Vector128.Create((short)scB));

                    var sub_i32 = Avx2.MultiplyAddAdjacent(sc16, p16);

                    // Per-sub-block offset correction folded into lane 0:
                    //   sub_corr = 4 * (scA * bsums[isc] + scB * bsums[isc+1])
                    int subCorr = ((int)scA * bsums[isc] + (int)scB * bsums[isc + 1]) << 2;
                    sub_i32 = sub_i32.WithElement(0, sub_i32.GetElement(0) - subCorr);

                    var sub_fp = Avx.ConvertToVector256Single(sub_i32);
                    float scaleSub = dAll * dSub[sub];
                    acc = Fma.MultiplyAdd(Vector256.Create(scaleSub), sub_fp, acc);
                }
            }
        }
        return HSum256(acc);
    }

    // ================================================================
    //  Q3_K · Q8_KS Dot Product — two-input dequant-once (issue #112)
    // ================================================================
    // Decodes the Q3_K weight row ONCE (the 3-bit unpack + 6-bit scale decode is
    // the expensive part) and dots it against two Q8_KS-prepacked inputs. Each
    // input's accumulation is byte-for-byte identical to <see cref="DotQ3K_Q8KS"/>
    // — same sub-block order, same int MAdd / offset-correction / FP FMA chain —
    // so it is bit-identical to two single dots. Used by the batched routed-MoE
    // path to amortize the unpack across token pairs routing to the same expert.
    public static void DotQ3K_Q8KS_2In(byte* row, byte* scratch1, byte* scratch2, int cols,
                                       out float sum1, out float sum2)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ3K_Q8KS_2In_Avx2(row, scratch1, scratch2, numBlocks, out sum1, out sum2);
            return;
        }
        sum1 = DotQ3K_Q8KS_Scalar(row, scratch1, numBlocks);
        sum2 = DotQ3K_Q8KS_Scalar(row, scratch2, numBlocks);
    }

    private static void DotQ3K_Q8KS_2In_Avx2(byte* row, byte* scratch1, byte* scratch2,
                                             int numBlocks, out float sum1, out float sum2)
    {
        float* dArr1 = (float*)scratch1;
        sbyte* qsArr1 = (sbyte*)(scratch1 + numBlocks * 32);
        short* bsumsArr1 = (short*)(scratch1 + numBlocks * 32 + numBlocks * 256);
        float* dArr2 = (float*)scratch2;
        sbyte* qsArr2 = (sbyte*)(scratch2 + numBlocks * 32);
        short* bsumsArr2 = (short*)(scratch2 + numBlocks * 32 + numBlocks * 256);

        var m3 = Vector256.Create((byte)0x03);
        var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero;
        sbyte* scales = stackalloc sbyte[16];
        var four = Vector256.Create((byte)4);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dAll = HalfConv.ToFloat(x + 108);
            float* dSub1 = dArr1 + b * 8;
            float* dSub2 = dArr2 + b * 8;

            // Scales decode (shared between both inputs).
            Q3KScalesMinus32(x, scales);

            short* bsums1 = bsumsArr1 + b * 16;
            short* bsums2 = bsumsArr2 + b * 16;
            var hm_v = Vector256.LoadUnsafe(ref *(x + 0));
            var mbit = Vector256.Create((byte)1);
            sbyte* q8a = qsArr1 + b * 256;
            sbyte* q8b = qsArr2 + b * 256;
            byte* qs = x + 32;

            for (int half = 0; half < 2; half++)
            {
                var qsCur = Vector256.LoadUnsafe(ref *(qs + half * 32));

                for (int j = 0; j < 4; j++)
                {
                    int sub = half * 4 + j;

                    // u3 = (qs >> 2j) & 3 | 4·hbit, from running state (no per-j switch on the shift).
                    var qlo = Avx2.And(qsCur, m3);
                    qsCur = Avx2.ShiftRightLogical(qsCur.AsInt16(), 2).AsByte();
                    var hbit = Avx2.And(Avx2.CompareEqual(Avx2.And(hm_v, mbit), mbit), four);
                    mbit = Avx2.Add(mbit, mbit);
                    var q3u = Avx2.Or(qlo, hbit);   // shared weight quants

                    int isc = half * 8 + 2 * j;
                    sbyte scA = scales[isc + 0];
                    sbyte scB = scales[isc + 1];
                    var sc16 = Vector256.Create(
                        Vector128.Create((short)scA),
                        Vector128.Create((short)scB));

                    // Input 1 — same accumulation as the single-input kernel.
                    {
                        var q8_v = Vector256.LoadUnsafe(ref *(q8a + half * 128 + j * 32)).AsSByte();
                        var p16 = Avx2.MultiplyAddAdjacent(q3u, q8_v);
                        var sub_i32 = Avx2.MultiplyAddAdjacent(sc16, p16);
                        int subCorr = ((int)scA * bsums1[isc] + (int)scB * bsums1[isc + 1]) << 2;
                        sub_i32 = sub_i32.WithElement(0, sub_i32.GetElement(0) - subCorr);
                        var sub_fp = Avx.ConvertToVector256Single(sub_i32);
                        float scaleSub = dAll * dSub1[sub];
                        acc1 = Fma.MultiplyAdd(Vector256.Create(scaleSub), sub_fp, acc1);
                    }
                    // Input 2 — reuses decoded q3u / sc16.
                    {
                        var q8_v = Vector256.LoadUnsafe(ref *(q8b + half * 128 + j * 32)).AsSByte();
                        var p16 = Avx2.MultiplyAddAdjacent(q3u, q8_v);
                        var sub_i32 = Avx2.MultiplyAddAdjacent(sc16, p16);
                        int subCorr = ((int)scA * bsums2[isc] + (int)scB * bsums2[isc + 1]) << 2;
                        sub_i32 = sub_i32.WithElement(0, sub_i32.GetElement(0) - subCorr);
                        var sub_fp = Avx.ConvertToVector256Single(sub_i32);
                        float scaleSub = dAll * dSub2[sub];
                        acc2 = Fma.MultiplyAdd(Vector256.Create(scaleSub), sub_fp, acc2);
                    }
                }
            }
        }
        sum1 = HSum256(acc1);
        sum2 = HSum256(acc2);
    }

    // ================================================================
    //  Q3_K · Q8_KS Dot Product — four-input dequant-once (issue #114)
    // ================================================================
    // Generalizes <see cref="DotQ3K_Q8KS_2In"/> to a register-tiled tile of FOUR
    // Q8_KS-prepacked inputs: the 3-bit unpack + 6-bit scale decode is done ONCE
    // per sub-block and reused across all four inputs, so the (dominant) weight
    // decode is amortized decode/4 instead of decode/2. Each input's accumulation
    // is byte-for-byte identical to <see cref="DotQ3K_Q8KS"/> — same sub-block
    // order, same int MAdd / offset-correction / FP FMA chain — so the result is
    // bit-identical to four single dots. Used by the batched routed-MoE path to
    // amortize the unpack across token quads routing to the same expert.
    public static void DotQ3K_Q8KS_4In(byte* row,
        byte* scratch0, byte* scratch1, byte* scratch2, byte* scratch3, int cols,
        out float sum0, out float sum1, out float sum2, out float sum3)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ3K_Q8KS_4In_Avx2(row, scratch0, scratch1, scratch2, scratch3, numBlocks,
                out sum0, out sum1, out sum2, out sum3);
            return;
        }
        sum0 = DotQ3K_Q8KS_Scalar(row, scratch0, numBlocks);
        sum1 = DotQ3K_Q8KS_Scalar(row, scratch1, numBlocks);
        sum2 = DotQ3K_Q8KS_Scalar(row, scratch2, numBlocks);
        sum3 = DotQ3K_Q8KS_Scalar(row, scratch3, numBlocks);
    }

    private static void DotQ3K_Q8KS_4In_Avx2(byte* row,
        byte* scratch0, byte* scratch1, byte* scratch2, byte* scratch3, int numBlocks,
        out float sum0, out float sum1, out float sum2, out float sum3)
    {
        float* dArr0 = (float*)scratch0;
        sbyte* qsArr0 = (sbyte*)(scratch0 + numBlocks * 32);
        short* bsumsArr0 = (short*)(scratch0 + numBlocks * 32 + numBlocks * 256);
        float* dArr1 = (float*)scratch1;
        sbyte* qsArr1 = (sbyte*)(scratch1 + numBlocks * 32);
        short* bsumsArr1 = (short*)(scratch1 + numBlocks * 32 + numBlocks * 256);
        float* dArr2 = (float*)scratch2;
        sbyte* qsArr2 = (sbyte*)(scratch2 + numBlocks * 32);
        short* bsumsArr2 = (short*)(scratch2 + numBlocks * 32 + numBlocks * 256);
        float* dArr3 = (float*)scratch3;
        sbyte* qsArr3 = (sbyte*)(scratch3 + numBlocks * 32);
        short* bsumsArr3 = (short*)(scratch3 + numBlocks * 32 + numBlocks * 256);

        var m3 = Vector256.Create((byte)0x03);
        var acc0 = Vector256<float>.Zero;
        var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero;
        var acc3 = Vector256<float>.Zero;
        sbyte* scales = stackalloc sbyte[16];
        var four = Vector256.Create((byte)4);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dAll = HalfConv.ToFloat(x + 108);
            float* dSub0 = dArr0 + b * 8;
            float* dSub1 = dArr1 + b * 8;
            float* dSub2 = dArr2 + b * 8;
            float* dSub3 = dArr3 + b * 8;

            // Scales decode (shared between all four inputs).
            Q3KScalesMinus32(x, scales);

            short* bsums0 = bsumsArr0 + b * 16;
            short* bsums1 = bsumsArr1 + b * 16;
            short* bsums2 = bsumsArr2 + b * 16;
            short* bsums3 = bsumsArr3 + b * 16;
            var hm_v = Vector256.LoadUnsafe(ref *(x + 0));
            var mbit = Vector256.Create((byte)1);
            sbyte* q8_0 = qsArr0 + b * 256;
            sbyte* q8_1 = qsArr1 + b * 256;
            sbyte* q8_2 = qsArr2 + b * 256;
            sbyte* q8_3 = qsArr3 + b * 256;
            byte* qs = x + 32;

            for (int half = 0; half < 2; half++)
            {
                var qsCur = Vector256.LoadUnsafe(ref *(qs + half * 32));

                for (int j = 0; j < 4; j++)
                {
                    int sub = half * 4 + j;

                    // u3 = (qs >> 2j) & 3 | 4·hbit, from running state (no per-j switch on the shift).
                    var qlo = Avx2.And(qsCur, m3);
                    qsCur = Avx2.ShiftRightLogical(qsCur.AsInt16(), 2).AsByte();
                    var hbit = Avx2.And(Avx2.CompareEqual(Avx2.And(hm_v, mbit), mbit), four);
                    mbit = Avx2.Add(mbit, mbit);
                    var q3u = Avx2.Or(qlo, hbit);   // shared weight quants

                    int isc = half * 8 + 2 * j;
                    sbyte scA = scales[isc + 0];
                    sbyte scB = scales[isc + 1];
                    var sc16 = Vector256.Create(
                        Vector128.Create((short)scA),
                        Vector128.Create((short)scB));

                    // Each input — same accumulation as the single-input kernel,
                    // reusing the decoded q3u / sc16.
                    {
                        var q8_v = Vector256.LoadUnsafe(ref *(q8_0 + half * 128 + j * 32)).AsSByte();
                        var p16 = Avx2.MultiplyAddAdjacent(q3u, q8_v);
                        var sub_i32 = Avx2.MultiplyAddAdjacent(sc16, p16);
                        int subCorr = ((int)scA * bsums0[isc] + (int)scB * bsums0[isc + 1]) << 2;
                        sub_i32 = sub_i32.WithElement(0, sub_i32.GetElement(0) - subCorr);
                        var sub_fp = Avx.ConvertToVector256Single(sub_i32);
                        float scaleSub = dAll * dSub0[sub];
                        acc0 = Fma.MultiplyAdd(Vector256.Create(scaleSub), sub_fp, acc0);
                    }
                    {
                        var q8_v = Vector256.LoadUnsafe(ref *(q8_1 + half * 128 + j * 32)).AsSByte();
                        var p16 = Avx2.MultiplyAddAdjacent(q3u, q8_v);
                        var sub_i32 = Avx2.MultiplyAddAdjacent(sc16, p16);
                        int subCorr = ((int)scA * bsums1[isc] + (int)scB * bsums1[isc + 1]) << 2;
                        sub_i32 = sub_i32.WithElement(0, sub_i32.GetElement(0) - subCorr);
                        var sub_fp = Avx.ConvertToVector256Single(sub_i32);
                        float scaleSub = dAll * dSub1[sub];
                        acc1 = Fma.MultiplyAdd(Vector256.Create(scaleSub), sub_fp, acc1);
                    }
                    {
                        var q8_v = Vector256.LoadUnsafe(ref *(q8_2 + half * 128 + j * 32)).AsSByte();
                        var p16 = Avx2.MultiplyAddAdjacent(q3u, q8_v);
                        var sub_i32 = Avx2.MultiplyAddAdjacent(sc16, p16);
                        int subCorr = ((int)scA * bsums2[isc] + (int)scB * bsums2[isc + 1]) << 2;
                        sub_i32 = sub_i32.WithElement(0, sub_i32.GetElement(0) - subCorr);
                        var sub_fp = Avx.ConvertToVector256Single(sub_i32);
                        float scaleSub = dAll * dSub2[sub];
                        acc2 = Fma.MultiplyAdd(Vector256.Create(scaleSub), sub_fp, acc2);
                    }
                    {
                        var q8_v = Vector256.LoadUnsafe(ref *(q8_3 + half * 128 + j * 32)).AsSByte();
                        var p16 = Avx2.MultiplyAddAdjacent(q3u, q8_v);
                        var sub_i32 = Avx2.MultiplyAddAdjacent(sc16, p16);
                        int subCorr = ((int)scA * bsums3[isc] + (int)scB * bsums3[isc + 1]) << 2;
                        sub_i32 = sub_i32.WithElement(0, sub_i32.GetElement(0) - subCorr);
                        var sub_fp = Avx.ConvertToVector256Single(sub_i32);
                        float scaleSub = dAll * dSub3[sub];
                        acc3 = Fma.MultiplyAdd(Vector256.Create(scaleSub), sub_fp, acc3);
                    }
                }
            }
        }
        sum0 = HSum256(acc0);
        sum1 = HSum256(acc1);
        sum2 = HSum256(acc2);
        sum3 = HSum256(acc3);
    }

    /// <summary>One Q8_KS input's contribution to a Q3_K sub-block, using the already-decoded
    /// weight trits (<paramref name="q3u"/>) and per-pair scales -- factored out of the 4-input
    /// kernel's inline blocks so the 8-input widening below doesn't duplicate this logic.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q3KAccumInput(sbyte* q8, int half, int j, Vector256<byte> q3u,
        Vector256<short> sc16, sbyte scA, sbyte scB, short* bsums, int isc,
        float dAll, float* dSub, int sub, ref Vector256<float> acc)
    {
        var q8_v = Vector256.LoadUnsafe(ref *(q8 + half * 128 + j * 32)).AsSByte();
        var p16 = Avx2.MultiplyAddAdjacent(q3u, q8_v);
        var sub_i32 = Avx2.MultiplyAddAdjacent(sc16, p16);
        int subCorr = ((int)scA * bsums[isc] + (int)scB * bsums[isc + 1]) << 2;
        sub_i32 = sub_i32.WithElement(0, sub_i32.GetElement(0) - subCorr);
        var sub_fp = Avx.ConvertToVector256Single(sub_i32);
        float scaleSub = dAll * dSub[sub];
        acc = Fma.MultiplyAdd(Vector256.Create(scaleSub), sub_fp, acc);
    }

    // ================================================================
    //  Q3_K · Q8_KS Fused eight-input dot — widens DotQ3K_Q8KS_4In to 8 inputs, matching
    //  DotQ4K_Q8KS_8In/DotQ6K_Q8K_8In's already-shipped widening pattern.
    // ================================================================

    public static void DotQ3K_Q8KS_8In(byte* row,
        byte* scratch0, byte* scratch1, byte* scratch2, byte* scratch3,
        byte* scratch4, byte* scratch5, byte* scratch6, byte* scratch7, int cols,
        out float sum0, out float sum1, out float sum2, out float sum3,
        out float sum4, out float sum5, out float sum6, out float sum7)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ3K_Q8KS_8In_Avx2(row, scratch0, scratch1, scratch2, scratch3,
                scratch4, scratch5, scratch6, scratch7, numBlocks,
                out sum0, out sum1, out sum2, out sum3, out sum4, out sum5, out sum6, out sum7);
            return;
        }
        sum0 = DotQ3K_Q8KS_Scalar(row, scratch0, numBlocks);
        sum1 = DotQ3K_Q8KS_Scalar(row, scratch1, numBlocks);
        sum2 = DotQ3K_Q8KS_Scalar(row, scratch2, numBlocks);
        sum3 = DotQ3K_Q8KS_Scalar(row, scratch3, numBlocks);
        sum4 = DotQ3K_Q8KS_Scalar(row, scratch4, numBlocks);
        sum5 = DotQ3K_Q8KS_Scalar(row, scratch5, numBlocks);
        sum6 = DotQ3K_Q8KS_Scalar(row, scratch6, numBlocks);
        sum7 = DotQ3K_Q8KS_Scalar(row, scratch7, numBlocks);
    }

    private static void DotQ3K_Q8KS_8In_Avx2(byte* row,
        byte* scratch0, byte* scratch1, byte* scratch2, byte* scratch3,
        byte* scratch4, byte* scratch5, byte* scratch6, byte* scratch7, int numBlocks,
        out float sum0, out float sum1, out float sum2, out float sum3,
        out float sum4, out float sum5, out float sum6, out float sum7)
    {
        float* dArr0 = (float*)scratch0; sbyte* qsArr0 = (sbyte*)(scratch0 + numBlocks * 32); short* bsumsArr0 = (short*)(scratch0 + numBlocks * 32 + numBlocks * 256);
        float* dArr1 = (float*)scratch1; sbyte* qsArr1 = (sbyte*)(scratch1 + numBlocks * 32); short* bsumsArr1 = (short*)(scratch1 + numBlocks * 32 + numBlocks * 256);
        float* dArr2 = (float*)scratch2; sbyte* qsArr2 = (sbyte*)(scratch2 + numBlocks * 32); short* bsumsArr2 = (short*)(scratch2 + numBlocks * 32 + numBlocks * 256);
        float* dArr3 = (float*)scratch3; sbyte* qsArr3 = (sbyte*)(scratch3 + numBlocks * 32); short* bsumsArr3 = (short*)(scratch3 + numBlocks * 32 + numBlocks * 256);
        float* dArr4 = (float*)scratch4; sbyte* qsArr4 = (sbyte*)(scratch4 + numBlocks * 32); short* bsumsArr4 = (short*)(scratch4 + numBlocks * 32 + numBlocks * 256);
        float* dArr5 = (float*)scratch5; sbyte* qsArr5 = (sbyte*)(scratch5 + numBlocks * 32); short* bsumsArr5 = (short*)(scratch5 + numBlocks * 32 + numBlocks * 256);
        float* dArr6 = (float*)scratch6; sbyte* qsArr6 = (sbyte*)(scratch6 + numBlocks * 32); short* bsumsArr6 = (short*)(scratch6 + numBlocks * 32 + numBlocks * 256);
        float* dArr7 = (float*)scratch7; sbyte* qsArr7 = (sbyte*)(scratch7 + numBlocks * 32); short* bsumsArr7 = (short*)(scratch7 + numBlocks * 32 + numBlocks * 256);

        var m3 = Vector256.Create((byte)0x03);
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero; var acc3 = Vector256<float>.Zero;
        var acc4 = Vector256<float>.Zero; var acc5 = Vector256<float>.Zero;
        var acc6 = Vector256<float>.Zero; var acc7 = Vector256<float>.Zero;
        sbyte* scales = stackalloc sbyte[16];
        var four = Vector256.Create((byte)4);

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 110;
            float dAll = HalfConv.ToFloat(x + 108);
            float* dSub0 = dArr0 + b * 8; float* dSub1 = dArr1 + b * 8;
            float* dSub2 = dArr2 + b * 8; float* dSub3 = dArr3 + b * 8;
            float* dSub4 = dArr4 + b * 8; float* dSub5 = dArr5 + b * 8;
            float* dSub6 = dArr6 + b * 8; float* dSub7 = dArr7 + b * 8;

            // Scales decode (shared between all eight inputs).
            Q3KScalesMinus32(x, scales);

            short* bsums0 = bsumsArr0 + b * 16; short* bsums1 = bsumsArr1 + b * 16;
            short* bsums2 = bsumsArr2 + b * 16; short* bsums3 = bsumsArr3 + b * 16;
            short* bsums4 = bsumsArr4 + b * 16; short* bsums5 = bsumsArr5 + b * 16;
            short* bsums6 = bsumsArr6 + b * 16; short* bsums7 = bsumsArr7 + b * 16;
            var hm_v = Vector256.LoadUnsafe(ref *(x + 0));
            var mbit = Vector256.Create((byte)1);
            sbyte* q8_0 = qsArr0 + b * 256; sbyte* q8_1 = qsArr1 + b * 256;
            sbyte* q8_2 = qsArr2 + b * 256; sbyte* q8_3 = qsArr3 + b * 256;
            sbyte* q8_4 = qsArr4 + b * 256; sbyte* q8_5 = qsArr5 + b * 256;
            sbyte* q8_6 = qsArr6 + b * 256; sbyte* q8_7 = qsArr7 + b * 256;
            byte* qs = x + 32;

            for (int half = 0; half < 2; half++)
            {
                var qsCur = Vector256.LoadUnsafe(ref *(qs + half * 32));

                for (int j = 0; j < 4; j++)
                {
                    int sub = half * 4 + j;

                    // u3 = (qs >> 2j) & 3 | 4·hbit, from running state (no per-j switch on the shift).
                    var qlo = Avx2.And(qsCur, m3);
                    qsCur = Avx2.ShiftRightLogical(qsCur.AsInt16(), 2).AsByte();
                    var hbit = Avx2.And(Avx2.CompareEqual(Avx2.And(hm_v, mbit), mbit), four);
                    mbit = Avx2.Add(mbit, mbit);
                    var q3u = Avx2.Or(qlo, hbit);   // shared weight quants

                    int isc = half * 8 + 2 * j;
                    sbyte scA = scales[isc + 0];
                    sbyte scB = scales[isc + 1];
                    var sc16 = Vector256.Create(
                        Vector128.Create((short)scA),
                        Vector128.Create((short)scB));

                    Q3KAccumInput(q8_0, half, j, q3u, sc16, scA, scB, bsums0, isc, dAll, dSub0, sub, ref acc0);
                    Q3KAccumInput(q8_1, half, j, q3u, sc16, scA, scB, bsums1, isc, dAll, dSub1, sub, ref acc1);
                    Q3KAccumInput(q8_2, half, j, q3u, sc16, scA, scB, bsums2, isc, dAll, dSub2, sub, ref acc2);
                    Q3KAccumInput(q8_3, half, j, q3u, sc16, scA, scB, bsums3, isc, dAll, dSub3, sub, ref acc3);
                    Q3KAccumInput(q8_4, half, j, q3u, sc16, scA, scB, bsums4, isc, dAll, dSub4, sub, ref acc4);
                    Q3KAccumInput(q8_5, half, j, q3u, sc16, scA, scB, bsums5, isc, dAll, dSub5, sub, ref acc5);
                    Q3KAccumInput(q8_6, half, j, q3u, sc16, scA, scB, bsums6, isc, dAll, dSub6, sub, ref acc6);
                    Q3KAccumInput(q8_7, half, j, q3u, sc16, scA, scB, bsums7, isc, dAll, dSub7, sub, ref acc7);
                }
            }
        }
        sum0 = HSum256(acc0); sum1 = HSum256(acc1); sum2 = HSum256(acc2); sum3 = HSum256(acc3);
        sum4 = HSum256(acc4); sum5 = HSum256(acc5); sum6 = HSum256(acc6); sum7 = HSum256(acc7);
    }

    // ================================================================
    //  Q8_0 · Q8_KS Dot Product  (one row, per-32 prequantized input)
    // ================================================================
    // Q8_0 block (32 elements / 34 bytes) naturally pairs 1:1 with one
    // Q8_KS sub-block. Per-sub-block dot is qw·qy summed in i32, scaled
    // by d_w[sub] × d_y[sub], accumulated across 8 sub-blocks per super-
    // block. The per-32 d_y dramatically reduces the FP-vs-quantized
    // envelope vs Q8_0_Q8K's per-256 d_y for activations with non-
    // uniform magnitude.

    public static float DotQ8_0_Q8KS(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 256;

        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ8_0_Q8KS_Avx2(row, scratch, numBlocks);

        return DotQ8_0_Q8KS_Scalar(row, scratch, numBlocks);
    }

    public static float DotQ8_0_Q8KS(byte* row, float* input, int cols)
    {
        int scratchBytes = Q8KSScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8KS(input, cols, scratch);
        return DotQ8_0_Q8KS(row, scratch, cols);
    }

    internal static float DotQ8_0_Q8KS_Scalar(byte* row, byte* scratch, int numBlocks)
    {
        const int bytesPerBlock = 34;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 32);

        double acc = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            float* dSub = dArr + b * 8;
            sbyte* q8 = qsArr + b * 256;
            byte* superBase = row + (long)b * 8 * bytesPerBlock;

            for (int sub = 0; sub < 8; sub++)
            {
                byte* block = superBase + sub * bytesPerBlock;
                float dw = HalfConv.ToFloat(block);
                sbyte* qw = (sbyte*)(block + 2);
                sbyte* qy = q8 + sub * 32;

                int intDot = 0;
                for (int i = 0; i < 32; i++)
                    intDot += qw[i] * qy[i];

                acc += (dw * dSub[sub]) * intDot;
            }
        }
        return (float)acc;
    }

    private static float DotQ8_0_Q8KS_Avx2(byte* row, byte* scratch, int numBlocks)
    {
        const int bytesPerBlock = 34;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 32);

        var acc = Vector256<float>.Zero;

        for (int b = 0; b < numBlocks; b++)
        {
            float* dSub = dArr + b * 8;
            sbyte* q8 = qsArr + b * 256;
            byte* superBase = row + (long)b * 8 * bytesPerBlock;

            for (int sub = 0; sub < 8; sub++)
            {
                byte* block = superBase + sub * bytesPerBlock;
                float dw = HalfConv.ToFloat(block);
                sbyte* qw = (sbyte*)(block + 2);
                sbyte* qy = q8 + sub * 32;

                var qw_lo128 = Sse2.LoadVector128((byte*)qw).AsSByte();
                var qw_hi128 = Sse2.LoadVector128((byte*)(qw + 16)).AsSByte();
                var qy_lo128 = Sse2.LoadVector128((byte*)qy).AsSByte();
                var qy_hi128 = Sse2.LoadVector128((byte*)(qy + 16)).AsSByte();

                var qw_lo = Avx2.ConvertToVector256Int16(qw_lo128);
                var qw_hi = Avx2.ConvertToVector256Int16(qw_hi128);
                var qy_lo = Avx2.ConvertToVector256Int16(qy_lo128);
                var qy_hi = Avx2.ConvertToVector256Int16(qy_hi128);

                var p_lo = Avx2.MultiplyAddAdjacent(qw_lo, qy_lo);
                var p_hi = Avx2.MultiplyAddAdjacent(qw_hi, qy_hi);
                var p_sum = Avx2.Add(p_lo, p_hi);

                var pF = Avx.ConvertToVector256Single(p_sum);
                float scaleSub = dw * dSub[sub];
                acc = Fma.MultiplyAdd(Vector256.Create(scaleSub), pF, acc);
            }
        }
        return HSum256(acc);
    }

    // ================================================================
    //  Q4_K · Q8_KS Dot Product  (one row, per-32 prequantized input)
    // ================================================================
    // Q4_K super-block = 256 elements / 144 bytes. Each 32-element
    // sub-block (8 per super-block) has its own 6-bit scale `sc` and
    // 6-bit min `m` (decoded by GetScaleMinK4) plus the per-super-block
    // FP `d` / `dmin`. The 4-bit weight nibble is UNSIGNED [0,15], so the
    // inner Σ nibble·q8 is the same u8·s8 (vpmaddubsw) pattern as the
    // Q3_K kernel — but the offset correction is `-dmin·m·Σq8` (a true
    // per-sub-block min, NOT Q3_K's constant -4). The per-32 activation
    // scale `dSub[sub]` folds into the per-sub-block FP FMA, so the dot
    // is dw-quantized in the int domain and FP-scaled per sub-block:
    //   acc += dSub·( d·sc·Σ(nibble·q8) − dmin·m·Σq8 ).
    // This replaces the slow f32-dequant fallback (DotQ4K) for routed
    // Q4_K MoE experts on the int8 path (Carnice: 9/41 expert layers).

    public static float DotQ4K_Q8KS(byte* row, byte* scratch, int cols)
    {
        int numBlocks = cols / 256;

        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ4K_Q8KS_Avx2(row, scratch, numBlocks);

        return DotQ4K_Q8KS_Scalar(row, scratch, numBlocks);
    }

    public static float DotQ4K_Q8KS(byte* row, float* input, int cols)
    {
        int scratchBytes = Q8KSScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        QuantizeRowToQ8KS(input, cols, scratch);
        return DotQ4K_Q8KS(row, scratch, cols);
    }

    internal static float DotQ4K_Q8KS_Scalar(byte* row, byte* scratch, int numBlocks)
    {
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 32);
        short* bsumsArr = (short*)(scratch + numBlocks * 32 + numBlocks * 256);

        float acc = 0f;
        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 144;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qs = x + 16;

            float* dSub = dArr + b * 8;
            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(2 * chunk, sc, out byte sc1, out byte m1);     // s0 (low nibbles)
                GetScaleMinK4(2 * chunk + 1, sc, out byte sc2, out byte m2); // s1 (high nibbles)

                // Sub-block s0 (32 elems at chunk*64).
                int sub0 = 0;
                int eo0 = chunk * 64;
                for (int l = 0; l < 32; l++)
                    sub0 += (qs[chunk * 32 + l] & 0x0F) * (int)q8[eo0 + l];
                int s0 = 2 * chunk;
                int bsum0 = (int)bsums[2 * s0] + (int)bsums[2 * s0 + 1];
                acc += dSub[s0] * (d * sc1 * sub0 - dmin * m1 * bsum0);

                // Sub-block s1 (32 elems at chunk*64+32).
                int sub1 = 0;
                int eo1 = chunk * 64 + 32;
                for (int l = 0; l < 32; l++)
                    sub1 += (qs[chunk * 32 + l] >> 4) * (int)q8[eo1 + l];
                int s1 = 2 * chunk + 1;
                int bsum1 = (int)bsums[2 * s1] + (int)bsums[2 * s1 + 1];
                acc += dSub[s1] * (d * sc2 * sub1 - dmin * m2 * bsum1);
            }
        }
        return acc;
    }

    private static float DotQ4K_Q8KS_Avx2(byte* row, byte* scratch, int numBlocks)
    {
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 32);
        short* bsumsArr = (short*)(scratch + numBlocks * 32 + numBlocks * 256);

        var m0F = Vector256.Create((byte)0x0F);
        var one16 = Vector256.Create((short)1);
        // Vector accumulator + scalar min term, in the order of AddQ4KSubBlock, so this single-input
        // kernel stays BIT-IDENTICAL to the _4In/_8In batched kernels — that equality is the
        // contract MatMulBatchedQ8EquivalenceTests pins, and it is worth more than the few lines
        // saved by leaving this one scalar. It is also the same latency win: no per-sub-block
        // horizontal reduction.
        var facc = Vector256<float>.Zero;
        float minAcc = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 144;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qs = x + 16;

            float* dSub = dArr + b * 8;
            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            minAcc += MinCorrectionQ4K(bsums, dSub, LoadQ4KMins(sc), dmin, one16);

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(2 * chunk, sc, out byte sc1, out _);     // s0 (low nibbles)
                GetScaleMinK4(2 * chunk + 1, sc, out byte sc2, out _); // s1 (high nibbles)

                // 32 packed nibble-bytes for this chunk → low/high nibble halves.
                var qbytes = Vector256.LoadUnsafe(ref *(qs + chunk * 32));
                var lo = Avx2.And(qbytes, m0F);
                var hi = Avx2.And(Avx2.ShiftRightLogical(qbytes.AsInt16(), 4).AsByte(), m0F);

                int s0 = 2 * chunk;
                int s1 = 2 * chunk + 1;

                // Sub-block s0 (low nibbles · q8 at chunk*64).
                {
                    var q8_v = Vector256.LoadUnsafe(ref *(q8 + chunk * 64)).AsSByte();
                    var p16 = Avx2.MultiplyAddAdjacent(lo, q8_v);                 // u8·s8 → i16 pairs
                    var i32 = Avx2.MultiplyAddAdjacent(p16, one16);
                    facc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i32),
                                           Vector256.Create(dSub[s0] * (d * sc1)), facc);
                }
                // Sub-block s1 (high nibbles · q8 at chunk*64+32).
                {
                    var q8_v = Vector256.LoadUnsafe(ref *(q8 + chunk * 64 + 32)).AsSByte();
                    var p16 = Avx2.MultiplyAddAdjacent(hi, q8_v);
                    var i32 = Avx2.MultiplyAddAdjacent(p16, one16);
                    facc = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i32),
                                           Vector256.Create(dSub[s1] * (d * sc2)), facc);
                }
            }
        }
        return Vector256.Sum(facc) - minAcc;
    }

    // ================================================================
    //  Q4_K · Q8_KS Dot Product — two-row, one shared input (#SmolLM2-decode)
    // ================================================================
    // Loads the Q8_KS activation scratch ONCE per chunk and dots it against
    // TWO independent Q4_K weight rows, halving activation memory traffic
    // compared to two sequential DotQ4K_Q8KS calls.  Each row's accumulation
    // is bit-identical to a standalone DotQ4K_Q8KS call (same sub-block order,
    // same int MAdd / min-correction / FP FMA chain), so this is safe to use
    // alongside the single-row fast path in the same dispatcher.
    /// <summary>
    /// Dots two adjacent Q4_K weight rows against a single pre-quantised Q8KS
    /// activation scratch.  Accumulation is bit-identical to two separate
    /// <see cref="DotQ4K_Q8KS(byte*,byte*,int)"/> calls.
    /// </summary>
    public static void DotQ4K_Q8KS_2Row(byte* row0, byte* row1, byte* scratch, int cols,
                                        out float sum0, out float sum1)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ4K_Q8KS_2Row_Avx2(row0, row1, scratch, numBlocks, out sum0, out sum1);
            return;
        }
        sum0 = DotQ4K_Q8KS_Scalar(row0, scratch, numBlocks);
        sum1 = DotQ4K_Q8KS_Scalar(row1, scratch, numBlocks);
    }

    private static void DotQ4K_Q8KS_2Row_Avx2(byte* row0, byte* row1, byte* scratch,
                                               int numBlocks, out float sum0, out float sum1)
    {
        // Q8KS scratch layout: [numBlocks*8 floats dSub][numBlocks*256 sbytes q8][numBlocks*16 shorts bsums]
        float* dArr   = (float*)scratch;
        sbyte* qsArr  = (sbyte*)(scratch + numBlocks * 32);
        short* bsums  = (short*)(scratch + numBlocks * 32 + numBlocks * 256);

        var m0F   = Vector256.Create((byte)0x0F);
        var one16 = Vector256.Create((short)1);
        var facc0 = Vector256<float>.Zero; float min0 = 0f;
        var facc1 = Vector256<float>.Zero; float min1 = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            // ---- row 0 weight metadata ----
            byte* x0  = row0 + b * 144;
            float d0  = HalfConv.ToFloat(x0);
            float dm0 = HalfConv.ToFloat(x0 + 2);
            byte* sc0 = x0 + 4;
            byte* qs0 = x0 + 16;

            // ---- row 1 weight metadata ----
            byte* x1  = row1 + b * 144;
            float d1  = HalfConv.ToFloat(x1);
            float dm1 = HalfConv.ToFloat(x1 + 2);
            byte* sc1 = x1 + 4;
            byte* qs1 = x1 + 16;

            // ---- shared activation data ----
            float* dSub  = dArr  + b * 8;
            sbyte* q8    = qsArr + b * 256;
            short* bsumsB = bsums + b * 16;

            // Per super-block, not per sub-block: unpack all eight scales/mins at once (ggml's kmask trick) and form the
            // eight sub-block factors dSub[k] * (d * sc[k]) as one vector. Same per-lane float operations as the scalar
            // form, so each row stays bit-identical to DotQ4K_Q8KS and the _4In/_8In kernels.
            var dSubV = Vector256.LoadUnsafe(ref *dSub);
            LoadQ4KScalesMins(sc0, out var scF0, out var minF0);
            LoadQ4KScalesMins(sc1, out var scF1, out var minF1);
            var f0 = Avx.Multiply(dSubV, Avx.Multiply(Vector256.Create(d0), scF0));
            var f1 = Avx.Multiply(dSubV, Avx.Multiply(Vector256.Create(d1), scF1));

            // min-correction terms use each row's own d/dmin but the shared bsums/dSub
            min0 += MinCorrectionQ4K(bsumsB, dSub, minF0, dm0, one16);
            min1 += MinCorrectionQ4K(bsumsB, dSub, minF1, dm1, one16);

            for (int chunk = 0; chunk < 4; chunk++)
            {
                // Q8KS activation vectors — loaded ONCE, shared by both rows.
                var qlo_act = Vector256.LoadUnsafe(ref *(q8 + chunk * 64)).AsSByte();
                var qhi_act = Vector256.LoadUnsafe(ref *(q8 + chunk * 64 + 32)).AsSByte();
                var kLo = Vector256.Create(2 * chunk);
                var kHi = Vector256.Create(2 * chunk + 1);

                var qb0 = Vector256.LoadUnsafe(ref *(qs0 + chunk * 32));
                var i0lo = DotU8I8ToI32(Avx2.And(qb0, m0F), qlo_act, one16);
                var i0hi = DotU8I8ToI32(Avx2.And(Avx2.ShiftRightLogical(qb0.AsInt16(), 4).AsByte(), m0F), qhi_act, one16);
                facc0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i0lo), Avx2.PermuteVar8x32(f0, kLo), facc0);
                facc0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i0hi), Avx2.PermuteVar8x32(f0, kHi), facc0);

                var qb1 = Vector256.LoadUnsafe(ref *(qs1 + chunk * 32));
                var i1lo = DotU8I8ToI32(Avx2.And(qb1, m0F), qlo_act, one16);
                var i1hi = DotU8I8ToI32(Avx2.And(Avx2.ShiftRightLogical(qb1.AsInt16(), 4).AsByte(), m0F), qhi_act, one16);
                facc1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i1lo), Avx2.PermuteVar8x32(f1, kLo), facc1);
                facc1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i1hi), Avx2.PermuteVar8x32(f1, kHi), facc1);
            }
        }
        sum0 = Vector256.Sum(facc0) - min0;
        sum1 = Vector256.Sum(facc1) - min1;
    }


    // ================================================================
    // Decodes the Q4_K weight row ONCE (the nibble unpack + 6-bit scale/min
    // decode) and dots it against 2/4 Q8_KS-prepacked inputs. Each input's
    // accumulation is byte-for-byte identical to <see cref="DotQ4K_Q8KS"/> —
    // same sub-block order, same int MAdd / min-correction / FP FMA chain —
    // so it is bit-identical to N single dots. Used by the batched routed-MoE
    // path to amortize the unpack across tokens routing to the same expert.
    public static void DotQ4K_Q8KS_2In(byte* row, byte* scratch1, byte* scratch2, int cols,
                                       out float sum1, out float sum2)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ4K_Q8KS_2In_Avx2(row, scratch1, scratch2, numBlocks, out sum1, out sum2);
            return;
        }
        sum1 = DotQ4K_Q8KS_Scalar(row, scratch1, numBlocks);
        sum2 = DotQ4K_Q8KS_Scalar(row, scratch2, numBlocks);
    }

    private static void DotQ4K_Q8KS_2In_Avx2(byte* row, byte* scratch1, byte* scratch2,
                                             int numBlocks, out float sum1, out float sum2)
    {
        float* dArr1 = (float*)scratch1;
        sbyte* qsArr1 = (sbyte*)(scratch1 + numBlocks * 32);
        short* bsumsArr1 = (short*)(scratch1 + numBlocks * 32 + numBlocks * 256);
        float* dArr2 = (float*)scratch2;
        sbyte* qsArr2 = (sbyte*)(scratch2 + numBlocks * 32);
        short* bsumsArr2 = (short*)(scratch2 + numBlocks * 32 + numBlocks * 256);

        var m0F = Vector256.Create((byte)0x0F);
        var one16 = Vector256.Create((short)1);
        // Vector accumulators, matching DotQ4K_Q8KS_Avx2 term-for-term (see AddQ4KSubBlock).
        var facc1 = Vector256<float>.Zero; float min1 = 0f;
        var facc2 = Vector256<float>.Zero; float min2 = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* x = row + b * 144;
            float d = HalfConv.ToFloat(x);
            float dmin = HalfConv.ToFloat(x + 2);
            byte* sc = x + 4;
            byte* qs = x + 16;

            float* dSub1 = dArr1 + b * 8;
            sbyte* q8a = qsArr1 + b * 256;
            short* bsums1 = bsumsArr1 + b * 16;
            float* dSub2 = dArr2 + b * 8;
            sbyte* q8b = qsArr2 + b * 256;
            short* bsums2 = bsumsArr2 + b * 16;

            var mins = LoadQ4KMins(sc);
            min1 += MinCorrectionQ4K(bsums1, dSub1, mins, dmin, one16);
            min2 += MinCorrectionQ4K(bsums2, dSub2, mins, dmin, one16);

            for (int chunk = 0; chunk < 4; chunk++)
            {
                GetScaleMinK4(2 * chunk, sc, out byte sc1, out _);
                GetScaleMinK4(2 * chunk + 1, sc, out byte sc2, out _);

                var qbytes = Vector256.LoadUnsafe(ref *(qs + chunk * 32));   // shared weight nibbles
                var lo = Avx2.And(qbytes, m0F);
                var hi = Avx2.And(Avx2.ShiftRightLogical(qbytes.AsInt16(), 4).AsByte(), m0F);

                int s0 = 2 * chunk;
                int s1 = 2 * chunk + 1;
                float dsc1 = d * sc1;
                float dsc2 = d * sc2;

                // Input 1.
                {
                    var qlo = Vector256.LoadUnsafe(ref *(q8a + chunk * 64)).AsSByte();
                    var qhi = Vector256.LoadUnsafe(ref *(q8a + chunk * 64 + 32)).AsSByte();
                    var i0 = DotU8I8ToI32(lo, qlo, one16);
                    var i1 = DotU8I8ToI32(hi, qhi, one16);
                    facc1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i0), Vector256.Create(dSub1[s0] * dsc1), facc1);
                    facc1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i1), Vector256.Create(dSub1[s1] * dsc2), facc1);
                }
                // Input 2 — reuses decoded lo/hi.
                {
                    var qlo = Vector256.LoadUnsafe(ref *(q8b + chunk * 64)).AsSByte();
                    var qhi = Vector256.LoadUnsafe(ref *(q8b + chunk * 64 + 32)).AsSByte();
                    var i0 = DotU8I8ToI32(lo, qlo, one16);
                    var i1 = DotU8I8ToI32(hi, qhi, one16);
                    facc2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i0), Vector256.Create(dSub2[s0] * dsc1), facc2);
                    facc2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i1), Vector256.Create(dSub2[s1] * dsc2), facc2);
                }
            }
        }
        sum1 = Vector256.Sum(facc1) - min1;
        sum2 = Vector256.Sum(facc2) - min2;
    }

    public static void DotQ4K_Q8KS_4In(byte* row,
        byte* scratch0, byte* scratch1, byte* scratch2, byte* scratch3, int cols,
        out float sum0, out float sum1, out float sum2, out float sum3)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ4K_Q8KS_4In_Avx2(row, scratch0, scratch1, scratch2, scratch3, numBlocks,
                out sum0, out sum1, out sum2, out sum3);
            return;
        }
        sum0 = DotQ4K_Q8KS_Scalar(row, scratch0, numBlocks);
        sum1 = DotQ4K_Q8KS_Scalar(row, scratch1, numBlocks);
        sum2 = DotQ4K_Q8KS_Scalar(row, scratch2, numBlocks);
        sum3 = DotQ4K_Q8KS_Scalar(row, scratch3, numBlocks);
    }

    /// <summary>
    /// One Q4_K row against four inputs. All eight sub-block scales are multiplied at once, the four closing sums share their additions,
    /// and the inputs are addressed from one offset, so nothing of the inner loop is spilled to the stack (2026-12-22: 31 -> 50 GMAC/s on
    /// one Zen 3 core against the eight-input form it replaced). Every operation keeps the order of <see cref="DotQ4K_Q8KS"/>: same bits.
    /// </summary>
    private static void DotQ4K_Q8KS_4In_Avx2(byte* row,
        byte* s0, byte* s1, byte* s2, byte* s3, int numBlocks,
        out float sum0, out float sum1, out float sum2, out float sum3)
    {
        var one = Vector256.Create((short)1);
        var low = Vector256.Create((byte)0x0F);
        var f0 = Vector256<float>.Zero; var f1 = f0; var f2 = f0; var f3 = f0;
        var min = Vector128<float>.Zero;
        float* scale = stackalloc float[32]; // [input][sub-block]
        nint d = 0, q = (nint)numBlocks * 32, sums = (nint)numBlocks * 288; // byte offsets of the scratch's three parts
        for (int b = 0; b < numBlocks; b++, row += 144, d += 32, sums += 32)
        {
            LoadQ4KScalesMins(row + 4, out var weightScales, out var mins);
            var two = HalfConv.TwoToFloats(row); // the scale of the scales, the scale of the minimums
            weightScales *= Avx2.BroadcastScalarToVector256(two);
            var d0 = Avx.LoadVector256((float*)(s0 + d)); var d1 = Avx.LoadVector256((float*)(s1 + d));
            var d2 = Avx.LoadVector256((float*)(s2 + d)); var d3 = Avx.LoadVector256((float*)(s3 + d));
            min += Avx.Permute(two, 0b01_01_01_01) * Sum4(
                d0 * mins * Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx.LoadVector256((short*)(s0 + sums)), one)),
                d1 * mins * Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx.LoadVector256((short*)(s1 + sums)), one)),
                d2 * mins * Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx.LoadVector256((short*)(s2 + sums)), one)),
                d3 * mins * Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx.LoadVector256((short*)(s3 + sums)), one)));
            Avx.Store(scale, d0 * weightScales); Avx.Store(scale + 8, d1 * weightScales);
            Avx.Store(scale + 16, d2 * weightScales); Avx.Store(scale + 24, d3 * weightScales);

            byte* nibbles = row + 16;
            float* e = scale;
            for (int chunk = 0; chunk < 4; chunk++, nibbles += 32, q += 64, e += 2)
            {
                var both = Avx.LoadVector256(nibbles);
                var lo = Avx2.And(both, low);
                var hi = Avx2.And(Avx2.ShiftRightLogical(both.AsUInt16(), 4).AsByte(), low);
                f0 = AddQ4KSubBlock(f0, lo, s0 + q, e, one);
                f1 = AddQ4KSubBlock(f1, lo, s1 + q, e + 8, one);
                f2 = AddQ4KSubBlock(f2, lo, s2 + q, e + 16, one);
                f3 = AddQ4KSubBlock(f3, lo, s3 + q, e + 24, one);
                f0 = AddQ4KSubBlock(f0, hi, s0 + q + 32, e + 1, one);
                f1 = AddQ4KSubBlock(f1, hi, s1 + q + 32, e + 9, one);
                f2 = AddQ4KSubBlock(f2, hi, s2 + q + 32, e + 17, one);
                f3 = AddQ4KSubBlock(f3, hi, s3 + q + 32, e + 25, one);
            }
        }
        var sum = Sum4(f0, f1, f2, f3) - min;
        sum0 = sum.GetElement(0); sum1 = sum.GetElement(1); sum2 = sum.GetElement(2); sum3 = sum.GetElement(3);
    }

    /// <summary>
    /// Adds one sub-block of one input. The float multiplication per sub-block cannot be folded into the integers as in llama.cpp's
    /// <c>ggml_gemm_q4_K_8x8_q8_K</c>: Q8_K has one input scale per 256 values, Q8_KS has eight.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> AddQ4KSubBlock(Vector256<float> acc, Vector256<byte> weights, byte* input, float* scale, Vector256<short> one)
        => Fma.MultiplyAdd(Avx.ConvertToVector256Single(DotU8I8ToI32(weights, Avx.LoadVector256((sbyte*)input), one)),
            Avx.BroadcastScalarToVector256(scale), acc);

    /// <summary><c>Vector256.Sum</c> of four vectors at once, adding each vector's lanes in the same order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Sum4(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        var pairs = Avx.HorizontalAdd(Avx.HorizontalAdd(a, b), Avx.HorizontalAdd(c, d));
        return pairs.GetLower() + pairs.GetUpper();
    }

    /// <summary>Eight inputs, as two passes of four: sixteen registers do not hold eight sums and the values they need.</summary>
    public static void DotQ4K_Q8KS_8In(byte* row,
        byte* scratch0, byte* scratch1, byte* scratch2, byte* scratch3,
        byte* scratch4, byte* scratch5, byte* scratch6, byte* scratch7, int cols,
        out float sum0, out float sum1, out float sum2, out float sum3,
        out float sum4, out float sum5, out float sum6, out float sum7)
    {
        DotQ4K_Q8KS_4In(row, scratch0, scratch1, scratch2, scratch3, cols, out sum0, out sum1, out sum2, out sum3);
        DotQ4K_Q8KS_4In(row, scratch4, scratch5, scratch6, scratch7, cols, out sum4, out sum5, out sum6, out sum7);
    }

    /// <summary>
    /// Q4_K's per-super-block minimum-correction term, vectorised (perf-loop iterations 58/59).
    ///
    /// <para>The term is <c>sum_j dSub[j] * dmin * m_j * bsum_j</c> over the eight sub-blocks. It
    /// depends only on the activation scales, the activation <c>bsums</c> and the weight minimums —
    /// it never touches the quantised weight values — so it does not belong in the innermost nibble
    /// loop, where it previously ran as two int loads, two int adds and ~6 scalar float ops per
    /// sub-block per input. That is ~80 scalar ops per super-block per input, at one lane, issued
    /// in among ~256 vector ops it competes with for ports and registers. Iteration 58 measured
    /// deleting the term outright (incorrect, ablation only) at <b>+48.6% prefill</b>.</para>
    ///
    /// <para>All eight sub-blocks fit exactly one <see cref="Vector256{T}"/>: the sixteen int16
    /// <c>bsums</c> collapse to the eight per-sub-block sums using the same
    /// <c>madd_epi16</c>-against-ones the dot path already issues to widen, and <c>dSub</c> is
    /// already eight contiguous floats. ~6 vector ops plus one horizontal sum replace the ~80
    /// scalar ops.</para>
    ///
    /// <para><b>This changes FP summation order</b> — a tree reduction over eight products replaces
    /// eight sequential scalar adds. Q4_K's parity contract is that the 1/2/4/8-input kernels agree
    /// with EACH OTHER per token (the property the routed-MoE byte-parity oracle actually checks),
    /// not that any of them matches a frozen reference. So every Q4_K AVX2 kernel calls this one
    /// routine: a partial migration would silently violate that invariant rather than merely be
    /// incomplete.</para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MinCorrectionQ4K(short* bsums, float* dSub, Vector256<float> mins,
                                          float dmin, Vector256<short> one16)
    {
        // madd_epi16 against ones: pairs adjacent int16s and sums them, so lane j receives
        // bsums[2j] + bsums[2j+1] — exactly the per-sub-block bsum the scalar path computed.
        var bsum8 = Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref *bsums), one16);
        var bf = Avx.ConvertToVector256Single(bsum8);
        var dv = Vector256.LoadUnsafe(ref *dSub);
        return dmin * Vector256.Sum(Avx.Multiply(Avx.Multiply(dv, mins), bf));
    }

    /// <summary>
    /// All eight 6-bit scales and mins of a Q4_K super-block, widened to float, decoded with three 32-bit mask operations
    /// (ggml's <c>utmp</c>/<c>kmask</c> unpack in <c>ggml_vec_dot_q4_K_q8_K</c>) instead of sixteen <see cref="GetScaleMinK4"/>
    /// calls. Lane j equals GetScaleMinK4(j, sc) exactly (pinned by <c>Q4KScaleUnpackTests</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void LoadQ4KScalesMins(byte* sc, out Vector256<float> scales, out Vector256<float> mins)
    {
        const uint kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
        uint u0 = Unsafe.ReadUnaligned<uint>(sc), u1 = Unsafe.ReadUnaligned<uint>(sc + 4), u2 = Unsafe.ReadUnaligned<uint>(sc + 8);
        uint s0 = u0 & kmask1;
        uint s1 = (u2 & kmask2) | (((u0 >> 6) & kmask3) << 4);
        uint m0 = u1 & kmask1;
        uint m1 = ((u2 >> 4) & kmask2) | (((u1 >> 6) & kmask3) << 4);
        scales = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Vector128.Create(s0, s1, 0u, 0u).AsByte()));
        mins = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Vector128.Create(m0, m1, 0u, 0u).AsByte()));
    }

    /// <summary>
    /// The eight 6-bit sub-block minimums of a Q4_K super-block, widened to float. Hoisted to once
    /// per super-block — <see cref="GetScaleMinK4"/> was previously re-decoding these inside the
    /// chunk loop purely to feed the scalar min term.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> LoadQ4KMins(byte* sc)
    {
        GetScaleMinK4(0, sc, out _, out byte m0);
        GetScaleMinK4(1, sc, out _, out byte m1);
        GetScaleMinK4(2, sc, out _, out byte m2);
        GetScaleMinK4(3, sc, out _, out byte m3);
        GetScaleMinK4(4, sc, out _, out byte m4);
        GetScaleMinK4(5, sc, out _, out byte m5);
        GetScaleMinK4(6, sc, out _, out byte m6);
        GetScaleMinK4(7, sc, out _, out byte m7);
        return Vector256.Create((float)m0, m1, m2, m3, m4, m5, m6, m7);
    }

    /// <summary>
    /// The inner integer product every Q4_K kernel here needs: one int32 lane per four adjacent
    /// u8×i8 products. Three implementations, chosen widest-availability-last, and <b>bit-identical
    /// for this data</b> — so the choice is a throughput decision, not a numerics one.
    ///
    /// <para><b>Why the middle branch exists.</b> This used to gate on <c>AvxVnniInt8</c> alone,
    /// which is <c>vpdpbssd</c> — AVX-VNNI-INT8, present only on very recent parts (Zen 5,
    /// Granite Rapids / Arrow Lake class). Everything older, <i>including all of Zen 4 and Alder
    /// Lake through Raptor Lake</i>, fell all the way back to the two-instruction AVX2 chain even
    /// though those CPUs do have plain AVX-VNNI. The operands here are already unsigned weight
    /// nibbles × signed activations, which is exactly <c>vpdpbusd</c>'s signature, so the wider
    /// ISA needs no reinterpretation at all — the <c>AsSByte()</c> in the first branch is only
    /// needed because <c>vpdpbssd</c> is signed×signed.</para>
    ///
    /// <para><b>Why all three agree exactly.</b> Q4_K weight nibbles are unsigned 0-15 and Q8
    /// activations are |a| ≤ 127, so a <c>vpmaddubsw</c> pair peaks at 2·15·127 = 3810, far under
    /// the int16 saturation point — the AVX2 chain's one lossy step never actually loses anything
    /// on this data. Both VNNI forms accumulate straight into int32 and cannot saturate at all.
    /// Reinterpreting the nibbles as signed for <c>vpdpbssd</c> is safe for the same reason
    /// (0-15 is well below 128). Per the instruction tables, <c>VPDPBUSD</c> is 1 uop with 0.5
    /// reciprocal throughput on ports P01, against <c>VPMADDUBSW</c>'s 2 uops pinned to P0 — and
    /// the AVX2 form needs a second <c>vpmaddwd</c> on top of that.</para>
    /// </summary>
    /// <summary>
    /// Transposes one 8×8 float block with the standard AVX unpack/shuffle/permute sequence.
    /// Reads eight contiguous floats starting at <paramref name="srcOffset"/> from each of eight
    /// source rows, and writes eight destination rows of eight contiguous floats,
    /// <paramref name="dstRowStride"/> floats apart.
    ///
    /// <para>This is <b>pure data movement</b> — every output float is bit-identical to its input,
    /// so a caller swapping a scalar transpose for this one cannot change numerics. That is the
    /// property that makes it safe to put in a prefill hot path.</para>
    ///
    /// <para>24 shuffle-class uops replace 64 scalar loads and 64 scalar stores. The scalar form
    /// also reads its source column-wise — one float per row, striding a whole KV row between
    /// touches — which is exactly the access pattern the optimisation manuals warn generates no
    /// useful prefetch. Here each source row is read as one 32-byte load instead.</para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void TransposeBlock8x8(float** srcRows, int srcOffset, float* dst, int dstRowStride)
    {
        var v0 = Avx.LoadVector256(srcRows[0] + srcOffset);
        var v1 = Avx.LoadVector256(srcRows[1] + srcOffset);
        var v2 = Avx.LoadVector256(srcRows[2] + srcOffset);
        var v3 = Avx.LoadVector256(srcRows[3] + srcOffset);
        var v4 = Avx.LoadVector256(srcRows[4] + srcOffset);
        var v5 = Avx.LoadVector256(srcRows[5] + srcOffset);
        var v6 = Avx.LoadVector256(srcRows[6] + srcOffset);
        var v7 = Avx.LoadVector256(srcRows[7] + srcOffset);

        var t0 = Avx.UnpackLow(v0, v1);
        var t1 = Avx.UnpackHigh(v0, v1);
        var t2 = Avx.UnpackLow(v2, v3);
        var t3 = Avx.UnpackHigh(v2, v3);
        var t4 = Avx.UnpackLow(v4, v5);
        var t5 = Avx.UnpackHigh(v4, v5);
        var t6 = Avx.UnpackLow(v6, v7);
        var t7 = Avx.UnpackHigh(v6, v7);

        var s0 = Avx.Shuffle(t0, t2, 0x44);
        var s1 = Avx.Shuffle(t0, t2, 0xEE);
        var s2 = Avx.Shuffle(t1, t3, 0x44);
        var s3 = Avx.Shuffle(t1, t3, 0xEE);
        var s4 = Avx.Shuffle(t4, t6, 0x44);
        var s5 = Avx.Shuffle(t4, t6, 0xEE);
        var s6 = Avx.Shuffle(t5, t7, 0x44);
        var s7 = Avx.Shuffle(t5, t7, 0xEE);

        Avx.Store(dst + 0 * dstRowStride, Avx.Permute2x128(s0, s4, 0x20));
        Avx.Store(dst + 1 * dstRowStride, Avx.Permute2x128(s1, s5, 0x20));
        Avx.Store(dst + 2 * dstRowStride, Avx.Permute2x128(s2, s6, 0x20));
        Avx.Store(dst + 3 * dstRowStride, Avx.Permute2x128(s3, s7, 0x20));
        Avx.Store(dst + 4 * dstRowStride, Avx.Permute2x128(s0, s4, 0x31));
        Avx.Store(dst + 5 * dstRowStride, Avx.Permute2x128(s1, s5, 0x31));
        Avx.Store(dst + 6 * dstRowStride, Avx.Permute2x128(s2, s6, 0x31));
        Avx.Store(dst + 7 * dstRowStride, Avx.Permute2x128(s3, s7, 0x31));
    }

    /// <summary>
    /// <c>STINGRAY_CPU_KPACK_SIMD=0</c> restores the scalar K-pack transpose in Flash-64 prefill.
    /// Both produce identical bytes, so this is a bisect seam and an A/B measurement handle, not a
    /// tuning knob.
    /// </summary>
    public static bool KPackSimdEnabled { get; } =
        Environment.GetEnvironmentVariable("STINGRAY_CPU_KPACK_SIMD") != "0";

    /// <summary>
    /// <c>STINGRAY_CPU_VNNI=0</c> forces the AVX2 chain even where VNNI exists. This is not a
    /// performance knob — it is what makes <see cref="DotU8I8ToI32"/> testable. All three branches
    /// are claimed bit-identical, but a machine only ever executes one of them, so on AVX2-only
    /// hardware the VNNI branches are dead code that no parity suite can reach. With this toggle a
    /// VNNI-capable host can run the same Q4_K suites both ways and diff them, turning that claim
    /// into a checked one.
    /// </summary>
    internal static bool VnniEnabled { get; } =
        Environment.GetEnvironmentVariable("STINGRAY_CPU_VNNI") != "0";

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> DotU8I8ToI32(
        Vector256<byte> weights, Vector256<sbyte> activations, Vector256<short> one16)
    {
        if (VnniEnabled)
        {
            if (AvxVnniInt8.IsSupported)
                return AvxVnniInt8.MultiplyWideningAndAdd(Vector256<int>.Zero, weights.AsSByte(), activations);
            if (AvxVnni.IsSupported)
                return AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, weights, activations);
        }
        return Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(weights, activations), one16);
    }

    // ================================================================
    //  Q6_K · Q8_K Fused two-input dot (issue #42) — decode each Q6_K
    //  super-block ONCE in registers and inner-int-product it against
    //  TWO pre-quantized Q8_K inputs in the same pass. Mirrors the
    //  DotQ4K_2In / DotQ5K_2In pattern but stays in AVX2 since the
    //  one-input kernel is AVX2 (u8·i8 maddubs).
    // ================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void DotQ6K_Q8K_2In(byte* row, byte* scratch1, byte* scratch2, int cols,
                                       out float sum1, out float sum2)
    {
        int numBlocks = cols / 256;

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ6K_Q8K_2In_Avx2(row, scratch1, scratch2, cols, numBlocks, out sum1, out sum2);
            return;
        }
        sum1 = DotQ6K_Q8K_Scalar(row, scratch1, numBlocks);
        sum2 = DotQ6K_Q8K_Scalar(row, scratch2, numBlocks);
    }

    private static void DotQ6K_Q8K_2In_Avx2(byte* row, byte* scratch1, byte* scratch2,
                                             int cols, int numBlocks,
                                             out float sum1, out float sum2)
    {
        float* dArr1 = (float*)scratch1;
        sbyte* qsArr1 = (sbyte*)(scratch1 + numBlocks * 4);
        short* bsumsArr1 = (short*)(scratch1 + numBlocks * 4 + numBlocks * 256);

        float* dArr2 = (float*)scratch2;
        sbyte* qsArr2 = (sbyte*)(scratch2 + numBlocks * 4);
        short* bsumsArr2 = (short*)(scratch2 + numBlocks * 4 + numBlocks * 256);

        var m3 = Vector256.Create((byte)0x03);
        var m12 = Vector256.Create((byte)0x0C);
        var m48 = Vector256.Create((byte)0x30);
        var m192 = Vector256.Create((byte)0xC0);
        var m15 = Vector256.Create((byte)0x0F);
        var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero;
        Vector256<short>* scv = stackalloc Vector256<short>[8];   // see Q6KBuildScaleVectors

        for (int i = 0; i < numBlocks; i++)
        {
            byte* x = row + i * 210;
            byte* ql = x;
            byte* qh = x + 128;
            sbyte* sc = (sbyte*)(x + 192);
            float dw = HalfConv.ToFloat(x + 208);
            float dSuper1 = dw * dArr1[i];
            float dSuper2 = dw * dArr2[i];

            // Scales (int16) — shared between both inputs.
            var scales128 = Vector128.LoadUnsafe(ref *(byte*)sc).AsSByte();
            Q6KBuildScaleVectors(scales128, scv);
            var scales16 = Avx2.ConvertToVector256Int16(scales128);

            // Per-input offset corrections.
            var q8sums1 = Vector256.LoadUnsafe(ref *(bsumsArr1 + i * 16));
            var q8sclsub1 = Avx2.ShiftLeftLogical(
                Avx2.MultiplyAddAdjacent(q8sums1, scales16), 5);
            var q8sums2 = Vector256.LoadUnsafe(ref *(bsumsArr2 + i * 16));
            var q8sclsub2 = Avx2.ShiftLeftLogical(
                Avx2.MultiplyAddAdjacent(q8sums2, scales16), 5);

            var sumi1 = Vector256<int>.Zero;
            var sumi2 = Vector256<int>.Zero;
            sbyte* q8a = (sbyte*)(qsArr1 + i * 256);
            sbyte* q8b = (sbyte*)(qsArr2 + i * 256);

            for (int j = 0; j < 2; j++)
            {
                var q4bits1 = Vector256.LoadUnsafe(ref *(ql + j * 64));
                var q4bits2 = Vector256.LoadUnsafe(ref *(ql + j * 64 + 32));
                var q4bitsH = Vector256.LoadUnsafe(ref *(qh + j * 32));

                // Reconstruct 4 sets of 32 unsigned 6-bit values — shared.
                var q4h_0 = Avx2.ShiftLeftLogical(
                    Avx2.And(q4bitsH, m3).AsInt16(), 4).AsByte();
                var q4h_1 = Avx2.ShiftLeftLogical(
                    Avx2.And(q4bitsH, m12).AsInt16(), 2).AsByte();
                var q4h_2 = Avx2.And(q4bitsH, m48);
                var q4h_3 = Avx2.ShiftRightLogical(
                    Avx2.And(q4bitsH, m192).AsInt16(), 2).AsByte();

                var q4_0 = Avx2.Or(Avx2.And(q4bits1, m15), q4h_0);
                var q4_1 = Avx2.Or(Avx2.And(q4bits2, m15), q4h_1);
                var q4_2 = Avx2.Or(
                    Avx2.And(Avx2.ShiftRightLogical(q4bits1.AsInt16(), 4).AsByte(), m15),
                    q4h_2);
                var q4_3 = Avx2.Or(
                    Avx2.And(Avx2.ShiftRightLogical(q4bits2.AsInt16(), 4).AsByte(), m15),
                    q4h_3);

                int isc = j * 4;
                var sc16_0 = scv[isc + 0];
                var sc16_1 = scv[isc + 1];
                var sc16_2 = scv[isc + 2];
                var sc16_3 = scv[isc + 3];

                // Input 1 pass — q4_X stays live for input 2.
                {
                    var qa0 = Vector256.LoadUnsafe(ref *(q8a + j * 128)).AsSByte();
                    var qa1 = Vector256.LoadUnsafe(ref *(q8a + j * 128 + 32)).AsSByte();
                    var qa2 = Vector256.LoadUnsafe(ref *(q8a + j * 128 + 64)).AsSByte();
                    var qa3 = Vector256.LoadUnsafe(ref *(q8a + j * 128 + 96)).AsSByte();

                    var pa0 = Avx2.MultiplyAddAdjacent(q4_0, qa0);
                    var pa1 = Avx2.MultiplyAddAdjacent(q4_1, qa1);
                    var pa2 = Avx2.MultiplyAddAdjacent(q4_2, qa2);
                    var pa3 = Avx2.MultiplyAddAdjacent(q4_3, qa3);

                    var sa0 = Avx2.MultiplyAddAdjacent(sc16_0, pa0);
                    var sa1 = Avx2.MultiplyAddAdjacent(sc16_1, pa1);
                    var sa2 = Avx2.MultiplyAddAdjacent(sc16_2, pa2);
                    var sa3 = Avx2.MultiplyAddAdjacent(sc16_3, pa3);

                    sumi1 = Avx2.Add(sumi1, Avx2.Add(Avx2.Add(sa0, sa1), Avx2.Add(sa2, sa3)));
                }

                // Input 2 pass — reuses decoded q4_X and sc16_X.
                {
                    var qb0 = Vector256.LoadUnsafe(ref *(q8b + j * 128)).AsSByte();
                    var qb1 = Vector256.LoadUnsafe(ref *(q8b + j * 128 + 32)).AsSByte();
                    var qb2 = Vector256.LoadUnsafe(ref *(q8b + j * 128 + 64)).AsSByte();
                    var qb3 = Vector256.LoadUnsafe(ref *(q8b + j * 128 + 96)).AsSByte();

                    var pb0 = Avx2.MultiplyAddAdjacent(q4_0, qb0);
                    var pb1 = Avx2.MultiplyAddAdjacent(q4_1, qb1);
                    var pb2 = Avx2.MultiplyAddAdjacent(q4_2, qb2);
                    var pb3 = Avx2.MultiplyAddAdjacent(q4_3, qb3);

                    var sb0 = Avx2.MultiplyAddAdjacent(sc16_0, pb0);
                    var sb1 = Avx2.MultiplyAddAdjacent(sc16_1, pb1);
                    var sb2 = Avx2.MultiplyAddAdjacent(sc16_2, pb2);
                    var sb3 = Avx2.MultiplyAddAdjacent(sc16_3, pb3);

                    sumi2 = Avx2.Add(sumi2, Avx2.Add(Avx2.Add(sb0, sb1), Avx2.Add(sb2, sb3)));
                }
            }

            acc1 = Fma.MultiplyAdd(
                Vector256.Create(dSuper1),
                Avx.ConvertToVector256Single(Avx2.Subtract(sumi1, q8sclsub1)),
                acc1);
            acc2 = Fma.MultiplyAdd(
                Vector256.Create(dSuper2),
                Avx.ConvertToVector256Single(Avx2.Subtract(sumi2, q8sclsub2)),
                acc2);
        }
        sum1 = HSum256(acc1);
        sum2 = HSum256(acc2);
    }

    // ================================================================
    //  Q6_K · Q8_K Fused four-input dot (issue #209) — register-tiled
    //  extension of DotQ6K_Q8K_2In: decode each Q6_K super-block ONCE and
    //  inner-int-product it against FOUR pre-quantized Q8_K inputs. Each
    //  input's sumi/acc chain matches the single-input order exactly, so the
    //  result is bit-identical to four DotQ6K_Q8K calls.
    // ================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void DotQ6K_Q8K_4In(byte* row, byte* scratch0, byte* scratch1,
                                       byte* scratch2, byte* scratch3, int cols,
                                       out float sum0, out float sum1, out float sum2, out float sum3)
    {
        int numBlocks = cols / 256;

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ6K_Q8K_4In_Avx2(row, scratch0, scratch1, scratch2, scratch3, numBlocks,
                out sum0, out sum1, out sum2, out sum3);
            return;
        }
        sum0 = DotQ6K_Q8K_Scalar(row, scratch0, numBlocks);
        sum1 = DotQ6K_Q8K_Scalar(row, scratch1, numBlocks);
        sum2 = DotQ6K_Q8K_Scalar(row, scratch2, numBlocks);
        sum3 = DotQ6K_Q8K_Scalar(row, scratch3, numBlocks);
    }

    private static void DotQ6K_Q8K_4In_Avx2(byte* row,
        byte* scratch0, byte* scratch1, byte* scratch2, byte* scratch3, int numBlocks,
        out float sum0, out float sum1, out float sum2, out float sum3)
    {
        float* dArr0 = (float*)scratch0;
        sbyte* qsArr0 = (sbyte*)(scratch0 + numBlocks * 4);
        short* bsumsArr0 = (short*)(scratch0 + numBlocks * 4 + numBlocks * 256);
        float* dArr1 = (float*)scratch1;
        sbyte* qsArr1 = (sbyte*)(scratch1 + numBlocks * 4);
        short* bsumsArr1 = (short*)(scratch1 + numBlocks * 4 + numBlocks * 256);
        float* dArr2 = (float*)scratch2;
        sbyte* qsArr2 = (sbyte*)(scratch2 + numBlocks * 4);
        short* bsumsArr2 = (short*)(scratch2 + numBlocks * 4 + numBlocks * 256);
        float* dArr3 = (float*)scratch3;
        sbyte* qsArr3 = (sbyte*)(scratch3 + numBlocks * 4);
        short* bsumsArr3 = (short*)(scratch3 + numBlocks * 4 + numBlocks * 256);

        var m3 = Vector256.Create((byte)0x03);
        var m12 = Vector256.Create((byte)0x0C);
        var m48 = Vector256.Create((byte)0x30);
        var m192 = Vector256.Create((byte)0xC0);
        var m15 = Vector256.Create((byte)0x0F);
        var acc0 = Vector256<float>.Zero;
        var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero;
        var acc3 = Vector256<float>.Zero;
        Vector256<short>* scv = stackalloc Vector256<short>[8];   // see Q6KBuildScaleVectors

        for (int i = 0; i < numBlocks; i++)
        {
            byte* x = row + i * 210;
            byte* ql = x;
            byte* qh = x + 128;
            sbyte* sc = (sbyte*)(x + 192);
            float dw = HalfConv.ToFloat(x + 208);
            float dSuper0 = dw * dArr0[i];
            float dSuper1 = dw * dArr1[i];
            float dSuper2 = dw * dArr2[i];
            float dSuper3 = dw * dArr3[i];

            // Scales (int16) — shared between all inputs.
            var scales128 = Vector128.LoadUnsafe(ref *(byte*)sc).AsSByte();
            Q6KBuildScaleVectors(scales128, scv);
            var scales16 = Avx2.ConvertToVector256Int16(scales128);

            // Per-input offset corrections.
            var q8sums0 = Vector256.LoadUnsafe(ref *(bsumsArr0 + i * 16));
            var q8sclsub0 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(q8sums0, scales16), 5);
            var q8sums1 = Vector256.LoadUnsafe(ref *(bsumsArr1 + i * 16));
            var q8sclsub1 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(q8sums1, scales16), 5);
            var q8sums2 = Vector256.LoadUnsafe(ref *(bsumsArr2 + i * 16));
            var q8sclsub2 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(q8sums2, scales16), 5);
            var q8sums3 = Vector256.LoadUnsafe(ref *(bsumsArr3 + i * 16));
            var q8sclsub3 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(q8sums3, scales16), 5);

            var sumi0 = Vector256<int>.Zero;
            var sumi1 = Vector256<int>.Zero;
            var sumi2 = Vector256<int>.Zero;
            var sumi3 = Vector256<int>.Zero;
            sbyte* q8a = (sbyte*)(qsArr0 + i * 256);
            sbyte* q8b = (sbyte*)(qsArr1 + i * 256);
            sbyte* q8c = (sbyte*)(qsArr2 + i * 256);
            sbyte* q8d = (sbyte*)(qsArr3 + i * 256);

            for (int j = 0; j < 2; j++)
            {
                var q4bits1 = Vector256.LoadUnsafe(ref *(ql + j * 64));
                var q4bits2 = Vector256.LoadUnsafe(ref *(ql + j * 64 + 32));
                var q4bitsH = Vector256.LoadUnsafe(ref *(qh + j * 32));

                // Reconstruct 4 sets of 32 unsigned 6-bit values — shared across inputs.
                var q4h_0 = Avx2.ShiftLeftLogical(Avx2.And(q4bitsH, m3).AsInt16(), 4).AsByte();
                var q4h_1 = Avx2.ShiftLeftLogical(Avx2.And(q4bitsH, m12).AsInt16(), 2).AsByte();
                var q4h_2 = Avx2.And(q4bitsH, m48);
                var q4h_3 = Avx2.ShiftRightLogical(Avx2.And(q4bitsH, m192).AsInt16(), 2).AsByte();

                var q4_0 = Avx2.Or(Avx2.And(q4bits1, m15), q4h_0);
                var q4_1 = Avx2.Or(Avx2.And(q4bits2, m15), q4h_1);
                var q4_2 = Avx2.Or(
                    Avx2.And(Avx2.ShiftRightLogical(q4bits1.AsInt16(), 4).AsByte(), m15), q4h_2);
                var q4_3 = Avx2.Or(
                    Avx2.And(Avx2.ShiftRightLogical(q4bits2.AsInt16(), 4).AsByte(), m15), q4h_3);

                int isc = j * 4;
                var sc16_0 = scv[isc + 0];
                var sc16_1 = scv[isc + 1];
                var sc16_2 = scv[isc + 2];
                var sc16_3 = scv[isc + 3];

                Q6KAccumInput(q8a, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi0);
                Q6KAccumInput(q8b, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi1);
                Q6KAccumInput(q8c, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi2);
                Q6KAccumInput(q8d, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi3);
            }

            acc0 = Fma.MultiplyAdd(Vector256.Create(dSuper0),
                Avx.ConvertToVector256Single(Avx2.Subtract(sumi0, q8sclsub0)), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(dSuper1),
                Avx.ConvertToVector256Single(Avx2.Subtract(sumi1, q8sclsub1)), acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(dSuper2),
                Avx.ConvertToVector256Single(Avx2.Subtract(sumi2, q8sclsub2)), acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(dSuper3),
                Avx.ConvertToVector256Single(Avx2.Subtract(sumi3, q8sclsub3)), acc3);
        }
        sum0 = HSum256(acc0);
        sum1 = HSum256(acc1);
        sum2 = HSum256(acc2);
        sum3 = HSum256(acc3);
    }

    // ================================================================
    //  Q6_K · Q8_K Fused eight-input dot — widens DotQ6K_Q8K_4In to 8 inputs, matching
    //  DotQ4K_Q8KS_8In's already-shipped, already-measured widening for Q4_K. SmolLM2's own
    //  attn_v/ffn_down tensors alternate Q4_K/Q6_K across layers, so Q6_K rows are real,
    //  frequently-hit weight traffic in this exact model, not a hypothetical dtype.
    // ================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void DotQ6K_Q8K_8In(byte* row,
        byte* scratch0, byte* scratch1, byte* scratch2, byte* scratch3,
        byte* scratch4, byte* scratch5, byte* scratch6, byte* scratch7, int cols,
        out float sum0, out float sum1, out float sum2, out float sum3,
        out float sum4, out float sum5, out float sum6, out float sum7)
    {
        int numBlocks = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            DotQ6K_Q8K_8In_Avx2(row, scratch0, scratch1, scratch2, scratch3,
                scratch4, scratch5, scratch6, scratch7, numBlocks,
                out sum0, out sum1, out sum2, out sum3, out sum4, out sum5, out sum6, out sum7);
            return;
        }
        sum0 = DotQ6K_Q8K_Scalar(row, scratch0, numBlocks);
        sum1 = DotQ6K_Q8K_Scalar(row, scratch1, numBlocks);
        sum2 = DotQ6K_Q8K_Scalar(row, scratch2, numBlocks);
        sum3 = DotQ6K_Q8K_Scalar(row, scratch3, numBlocks);
        sum4 = DotQ6K_Q8K_Scalar(row, scratch4, numBlocks);
        sum5 = DotQ6K_Q8K_Scalar(row, scratch5, numBlocks);
        sum6 = DotQ6K_Q8K_Scalar(row, scratch6, numBlocks);
        sum7 = DotQ6K_Q8K_Scalar(row, scratch7, numBlocks);
    }

    private static void DotQ6K_Q8K_8In_Avx2(byte* row,
        byte* scratch0, byte* scratch1, byte* scratch2, byte* scratch3,
        byte* scratch4, byte* scratch5, byte* scratch6, byte* scratch7, int numBlocks,
        out float sum0, out float sum1, out float sum2, out float sum3,
        out float sum4, out float sum5, out float sum6, out float sum7)
    {
        float* dArr0 = (float*)scratch0; sbyte* qsArr0 = (sbyte*)(scratch0 + numBlocks * 4); short* bsumsArr0 = (short*)(scratch0 + numBlocks * 4 + numBlocks * 256);
        float* dArr1 = (float*)scratch1; sbyte* qsArr1 = (sbyte*)(scratch1 + numBlocks * 4); short* bsumsArr1 = (short*)(scratch1 + numBlocks * 4 + numBlocks * 256);
        float* dArr2 = (float*)scratch2; sbyte* qsArr2 = (sbyte*)(scratch2 + numBlocks * 4); short* bsumsArr2 = (short*)(scratch2 + numBlocks * 4 + numBlocks * 256);
        float* dArr3 = (float*)scratch3; sbyte* qsArr3 = (sbyte*)(scratch3 + numBlocks * 4); short* bsumsArr3 = (short*)(scratch3 + numBlocks * 4 + numBlocks * 256);
        float* dArr4 = (float*)scratch4; sbyte* qsArr4 = (sbyte*)(scratch4 + numBlocks * 4); short* bsumsArr4 = (short*)(scratch4 + numBlocks * 4 + numBlocks * 256);
        float* dArr5 = (float*)scratch5; sbyte* qsArr5 = (sbyte*)(scratch5 + numBlocks * 4); short* bsumsArr5 = (short*)(scratch5 + numBlocks * 4 + numBlocks * 256);
        float* dArr6 = (float*)scratch6; sbyte* qsArr6 = (sbyte*)(scratch6 + numBlocks * 4); short* bsumsArr6 = (short*)(scratch6 + numBlocks * 4 + numBlocks * 256);
        float* dArr7 = (float*)scratch7; sbyte* qsArr7 = (sbyte*)(scratch7 + numBlocks * 4); short* bsumsArr7 = (short*)(scratch7 + numBlocks * 4 + numBlocks * 256);

        var m3 = Vector256.Create((byte)0x03);
        var m12 = Vector256.Create((byte)0x0C);
        var m48 = Vector256.Create((byte)0x30);
        var m192 = Vector256.Create((byte)0xC0);
        var m15 = Vector256.Create((byte)0x0F);
        var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
        var acc2 = Vector256<float>.Zero; var acc3 = Vector256<float>.Zero;
        var acc4 = Vector256<float>.Zero; var acc5 = Vector256<float>.Zero;
        var acc6 = Vector256<float>.Zero; var acc7 = Vector256<float>.Zero;
        Vector256<short>* scv = stackalloc Vector256<short>[8];   // see Q6KBuildScaleVectors

        for (int i = 0; i < numBlocks; i++)
        {
            byte* x = row + i * 210;
            byte* ql = x;
            byte* qh = x + 128;
            sbyte* sc = (sbyte*)(x + 192);
            float dw = HalfConv.ToFloat(x + 208);
            float dSuper0 = dw * dArr0[i]; float dSuper1 = dw * dArr1[i];
            float dSuper2 = dw * dArr2[i]; float dSuper3 = dw * dArr3[i];
            float dSuper4 = dw * dArr4[i]; float dSuper5 = dw * dArr5[i];
            float dSuper6 = dw * dArr6[i]; float dSuper7 = dw * dArr7[i];

            var scales128 = Vector128.LoadUnsafe(ref *(byte*)sc).AsSByte();
            Q6KBuildScaleVectors(scales128, scv);
            var scales16 = Avx2.ConvertToVector256Int16(scales128);

            var q8sclsub0 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref *(bsumsArr0 + i * 16)), scales16), 5);
            var q8sclsub1 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref *(bsumsArr1 + i * 16)), scales16), 5);
            var q8sclsub2 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref *(bsumsArr2 + i * 16)), scales16), 5);
            var q8sclsub3 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref *(bsumsArr3 + i * 16)), scales16), 5);
            var q8sclsub4 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref *(bsumsArr4 + i * 16)), scales16), 5);
            var q8sclsub5 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref *(bsumsArr5 + i * 16)), scales16), 5);
            var q8sclsub6 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref *(bsumsArr6 + i * 16)), scales16), 5);
            var q8sclsub7 = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref *(bsumsArr7 + i * 16)), scales16), 5);

            var sumi0 = Vector256<int>.Zero; var sumi1 = Vector256<int>.Zero;
            var sumi2 = Vector256<int>.Zero; var sumi3 = Vector256<int>.Zero;
            var sumi4 = Vector256<int>.Zero; var sumi5 = Vector256<int>.Zero;
            var sumi6 = Vector256<int>.Zero; var sumi7 = Vector256<int>.Zero;
            sbyte* q8a = (sbyte*)(qsArr0 + i * 256); sbyte* q8b = (sbyte*)(qsArr1 + i * 256);
            sbyte* q8c = (sbyte*)(qsArr2 + i * 256); sbyte* q8d = (sbyte*)(qsArr3 + i * 256);
            sbyte* q8e = (sbyte*)(qsArr4 + i * 256); sbyte* q8f = (sbyte*)(qsArr5 + i * 256);
            sbyte* q8g = (sbyte*)(qsArr6 + i * 256); sbyte* q8h = (sbyte*)(qsArr7 + i * 256);

            for (int j = 0; j < 2; j++)
            {
                var q4bits1 = Vector256.LoadUnsafe(ref *(ql + j * 64));
                var q4bits2 = Vector256.LoadUnsafe(ref *(ql + j * 64 + 32));
                var q4bitsH = Vector256.LoadUnsafe(ref *(qh + j * 32));

                var q4h_0 = Avx2.ShiftLeftLogical(Avx2.And(q4bitsH, m3).AsInt16(), 4).AsByte();
                var q4h_1 = Avx2.ShiftLeftLogical(Avx2.And(q4bitsH, m12).AsInt16(), 2).AsByte();
                var q4h_2 = Avx2.And(q4bitsH, m48);
                var q4h_3 = Avx2.ShiftRightLogical(Avx2.And(q4bitsH, m192).AsInt16(), 2).AsByte();

                var q4_0 = Avx2.Or(Avx2.And(q4bits1, m15), q4h_0);
                var q4_1 = Avx2.Or(Avx2.And(q4bits2, m15), q4h_1);
                var q4_2 = Avx2.Or(
                    Avx2.And(Avx2.ShiftRightLogical(q4bits1.AsInt16(), 4).AsByte(), m15), q4h_2);
                var q4_3 = Avx2.Or(
                    Avx2.And(Avx2.ShiftRightLogical(q4bits2.AsInt16(), 4).AsByte(), m15), q4h_3);

                int isc = j * 4;
                var sc16_0 = scv[isc + 0];
                var sc16_1 = scv[isc + 1];
                var sc16_2 = scv[isc + 2];
                var sc16_3 = scv[isc + 3];

                Q6KAccumInput(q8a, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi0);
                Q6KAccumInput(q8b, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi1);
                Q6KAccumInput(q8c, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi2);
                Q6KAccumInput(q8d, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi3);
                Q6KAccumInput(q8e, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi4);
                Q6KAccumInput(q8f, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi5);
                Q6KAccumInput(q8g, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi6);
                Q6KAccumInput(q8h, j, q4_0, q4_1, q4_2, q4_3, sc16_0, sc16_1, sc16_2, sc16_3, ref sumi7);
            }

            acc0 = Fma.MultiplyAdd(Vector256.Create(dSuper0), Avx.ConvertToVector256Single(Avx2.Subtract(sumi0, q8sclsub0)), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(dSuper1), Avx.ConvertToVector256Single(Avx2.Subtract(sumi1, q8sclsub1)), acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(dSuper2), Avx.ConvertToVector256Single(Avx2.Subtract(sumi2, q8sclsub2)), acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(dSuper3), Avx.ConvertToVector256Single(Avx2.Subtract(sumi3, q8sclsub3)), acc3);
            acc4 = Fma.MultiplyAdd(Vector256.Create(dSuper4), Avx.ConvertToVector256Single(Avx2.Subtract(sumi4, q8sclsub4)), acc4);
            acc5 = Fma.MultiplyAdd(Vector256.Create(dSuper5), Avx.ConvertToVector256Single(Avx2.Subtract(sumi5, q8sclsub5)), acc5);
            acc6 = Fma.MultiplyAdd(Vector256.Create(dSuper6), Avx.ConvertToVector256Single(Avx2.Subtract(sumi6, q8sclsub6)), acc6);
            acc7 = Fma.MultiplyAdd(Vector256.Create(dSuper7), Avx.ConvertToVector256Single(Avx2.Subtract(sumi7, q8sclsub7)), acc7);
        }
        sum0 = HSum256(acc0); sum1 = HSum256(acc1); sum2 = HSum256(acc2); sum3 = HSum256(acc3);
        sum4 = HSum256(acc4); sum5 = HSum256(acc5); sum6 = HSum256(acc6); sum7 = HSum256(acc7);
    }

    /// <summary>One Q8_K input's contribution to a Q6_K super-block half-pair, using
    /// the already-decoded weight sextets (<paramref name="q4_0"/>..<c>q4_3</c>) and
    /// per-group scales. Matches the inline input pass of <see cref="DotQ6K_Q8K_2In_Avx2"/>
    /// exactly so the 4-input path stays bit-identical to the single/pair paths.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q6KAccumInput(sbyte* q8, int j,
        Vector256<byte> q4_0, Vector256<byte> q4_1, Vector256<byte> q4_2, Vector256<byte> q4_3,
        Vector256<short> sc16_0, Vector256<short> sc16_1, Vector256<short> sc16_2, Vector256<short> sc16_3,
        ref Vector256<int> sumi)
    {
        var qa0 = Vector256.LoadUnsafe(ref *(q8 + j * 128)).AsSByte();
        var qa1 = Vector256.LoadUnsafe(ref *(q8 + j * 128 + 32)).AsSByte();
        var qa2 = Vector256.LoadUnsafe(ref *(q8 + j * 128 + 64)).AsSByte();
        var qa3 = Vector256.LoadUnsafe(ref *(q8 + j * 128 + 96)).AsSByte();

        var pa0 = Avx2.MultiplyAddAdjacent(q4_0, qa0);
        var pa1 = Avx2.MultiplyAddAdjacent(q4_1, qa1);
        var pa2 = Avx2.MultiplyAddAdjacent(q4_2, qa2);
        var pa3 = Avx2.MultiplyAddAdjacent(q4_3, qa3);

        var sa0 = Avx2.MultiplyAddAdjacent(sc16_0, pa0);
        var sa1 = Avx2.MultiplyAddAdjacent(sc16_1, pa1);
        var sa2 = Avx2.MultiplyAddAdjacent(sc16_2, pa2);
        var sa3 = Avx2.MultiplyAddAdjacent(sc16_3, pa3);

        sumi = Avx2.Add(sumi, Avx2.Add(Avx2.Add(sa0, sa1), Avx2.Add(sa2, sa3)));
    }

    // ================================================================
    //  RMS Norm (AVX2)
    // ================================================================

    /// <summary>
    /// Wide-vector RmsNorm (AVX-512, 16 floats/iter). Falls through to the AVX2 path
    /// when Avx512F isn't available so callers can use it unconditionally. The
    /// reduction order differs by ~ULP vs the AVX2 path; only use from forward
    /// passes whose parity tests target internal-only argmax (Gemma 4) rather than
    /// byte-exact llama.cpp output (Qwen3.6-MTP — see
    /// feedback_qkv_matvecdual_breaks_mtp_parity).
    /// </summary>
    public static void RmsNormWide(float* output, float* input, float* weight, int size, float eps)
    {
        if (Avx512F.IsSupported && size >= 16)
        {
            var sumSq = Vector512<float>.Zero;
            int i = 0;
            for (; i + 16 <= size; i += 16)
            {
                var v = Avx512F.LoadVector512(input + i);
                sumSq = Avx512F.FusedMultiplyAdd(v, v, sumSq);
            }
            float ss = HSum512(sumSq);
            for (; i < size; i++) ss += input[i] * input[i];

            float scale = 1.0f / MathF.Sqrt(ss / size + eps);
            var scaleV = Vector512.Create(scale);

            i = 0;
            for (; i + 16 <= size; i += 16)
            {
                var v = Avx512F.LoadVector512(input + i);
                var w = Avx512F.LoadVector512(weight + i);
                Avx512F.Store(output + i, Avx512F.Multiply(Avx512F.Multiply(v, scaleV), w));
            }
            for (; i < size; i++)
                output[i] = input[i] * scale * weight[i];
        }
        else
        {
            RmsNorm(output, input, weight, size, eps);
        }
    }

    /// <summary>
    /// Wide-vector PureRmsNorm (AVX-512, 16 floats/iter). See <see cref="RmsNormWide"/>
    /// for parity caveats — only use from forward passes whose tests target
    /// internal-only argmax.
    /// </summary>
    public static void PureRmsNormWide(float* output, float* input, int size, float eps)
    {
        if (Avx512F.IsSupported && size >= 16)
        {
            var sumSq = Vector512<float>.Zero;
            int i = 0;
            for (; i + 16 <= size; i += 16)
            {
                var v = Avx512F.LoadVector512(input + i);
                sumSq = Avx512F.FusedMultiplyAdd(v, v, sumSq);
            }
            float ss = HSum512(sumSq);
            for (; i < size; i++) ss += input[i] * input[i];

            float scale = 1.0f / MathF.Sqrt(ss / size + eps);
            var scaleV = Vector512.Create(scale);

            i = 0;
            for (; i + 16 <= size; i += 16)
                Avx512F.Store(output + i, Avx512F.Multiply(Avx512F.LoadVector512(input + i), scaleV));
            for (; i < size; i++)
                output[i] = input[i] * scale;
        }
        else
        {
            PureRmsNorm(output, input, size, eps);
        }
    }

    public static void RmsNorm(float* output, float* input, float* weight, int size, float eps)
    {
        if (Fma.IsSupported && size >= 8)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;
            int i = 0;

            for (; i + 32 <= size; i += 32)
            {
                var v0 = Avx.LoadVector256(input + i);
                var v1 = Avx.LoadVector256(input + i + 8);
                var v2 = Avx.LoadVector256(input + i + 16);
                var v3 = Avx.LoadVector256(input + i + 24);

                acc0 = Fma.MultiplyAdd(v0, v0, acc0);
                acc1 = Fma.MultiplyAdd(v1, v1, acc1);
                acc2 = Fma.MultiplyAdd(v2, v2, acc2);
                acc3 = Fma.MultiplyAdd(v3, v3, acc3);
            }

            var sumSq = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));

            for (; i + 8 <= size; i += 8)
            {
                var v = Avx.LoadVector256(input + i);
                sumSq = Fma.MultiplyAdd(v, v, sumSq);
            }

            // ggml's reference RMS-norm (ggml-cpu/ops.cpp's ggml_compute_forward_rms_norm_f32)
            // accumulates the sum-of-squares in ggml_float (double), not float32 -- widen the
            // final reduction to double to match. The SIMD partial sums above stay float32 (the
            // dominant source of any remaining gap vs a scalar-double reference is elsewhere;
            // this narrows one real, measurable discrepancy without a full kernel rewrite).
            double ss = HSum256(sumSq);
            for (; i < size; i++) ss += (double)input[i] * input[i];

            float scale = (float)(1.0 / Math.Sqrt(ss / size + eps));
            var scaleV = Vector256.Create(scale);

            // Pass 2: scale and weight (supports unweighted RMSNorm when weight == null)
            i = 0;
            if (weight != null)
            {
                for (; i + 32 <= size; i += 32)
                {
                    var v0 = Avx.LoadVector256(input + i);
                    var v1 = Avx.LoadVector256(input + i + 8);
                    var v2 = Avx.LoadVector256(input + i + 16);
                    var v3 = Avx.LoadVector256(input + i + 24);

                    var w0 = Avx.LoadVector256(weight + i);
                    var w1 = Avx.LoadVector256(weight + i + 8);
                    var w2 = Avx.LoadVector256(weight + i + 16);
                    var w3 = Avx.LoadVector256(weight + i + 24);

                    Avx.Store(output + i,      Avx.Multiply(Avx.Multiply(v0, scaleV), w0));
                    Avx.Store(output + i + 8,  Avx.Multiply(Avx.Multiply(v1, scaleV), w1));
                    Avx.Store(output + i + 16, Avx.Multiply(Avx.Multiply(v2, scaleV), w2));
                    Avx.Store(output + i + 24, Avx.Multiply(Avx.Multiply(v3, scaleV), w3));
                }

                for (; i + 8 <= size; i += 8)
                {
                    var v = Avx.LoadVector256(input + i);
                    var w = Avx.LoadVector256(weight + i);
                    Avx.Store(output + i, Avx.Multiply(Avx.Multiply(v, scaleV), w));
                }

                for (; i < size; i++)
                    output[i] = input[i] * scale * weight[i];
            }
            else
            {
                for (; i + 32 <= size; i += 32)
                {
                    var v0 = Avx.LoadVector256(input + i);
                    var v1 = Avx.LoadVector256(input + i + 8);
                    var v2 = Avx.LoadVector256(input + i + 16);
                    var v3 = Avx.LoadVector256(input + i + 24);

                    Avx.Store(output + i,      Avx.Multiply(v0, scaleV));
                    Avx.Store(output + i + 8,  Avx.Multiply(v1, scaleV));
                    Avx.Store(output + i + 16, Avx.Multiply(v2, scaleV));
                    Avx.Store(output + i + 24, Avx.Multiply(v3, scaleV));
                }

                for (; i + 8 <= size; i += 8)
                {
                    var v = Avx.LoadVector256(input + i);
                    Avx.Store(output + i, Avx.Multiply(v, scaleV));
                }

                for (; i < size; i++)
                    output[i] = input[i] * scale;
            }
        }
        else
        {
            double ss = 0;
            for (int i = 0; i < size; i++) ss += (double)input[i] * input[i];
            float scale = (float)(1.0 / Math.Sqrt(ss / size + eps));
            if (weight != null)
            {
                for (int i = 0; i < size; i++)
                    output[i] = input[i] * scale * weight[i];
            }
            else
            {
                for (int i = 0; i < size; i++)
                    output[i] = input[i] * scale;
            }
        }
    }

    /// <summary>
    /// Layer normalization with learned scale and optional bias:
    /// <c>((x - mean) / sqrt(variance + eps)) * weight [+ bias]</c>, where variance is the
    /// population (divide-by-N, not N-1) variance — matches PyTorch's <c>nn.LayerNorm</c> and
    /// ggml's <c>ggml_compute_forward_norm_f32</c>.
    ///
    /// <paramref name="bias"/> may be null: llama.cpp's generic <c>build_norm</c> applies the
    /// mean-subtract/weight/bias steps independently (mean-subtract always, weight-multiply only
    /// if a weight tensor exists, bias-add only if a bias tensor exists) — GPT-NeoX/Falcon/
    /// StarCoder2 have both weight and bias; Command-R (cohere2) has weight but no bias tensor at
    /// all, still needing true LayerNorm's mean-subtraction (unlike the RMSNorm kernels above,
    /// which never subtract the mean regardless of bias).
    ///
    /// Scalar by design: this is a correctness-first path. Safe for in-place use (output == input)
    /// since both reduction passes complete before any element is written.
    /// </summary>
    public static void LayerNorm(float* output, float* input, float* weight, float* bias, int size, float eps)
    {
        float sum = 0f;
        for (int i = 0; i < size; i++) sum += input[i];
        float mean = sum / size;

        float sumSq = 0f;
        for (int i = 0; i < size; i++)
        {
            float d = input[i] - mean;
            sumSq += d * d;
        }
        float invStd = 1f / MathF.Sqrt(sumSq / size + eps);

        if (bias != null)
        {
            for (int i = 0; i < size; i++)
                output[i] = (input[i] - mean) * invStd * weight[i] + bias[i];
        }
        else
        {
            for (int i = 0; i < size; i++)
                output[i] = (input[i] - mean) * invStd * weight[i];
        }
    }

    /// <summary>
    /// LayerNorm (mean-subtract + variance-normalize) with NO learned scale or bias at all —
    /// distinct from <see cref="LayerNorm"/>'s bias-optional-but-weight-required signature.
    /// OLMo v1 (src/models/olmo.cpp: <c>build_norm(inpL, NULL, NULL, LLM_NORM, il)</c> — both the
    /// weight AND bias arguments are null) is the only known user: its GGUF carries no
    /// attn_norm/ffn_norm/output_norm tensor at all, weighted or not.
    /// </summary>
    public static void PureLayerNorm(float* output, float* input, int size, float eps)
    {
        float sum = 0f;
        for (int i = 0; i < size; i++) sum += input[i];
        float mean = sum / size;

        float sumSq = 0f;
        for (int i = 0; i < size; i++)
        {
            float d = input[i] - mean;
            sumSq += d * d;
        }
        float invStd = 1f / MathF.Sqrt(sumSq / size + eps);

        for (int i = 0; i < size; i++)
            output[i] = (input[i] - mean) * invStd;
    }

    /// <summary>
    /// RMS normalization without learned weights (pure L2 normalize).
    /// Used for Llama4TextL2Norm in QK-norm.
    /// </summary>
    public static void PureRmsNorm(float* output, float* input, int size, float eps)
    {
        if (Fma.IsSupported && size >= 8)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;
            int i = 0;

            for (; i + 32 <= size; i += 32)
            {
                var v0 = Avx.LoadVector256(input + i);
                var v1 = Avx.LoadVector256(input + i + 8);
                var v2 = Avx.LoadVector256(input + i + 16);
                var v3 = Avx.LoadVector256(input + i + 24);

                acc0 = Fma.MultiplyAdd(v0, v0, acc0);
                acc1 = Fma.MultiplyAdd(v1, v1, acc1);
                acc2 = Fma.MultiplyAdd(v2, v2, acc2);
                acc3 = Fma.MultiplyAdd(v3, v3, acc3);
            }

            var sumSq = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));

            for (; i + 8 <= size; i += 8)
            {
                var v = Avx.LoadVector256(input + i);
                sumSq = Fma.MultiplyAdd(v, v, sumSq);
            }

            // ggml's reference RMS-norm (ggml-cpu/ops.cpp's ggml_compute_forward_rms_norm_f32)
            // accumulates the sum-of-squares in ggml_float (double), not float32 -- widen the
            // final reduction to double to match. The SIMD partial sums above stay float32 (the
            // dominant source of any remaining gap vs a scalar-double reference is elsewhere;
            // this narrows one real, measurable discrepancy without a full kernel rewrite).
            double ss = HSum256(sumSq);
            for (; i < size; i++) ss += (double)input[i] * input[i];

            float scale = (float)(1.0 / Math.Sqrt(ss / size + eps));
            var scaleV = Vector256.Create(scale);

            i = 0;
            for (; i + 32 <= size; i += 32)
            {
                var v0 = Avx.LoadVector256(input + i);
                var v1 = Avx.LoadVector256(input + i + 8);
                var v2 = Avx.LoadVector256(input + i + 16);
                var v3 = Avx.LoadVector256(input + i + 24);

                Avx.Store(output + i,      Avx.Multiply(v0, scaleV));
                Avx.Store(output + i + 8,  Avx.Multiply(v1, scaleV));
                Avx.Store(output + i + 16, Avx.Multiply(v2, scaleV));
                Avx.Store(output + i + 24, Avx.Multiply(v3, scaleV));
            }

            for (; i + 8 <= size; i += 8)
                Avx.Store(output + i, Avx.Multiply(Avx.LoadVector256(input + i), scaleV));

            for (; i < size; i++)
                output[i] = input[i] * scale;
        }
        else
        {
            float ss = 0;
            for (int i = 0; i < size; i++) ss += input[i] * input[i];
            float scale = 1.0f / MathF.Sqrt(ss / size + eps);
            for (int i = 0; i < size; i++)
                output[i] = input[i] * scale;
        }
    }

    // ================================================================
    //  Softmax (AVX2 with scalar exp)
    // ================================================================

    /// <summary>
    /// Strided generalization of <see cref="GemmF32_64x64_6x2"/>:
    /// <c>C[m,n] = A[m,k] * B[k,n]</c> with independent row strides, optionally accumulating.
    /// Same 6-row by 2-YMM microkernel, same k-loop, same FMA order — so at
    /// <c>k = n = lda = ldb = ldc = 64</c> it is bit-identical to the hardcoded version, which
    /// <c>GemmF32StridedParityTests</c> pins.
    ///
    /// <para><b>Why this exists.</b> Flash attention at <c>headDim = 128</c> needs two shapes the
    /// hardcoded kernel cannot express — <c>Q·Kᵀ</c> wants <c>k=128, n=64</c> and <c>P·V</c> wants
    /// <c>k=64, n=128</c> — because that kernel bakes K, N and all three row strides in as the
    /// literal 64. That is why flash mode refuses at hd128 rather than computing something wrong
    /// (see <c>tools/attn-shared/AttnKernels.cs</c>).</para>
    ///
    /// <para><b>Cost of generality, measured not assumed.</b> Runtime k/n/strides cannot be
    /// constant-folded into loop bounds and address arithmetic the way literals can, and this
    /// codebase has already been bitten once by assuming a generic abstraction was free (the
    /// <c>static abstract</c> attn-bench arm measured 25-30% SLOWER and was reverted). The
    /// hardcoded 64x64 kernel is therefore KEPT and still used at hd64; this one is the
    /// shape-gated fallback that unblocks everything else. See the doc for the A/B.</para>
    ///
    /// <param name="n">Must be a multiple of 8. Every real shape here (64, 128, any head dim)
    /// satisfies that; a scalar tail would only add a branch to the hot loop for shapes that
    /// never occur.</param>
    /// </summary>
    public static void GemmF32_6x2(float* a, float* b, float* c, int m, int k, int n,
        int lda, int ldb, int ldc, bool accumulate = false)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
            throw new PlatformNotSupportedException("The 6x2 FP32 microkernel requires AVX2 and FMA.");
        if ((n & 7) != 0)
            throw new ArgumentException($"n must be a multiple of 8; got {n}.", nameof(n));

        int i = 0;
        for (; i + 6 <= m; i += 6)
        {
            float* a0 = a + (long)(i + 0) * lda, a1 = a + (long)(i + 1) * lda;
            float* a2 = a + (long)(i + 2) * lda, a3 = a + (long)(i + 3) * lda;
            float* a4 = a + (long)(i + 4) * lda, a5 = a + (long)(i + 5) * lda;
            float* c0 = c + (long)(i + 0) * ldc, c1 = c + (long)(i + 1) * ldc;
            float* c2 = c + (long)(i + 2) * ldc, c3 = c + (long)(i + 3) * ldc;
            float* c4 = c + (long)(i + 4) * ldc, c5 = c + (long)(i + 5) * ldc;

            int j = 0;
            for (; j + 16 <= n; j += 16)
            {
                var a00 = accumulate ? Avx.LoadVector256(c0 + j) : Vector256<float>.Zero;
                var a01 = accumulate ? Avx.LoadVector256(c0 + j + 8) : Vector256<float>.Zero;
                var a10 = accumulate ? Avx.LoadVector256(c1 + j) : Vector256<float>.Zero;
                var a11 = accumulate ? Avx.LoadVector256(c1 + j + 8) : Vector256<float>.Zero;
                var a20 = accumulate ? Avx.LoadVector256(c2 + j) : Vector256<float>.Zero;
                var a21 = accumulate ? Avx.LoadVector256(c2 + j + 8) : Vector256<float>.Zero;
                var a30 = accumulate ? Avx.LoadVector256(c3 + j) : Vector256<float>.Zero;
                var a31 = accumulate ? Avx.LoadVector256(c3 + j + 8) : Vector256<float>.Zero;
                var a40 = accumulate ? Avx.LoadVector256(c4 + j) : Vector256<float>.Zero;
                var a41 = accumulate ? Avx.LoadVector256(c4 + j + 8) : Vector256<float>.Zero;
                var a50 = accumulate ? Avx.LoadVector256(c5 + j) : Vector256<float>.Zero;
                var a51 = accumulate ? Avx.LoadVector256(c5 + j + 8) : Vector256<float>.Zero;

                float* bk = b + j;
                for (int kk = 0; kk < k; kk++, bk += ldb)
                {
                    var b0 = Avx.LoadVector256(bk);
                    var b1 = Avx.LoadVector256(bk + 8);
                    var q0 = Vector256.Create(a0[kk]);
                    a00 = Fma.MultiplyAdd(q0, b0, a00); a01 = Fma.MultiplyAdd(q0, b1, a01);
                    var q1 = Vector256.Create(a1[kk]);
                    a10 = Fma.MultiplyAdd(q1, b0, a10); a11 = Fma.MultiplyAdd(q1, b1, a11);
                    var q2 = Vector256.Create(a2[kk]);
                    a20 = Fma.MultiplyAdd(q2, b0, a20); a21 = Fma.MultiplyAdd(q2, b1, a21);
                    var q3 = Vector256.Create(a3[kk]);
                    a30 = Fma.MultiplyAdd(q3, b0, a30); a31 = Fma.MultiplyAdd(q3, b1, a31);
                    var q4 = Vector256.Create(a4[kk]);
                    a40 = Fma.MultiplyAdd(q4, b0, a40); a41 = Fma.MultiplyAdd(q4, b1, a41);
                    var q5 = Vector256.Create(a5[kk]);
                    a50 = Fma.MultiplyAdd(q5, b0, a50); a51 = Fma.MultiplyAdd(q5, b1, a51);
                }

                Avx.Store(c0 + j, a00); Avx.Store(c0 + j + 8, a01);
                Avx.Store(c1 + j, a10); Avx.Store(c1 + j + 8, a11);
                Avx.Store(c2 + j, a20); Avx.Store(c2 + j + 8, a21);
                Avx.Store(c3 + j, a30); Avx.Store(c3 + j + 8, a31);
                Avx.Store(c4 + j, a40); Avx.Store(c4 + j + 8, a41);
                Avx.Store(c5 + j, a50); Avx.Store(c5 + j + 8, a51);
            }
            // One 8-wide column block when n is 8 (mod 16). Unreachable at 64/128; present so
            // an odd head dim degrades in accuracy-preserving fashion instead of writing garbage.
            for (; j + 8 <= n; j += 8)
            {
                var a00 = accumulate ? Avx.LoadVector256(c0 + j) : Vector256<float>.Zero;
                var a10 = accumulate ? Avx.LoadVector256(c1 + j) : Vector256<float>.Zero;
                var a20 = accumulate ? Avx.LoadVector256(c2 + j) : Vector256<float>.Zero;
                var a30 = accumulate ? Avx.LoadVector256(c3 + j) : Vector256<float>.Zero;
                var a40 = accumulate ? Avx.LoadVector256(c4 + j) : Vector256<float>.Zero;
                var a50 = accumulate ? Avx.LoadVector256(c5 + j) : Vector256<float>.Zero;
                float* bk = b + j;
                for (int kk = 0; kk < k; kk++, bk += ldb)
                {
                    var b0 = Avx.LoadVector256(bk);
                    a00 = Fma.MultiplyAdd(Vector256.Create(a0[kk]), b0, a00);
                    a10 = Fma.MultiplyAdd(Vector256.Create(a1[kk]), b0, a10);
                    a20 = Fma.MultiplyAdd(Vector256.Create(a2[kk]), b0, a20);
                    a30 = Fma.MultiplyAdd(Vector256.Create(a3[kk]), b0, a30);
                    a40 = Fma.MultiplyAdd(Vector256.Create(a4[kk]), b0, a40);
                    a50 = Fma.MultiplyAdd(Vector256.Create(a5[kk]), b0, a50);
                }
                Avx.Store(c0 + j, a00); Avx.Store(c1 + j, a10); Avx.Store(c2 + j, a20);
                Avx.Store(c3 + j, a30); Avx.Store(c4 + j, a40); Avx.Store(c5 + j, a50);
            }
        }

        // Ragged row tail: 1-5 rows, 8 columns at a time. Mirrors the hardcoded kernel's tail
        // exactly, including its accumulation order, so bit parity survives any m.
        for (; i < m; i++)
        {
            float* ai = a + (long)i * lda;
            float* ci = c + (long)i * ldc;
            for (int j = 0; j + 8 <= n; j += 8)
            {
                var acc = accumulate ? Avx.LoadVector256(ci + j) : Vector256<float>.Zero;
                float* bk = b + j;
                for (int kk = 0; kk < k; kk++, bk += ldb)
                    acc = Fma.MultiplyAdd(Vector256.Create(ai[kk]), Avx.LoadVector256(bk), acc);
                Avx.Store(ci + j, acc);
            }
        }
    }

    /// <summary>
    /// Computes C[M,64] = A[M,64] * B[64,64], optionally accumulating into C.
    /// B is expected in K-major/transposed-key layout. The 6-row by 2-YMM microkernel mirrors
    /// llama.cpp's AVX2 Flash-attention GEMM shape: 12 accumulators + 2 B vectors + 1 broadcast.
    /// <para>Every dimension and stride is the literal 64 so the JIT can fold them; see
    /// <see cref="GemmF32_6x2"/> for the strided version and why both exist.</para>
    /// </summary>
    public static void GemmF32_64x64_6x2(float* a, float* b, float* c, int m, bool accumulate = false)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
            throw new PlatformNotSupportedException("The 6x2 FP32 microkernel requires AVX2 and FMA.");
        if ((uint)m > 64)
            throw new ArgumentOutOfRangeException(nameof(m));

        int i = 0;
        for (; i + 6 <= m; i += 6)
        {
            for (int j = 0; j < 64; j += 16)
            {
                var a00 = accumulate ? Avx.LoadVector256(c + (i + 0) * 64 + j) : Vector256<float>.Zero;
                var a01 = accumulate ? Avx.LoadVector256(c + (i + 0) * 64 + j + 8) : Vector256<float>.Zero;
                var a10 = accumulate ? Avx.LoadVector256(c + (i + 1) * 64 + j) : Vector256<float>.Zero;
                var a11 = accumulate ? Avx.LoadVector256(c + (i + 1) * 64 + j + 8) : Vector256<float>.Zero;
                var a20 = accumulate ? Avx.LoadVector256(c + (i + 2) * 64 + j) : Vector256<float>.Zero;
                var a21 = accumulate ? Avx.LoadVector256(c + (i + 2) * 64 + j + 8) : Vector256<float>.Zero;
                var a30 = accumulate ? Avx.LoadVector256(c + (i + 3) * 64 + j) : Vector256<float>.Zero;
                var a31 = accumulate ? Avx.LoadVector256(c + (i + 3) * 64 + j + 8) : Vector256<float>.Zero;
                var a40 = accumulate ? Avx.LoadVector256(c + (i + 4) * 64 + j) : Vector256<float>.Zero;
                var a41 = accumulate ? Avx.LoadVector256(c + (i + 4) * 64 + j + 8) : Vector256<float>.Zero;
                var a50 = accumulate ? Avx.LoadVector256(c + (i + 5) * 64 + j) : Vector256<float>.Zero;
                var a51 = accumulate ? Avx.LoadVector256(c + (i + 5) * 64 + j + 8) : Vector256<float>.Zero;

                for (int k = 0; k < 64; k++)
                {
                    var b0 = Avx.LoadVector256(b + k * 64 + j);
                    var b1 = Avx.LoadVector256(b + k * 64 + j + 8);
                    var q0 = Vector256.Create(a[(i + 0) * 64 + k]);
                    a00 = Fma.MultiplyAdd(q0, b0, a00); a01 = Fma.MultiplyAdd(q0, b1, a01);
                    var q1 = Vector256.Create(a[(i + 1) * 64 + k]);
                    a10 = Fma.MultiplyAdd(q1, b0, a10); a11 = Fma.MultiplyAdd(q1, b1, a11);
                    var q2 = Vector256.Create(a[(i + 2) * 64 + k]);
                    a20 = Fma.MultiplyAdd(q2, b0, a20); a21 = Fma.MultiplyAdd(q2, b1, a21);
                    var q3 = Vector256.Create(a[(i + 3) * 64 + k]);
                    a30 = Fma.MultiplyAdd(q3, b0, a30); a31 = Fma.MultiplyAdd(q3, b1, a31);
                    var q4 = Vector256.Create(a[(i + 4) * 64 + k]);
                    a40 = Fma.MultiplyAdd(q4, b0, a40); a41 = Fma.MultiplyAdd(q4, b1, a41);
                    var q5 = Vector256.Create(a[(i + 5) * 64 + k]);
                    a50 = Fma.MultiplyAdd(q5, b0, a50); a51 = Fma.MultiplyAdd(q5, b1, a51);
                }

                Avx.Store(c + (i + 0) * 64 + j, a00); Avx.Store(c + (i + 0) * 64 + j + 8, a01);
                Avx.Store(c + (i + 1) * 64 + j, a10); Avx.Store(c + (i + 1) * 64 + j + 8, a11);
                Avx.Store(c + (i + 2) * 64 + j, a20); Avx.Store(c + (i + 2) * 64 + j + 8, a21);
                Avx.Store(c + (i + 3) * 64 + j, a30); Avx.Store(c + (i + 3) * 64 + j + 8, a31);
                Avx.Store(c + (i + 4) * 64 + j, a40); Avx.Store(c + (i + 4) * 64 + j + 8, a41);
                Avx.Store(c + (i + 5) * 64 + j, a50); Avx.Store(c + (i + 5) * 64 + j + 8, a51);
            }
        }

        for (; i < m; i++)
        {
            for (int j = 0; j < 64; j += 8)
            {
                var acc = accumulate ? Avx.LoadVector256(c + i * 64 + j) : Vector256<float>.Zero;
                for (int k = 0; k < 64; k++)
                    acc = Fma.MultiplyAdd(Vector256.Create(a[i * 64 + k]),
                        Avx.LoadVector256(b + k * 64 + j), acc);
                Avx.Store(c + i * 64 + j, acc);
            }
        }
    }

    public static void SoftmaxInPlace(float* x, int size)
    {
        if (Avx2.IsSupported && Fma.IsSupported && size >= 8)
        {
            // Pass 1: find max
            var maxV = Vector256.Create(float.NegativeInfinity);
            int i = 0;
            for (; i + 8 <= size; i += 8)
                maxV = Avx.Max(maxV, Avx.LoadVector256(x + i));
            float max = HMax256(maxV);
            for (; i < size; i++)
                if (x[i] > max) max = x[i];

            // Pass 2: exp(x - max) and sum.
            // docs/1-correctness/bugstofix.md (ModelCompatibility.cs:461, deepseek2 investigation): two real,
            // previously-unaudited discrepancies vs ggml's actual softmax
            // (ggml_vec_soft_max_f32, ggml-cpu/vec.cpp) fixed together here -- both matter because
            // this exact function computes the MoE router's probabilities, the operation the
            // router-margin diagnostic (see the entry above) showed is chronically near-tied.
            // (1) ggml accumulates `sum` in double (ggml_float), one 8-wide chunk's horizontal sum
            // added into the running double at a time -- this engine's `sumV` stayed float32,
            // lane-parallel across the whole vector with one final hsum (the same class of gap
            // already fixed for RMSNorm and the Q2_K dot product). (2) ggml's vectorized exp
            // (ggml_v_expf) is its own specific range-reduction/polynomial implementation --
            // bit-manipulation exponent trick, Cody-Waite two-constant reduction, a 5-term
            // polynomial with ggml's own literal coefficients -- not a generic exp approximation,
            // and this engine's ExpApprox256 was an independently-derived 7-term Taylor-style
            // polynomial with different coefficients. Two different (both individually reasonable)
            // exp approximations do not round identically per element. GgmlExpf256 below is a
            // faithful port of ggml_v_expf's AVX2 fast path (the only path realistic softmax
            // inputs reach: x <= 0 always here, since x-max is subtracted first) -- see its own
            // doc comment for the ultra-rare-input caveat this specifically does not handle.
            var maxBcast = Vector256.Create(max);
            double sum = 0;
            i = 0;
            for (; i + 8 <= size; i += 8)
            {
                var v = Avx.Subtract(Avx.LoadVector256(x + i), maxBcast);
                var e = GgmlExpf256(v);
                Avx.Store(x + i, e);
                sum += (double)HSum256(e);
            }
            for (; i < size; i++)
            {
                x[i] = MathF.Exp(x[i] - max);
                sum += (double)x[i];
            }

            // Pass 3: normalize
            var invSum = Vector256.Create((float)(1.0 / sum));
            i = 0;
            for (; i + 8 <= size; i += 8)
                Avx.Store(x + i, Avx.Multiply(Avx.LoadVector256(x + i), invSum));
            float invSumS = (float)(1.0 / sum);
            for (; i < size; i++)
                x[i] *= invSumS;
        }
        else
        {
            float max = float.NegativeInfinity;
            for (int i = 0; i < size; i++)
                if (x[i] > max) max = x[i];
            float sum = 0;
            for (int i = 0; i < size; i++)
            {
                x[i] = MathF.Exp(x[i] - max);
                sum += x[i];
            }
            float inv = 1.0f / sum;
            for (int i = 0; i < size; i++) x[i] *= inv;
        }
    }

    /// <summary>
    /// Replaces <paramref name="x"/> with exp(x - max) and returns the unnormalised sum.
    /// This is the online-softmax building block: unlike <see cref="SoftmaxInPlace"/>, it does
    /// not divide by the sum because the caller still has to merge it with earlier tiles.
    /// </summary>
    /// <summary>
    /// docs/1-correctness/bugstofix.md (ModelCompatibility.cs:461, deepseek2 investigation): this is the
    /// Flash-64 online-softmax building block for tiled attention, a different accumulation
    /// STRATEGY from <see cref="SoftmaxInPlace"/> (per-tile sum merged into a running float
    /// accumulator via `runningSum*rescale + tileSum` in ForwardPass.Attention.cs, not one single
    /// double sum over the whole row) -- that tiling/merge design is this codebase's own, not a
    /// port of ggml's flash-attention, so full order-matching isn't achievable here without a
    /// larger redesign of the merge itself (tracked as a known, separate, NOT-yet-done gap; the
    /// caller's <c>RunningSum</c> stays float32). What IS fixed here, narrowly and safely: the exp
    /// approximation now matches ggml's real <c>ggml_v_expf</c> (<see cref="GgmlExpf256"/>) instead
    /// of the independently-derived <see cref="ExpApprox256"/>, for the same reason as
    /// <see cref="SoftmaxInPlace"/> -- consistency with the rest of the audit, at no extra
    /// precision cost (per-tile sum is still returned as float32, matching this function's
    /// pre-existing contract with its caller).
    /// </summary>
    public static float ExpMinusMaxSumInPlace(float* x, int size, float max)
    {
        if (Avx2.IsSupported && Fma.IsSupported && size >= 8)
        {
            var maxV = Vector256.Create(max);
            var sumV = Vector256<float>.Zero;
            int i = 0;
            for (; i + 8 <= size; i += 8)
            {
                var e = GgmlExpf256(Avx.Subtract(Avx.LoadVector256(x + i), maxV));
                Avx.Store(x + i, e);
                sumV = Avx.Add(sumV, e);
            }

            float sum = HSum256(sumV);
            for (; i < size; i++)
            {
                x[i] = MathF.Exp(x[i] - max);
                sum += x[i];
            }
            return sum;
        }

        float scalarSum = 0f;
        for (int i = 0; i < size; i++)
        {
            x[i] = MathF.Exp(x[i] - max);
            scalarSum += x[i];
        }
        return scalarSum;
    }

    /// <summary>Scales a row in place and returns its maximum value.</summary>
    public static float ScaleAndMaxF32InPlace(float* x, int size, float scale)
    {
        if (Avx.IsSupported && size >= 8)
        {
            var scaleV = Vector256.Create(scale);
            var maxV = Vector256.Create(float.NegativeInfinity);
            int i = 0;
            for (; i + 8 <= size; i += 8)
            {
                var value = Avx.Multiply(Avx.LoadVector256(x + i), scaleV);
                Avx.Store(x + i, value);
                maxV = Avx.Max(maxV, value);
            }

            float max = HMax256(maxV);
            for (; i < size; i++)
            {
                x[i] *= scale;
                max = MathF.Max(max, x[i]);
            }
            return max;
        }

        float scalarMax = float.NegativeInfinity;
        for (int i = 0; i < size; i++)
        {
            x[i] *= scale;
            scalarMax = MathF.Max(scalarMax, x[i]);
        }
        return scalarMax;
    }

    /// <summary>
    /// In-place element-wise sigmoid: x[i] = 1 / (1 + exp(-x[i])).
    /// Used for Llama-4 MoE router gating.
    /// </summary>
    public static void SigmoidInPlace(float* x, int size)
    {
        if (Fma.IsSupported && size >= 8)
        {
            var one = Vector256.Create(1.0f);
            int i = 0;
            for (; i + 8 <= size; i += 8)
            {
                var v = Avx.LoadVector256(x + i);
                var negV = Avx.Subtract(Vector256<float>.Zero, v);
                var expNeg = ExpApprox256(negV);
                var sig = Avx.Divide(one, Avx.Add(one, expNeg));
                Avx.Store(x + i, sig);
            }
            for (; i < size; i++)
                x[i] = 1.0f / (1.0f + MathF.Exp(-x[i]));
        }
        else
        {
            for (int i = 0; i < size; i++)
                x[i] = 1.0f / (1.0f + MathF.Exp(-x[i]));
        }
    }

    // ================================================================
    //  Fused SiLU(gate) * up  (AVX2)
    // ================================================================

    /// <summary>
    /// docs/1-correctness/bugstofix.md (ModelCompatibility.cs:461, deepseek2 investigation): ggml's real SiLU
    /// (<c>ggml_v_silu</c>, examples/ggml/src/ggml-cpu/vec.h) is <c>x / (1 + ggml_v_expf(-x))</c> --
    /// a single divide of the ORIGINAL x by the sum, not a reciprocal-then-multiply -- and runs on
    /// every token of every layer's FFN (dense and MoE experts alike), a much wider tensor than
    /// the router's logits. Switched to <see cref="GgmlExpf256"/> (matching <see cref="SoftmaxInPlace"/>'s
    /// reasoning) and to a direct divide, matching ggml's exact expression shape instead of the
    /// mathematically-equivalent-but-not-identically-rounding reciprocal-multiply this used before.
    /// </summary>
    /// <summary>
    /// Gated ReLU: <c>gate[i] = max(gate[i], 0) * up[i]</c>, llama.cpp's LLM_FFN_RELU with a gate (SmallThinker's routed experts).
    /// Scalar on purpose: the reference is ggml_relu(gate) * up, with no approximation.
    /// </summary>
    public static void ReluMul(float* gate, float* up, int size)
    {
        int i = 0;
        if (Avx.IsSupported)
            for (; i <= size - 8; i += 8)
                Avx.Store(gate + i, Avx.Multiply(Avx.Max(Avx.LoadVector256(gate + i), Vector256<float>.Zero), Avx.LoadVector256(up + i)));
        for (; i < size; i++)
        {
            float g = gate[i];
            gate[i] = (g > 0f ? g : 0f) * up[i];
        }
    }

    public static void SiLuMul(float* gate, float* up, int size)
    {
        if (Avx2.IsSupported && Fma.IsSupported && size >= 8)
        {
            var one = Vector256.Create(1.0f);
            int i = 0;
            for (; i + 8 <= size; i += 8)
            {
                var g = Avx.LoadVector256(gate + i);
                var u = Avx.LoadVector256(up + i);
                // silu(g) = g / (1 + exp(-g))
                var negG = Avx.Subtract(Vector256<float>.Zero, g);
                var expNg = GgmlExpf256(negG);
                var silu = Avx.Divide(g, Avx.Add(one, expNg));
                Avx.Store(gate + i, Avx.Multiply(silu, u));
            }
            for (; i < size; i++)
            {
                float g = gate[i];
                gate[i] = g / (1.0f + MathF.Exp(-g)) * up[i];
            }
        }
        else
        {
            for (int i = 0; i < size; i++)
            {
                float g = gate[i];
                gate[i] = g / (1.0f + MathF.Exp(-g)) * up[i];
            }
        }
    }

    // ================================================================
    //  Fused GELU-tanh(gate) * up   (AVX2 + scalar fallback)
    // ================================================================

    /// <summary>
    /// Fused tanh-approximate GELU on <paramref name="gate"/> multiplied by
    /// <paramref name="up"/>, written to <paramref name="outp"/>:
    /// <c>outp[i] = gelu_tanh(gate[i]) * up[i]</c> where
    /// <c>gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))</c>.
    /// Used by Gemma-style models (Gemma 4 FFN activation).
    /// </summary>
    public static void GeluTanhMul(float* gate, float* up, float* outp, int n)
    {
        // sqrt(2/π) ≈ 0.7978845608028654
        const float kAlpha = 0.7978845608028654f;
        const float kBeta = 0.044715f;

        if (Fma.IsSupported && n >= 8)
        {
            var half = Vector256.Create(0.5f);
            var one = Vector256.Create(1.0f);
            var two = Vector256.Create(2.0f);
            var alpha = Vector256.Create(kAlpha);
            var beta = Vector256.Create(kBeta);
            // Clamp 2*inner before exp so |inner|>~10 (e.g. ~ ±20 gate inputs from a
            // wide-dim trunk like Gemma 4) doesn't overflow ExpApprox256 to inf and
            // cascade to (inf-1)/(inf+1)=NaN. Safe range for float32 exp is ~[-88, 88];
            // |2*inner|>20 already saturates tanh to ±1 well within float precision.
            var clampHi = Vector256.Create(20.0f);
            var clampLo = Vector256.Create(-20.0f);
            int i = 0;
            for (; i + 8 <= n; i += 8)
            {
                var g = Avx.LoadVector256(gate + i);
                var u = Avx.LoadVector256(up + i);
                // inner = alpha * (g + beta * g^3) = alpha * g * (1 + beta * g^2)
                var g2 = Avx.Multiply(g, g);
                var inner = Avx.Multiply(alpha,
                    Avx.Multiply(g, Fma.MultiplyAdd(beta, g2, one)));
                // tanh(inner) via (exp(2x) - 1) / (exp(2x) + 1)
                var twoInner = Avx.Max(clampLo, Avx.Min(clampHi, Avx.Multiply(two, inner)));
                var e2x = ExpApprox256(twoInner);
                var tanh = Avx.Divide(Avx.Subtract(e2x, one), Avx.Add(e2x, one));
                // 0.5 * g * (1 + tanh) * u
                var gelu = Avx.Multiply(half, Avx.Multiply(g, Avx.Add(one, tanh)));
                Avx.Store(outp + i, Avx.Multiply(gelu, u));
            }
            for (; i < n; i++)
            {
                float gs = gate[i];
                float inner = kAlpha * (gs + kBeta * gs * gs * gs);
                outp[i] = 0.5f * gs * (1.0f + MathF.Tanh(inner)) * up[i];
            }
        }
        else
        {
            GeluTanhMul_Scalar(gate, up, outp, n);
        }
    }

    /// <summary>
    /// Scalar reference for <see cref="GeluTanhMul"/> used by parity tests.
    /// Uses <see cref="MathF.Tanh"/> directly (no exp approximation).
    /// </summary>
    internal static void GeluTanhMul_Scalar(float* gate, float* up, float* outp, int n)
    {
        const float kAlpha = 0.7978845608028654f;
        const float kBeta = 0.044715f;
        for (int i = 0; i < n; i++)
        {
            float gs = gate[i];
            float inner = kAlpha * (gs + kBeta * gs * gs * gs);
            outp[i] = 0.5f * gs * (1.0f + MathF.Tanh(inner)) * up[i];
        }
    }

    /// <summary>
    /// Vectorized Tanh-approximate GELU: <c>output[i] = 0.5*x[i]*(1 + tanh(sqrt(2/pi) * (x[i] + 0.044715*x[i]^3)))</c>.
    /// Uses AVX2 + Fma with <see cref="ExpApprox256"/> when supported. Safe for in-place use (<c>output == input</c>).
    /// </summary>
    public static void GeluF32(float* output, float* input, int n)
    {
        const float kAlpha = 0.7978845608028654f;
        const float kBeta = 0.044715f;

        if (Fma.IsSupported && n >= 8)
        {
            var half = Vector256.Create(0.5f);
            var one = Vector256.Create(1.0f);
            var two = Vector256.Create(2.0f);
            var alpha = Vector256.Create(kAlpha);
            var beta = Vector256.Create(kBeta);
            var clampHi = Vector256.Create(20.0f);
            var clampLo = Vector256.Create(-20.0f);
            int i = 0;
            for (; i + 8 <= n; i += 8)
            {
                var g = Avx.LoadVector256(input + i);
                var g2 = Avx.Multiply(g, g);
                var inner = Avx.Multiply(alpha,
                    Avx.Multiply(g, Fma.MultiplyAdd(beta, g2, one)));
                var twoInner = Avx.Max(clampLo, Avx.Min(clampHi, Avx.Multiply(two, inner)));
                var e2x = ExpApprox256(twoInner);
                var tanh = Avx.Divide(Avx.Subtract(e2x, one), Avx.Add(e2x, one));
                var gelu = Avx.Multiply(half, Avx.Multiply(g, Avx.Add(one, tanh)));
                Avx.Store(output + i, gelu);
            }
            for (; i < n; i++)
            {
                float v = input[i];
                float inner = kAlpha * (v + kBeta * v * v * v);
                output[i] = 0.5f * v * (1f + MathF.Tanh(inner));
            }
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                float v = input[i];
                float inner = kAlpha * (v + kBeta * v * v * v);
                output[i] = 0.5f * v * (1f + MathF.Tanh(inner));
            }
        }
    }

    /// <summary>
    /// Tanh-approximate GELU applied in place: <c>x[i] = 0.5*x[i]*(1 + tanh(sqrt(2/pi) *
    /// (x[i] + 0.044715*x[i]^3)))</c>. Same constants as <see cref="GeluTanhMul_Scalar"/>
    /// (verified against <c>ggml_gelu_f32</c>); used by GPT-NeoX/Pythia's non-gated FFN,
    /// which has no separate gate tensor to fuse the multiply against.
    /// </summary>
    public static void GeluInPlace(float* x, int n) => GeluF32(x, x, n);

    /// <summary><see cref="GeluInPlace(float*, int)"/> over any number of values, on all threads when there are many.</summary>
    public static void GeluInPlace(Span<float> x) => InPieces(x, &GeluInPlace);

    /// <summary>SiLU (Swish): <c>x / (1 + exp(-x))</c>, on all threads when there are many values.</summary>
    public static void SiluInPlace(Span<float> x) => InPieces(x, &SiluInPlace);

    private static void SiluInPlace(float* x, int n)
    {
        int i = 0;
        if (Fma.IsSupported)
        {
            var one = Vector256.Create(1f);
            for (; i + 8 <= n; i += 8)
            {
                var v = Avx.LoadVector256(x + i);
                Avx.Store(x + i, v / (one + ExpApprox256(-v)));
            }
        }
        for (; i < n; i++) x[i] /= 1f + MathF.Exp(-x[i]);
    }

    /// <summary>Mish: <c>x * tanh(ln(1 + exp(x)))</c>, on all threads when there are many values. With e = exp(x) the tanh is 1 - 2 / (e (e + 2) + 2).</summary>
    public static void MishInPlace(Span<float> x) => InPieces(x, &MishInPlace);

    private static void MishInPlace(float* x, int n)
    {
        int i = 0;
        if (Fma.IsSupported)
        {
            var one = Vector256.Create(1f); var two = Vector256.Create(2f);
            for (; i + 8 <= n; i += 8)
            {
                var v = Avx.LoadVector256(x + i);
                var e = ExpApprox256(v);
                Avx.Store(x + i, v * (one - two / Fma.MultiplyAdd(e, e + two, two)));
            }
        }
        for (; i < n; i++) x[i] *= MathF.Tanh(MathF.Log(1f + MathF.Exp(x[i])));
    }

    /// <summary>Runs a function of single values over all of them, in pieces on all threads when there are many. The result does not depend on the pieces.</summary>
    internal static void InPieces(Span<float> x, delegate*<float*, int, void> body)
    {
        const int piece = 16384;
        int n = x.Length;
        fixed (float* start = x)
        {
            float* values = start;
            if (n < 4 * piece) body(values, n);
            else TakeTurns((n + piece - 1) / piece, i => body(values + i * piece, Math.Min(piece, n - i * piece)));
        }
    }

    /// <summary>
    /// "Quick" GELU (sigmoid/logistic approximation): <c>x * sigmoid(1.702*x)</c>. Distinct from
    /// <see cref="GeluInPlace"/>'s tanh approximation -- NOT interchangeable, they diverge by a
    /// measurable margin away from x=0. Ported from ggml's <c>ggml_geglu_quick</c>/
    /// <c>ggml_gelu_quick</c>, used by <c>FFN_GELU_QUICK</c> (llama.cpp <c>tools/mtmd/clip.cpp</c>'s
    /// default FFN activation for a mmproj that declares neither <c>use_gelu</c> nor
    /// <c>use_silu</c> metadata -- e.g. Gemma 4 E4B's <c>gemma4v</c> ViT).
    /// </summary>
    public static void GeluQuickInPlace(float* x, int n)
    {
        const float kAlpha = 1.702f;
        for (int i = 0; i < n; i++)
        {
            float v = x[i];
            x[i] = v / (1f + MathF.Exp(-kAlpha * v));
        }
    }

    /// <summary>
    /// ReLU-squared activation, applied in place: <c>x[i] = max(0, x[i])^2</c>. Ported from
    /// llama.cpp's <c>LLM_FFN_RELU_SQR</c> handling (<c>llama-graph.cpp</c>: <c>ggml_relu</c> then
    /// <c>ggml_sqr</c>) — JAIS-2's non-gated FFN activation, used in place of GELU
    /// (GPT-NeoX/Falcon/GPT-2) or xIELU (Apertus) for that architecture's plain
    /// up -> activation -> down shape.
    /// </summary>
    public static void ReluSqrInPlace(float* x, int n)
    {
        for (int i = 0; i < n; i++)
        {
            float v = MathF.Max(0f, x[i]);
            x[i] = v * v;
        }
    }

    // ================================================================
    //  xIELU activation (scalar) — Apertus non-gated FFN
    // ================================================================

    /// <summary>
    /// xIELU activation, applied in place: <c>x[i] = alphaP*x[i]^2 + beta*x[i]</c> for
    /// <c>x[i] &gt; 0</c>, else <c>alphaN*(expm1(min(x[i],eps)) - x[i]) + beta*x[i]</c>. Ported
    /// from llama.cpp's <c>op_xielu</c> (<c>ggml/src/ggml-cpu/unary-ops.cpp</c>) — the reference
    /// this was checked against for Apertus, whose FFN has no gate projection at all (plain
    /// up → xIELU → down, unlike the SiLU/GELU paths which multiply against a second gate
    /// tensor). <paramref name="alphaN"/>/<paramref name="alphaP"/>/<paramref name="beta"/>/
    /// <paramref name="eps"/> are per-layer GGUF metadata values (<c>xielu.alpha_n</c> etc.),
    /// not architecture-wide constants. Scalar only: correctness first, per this project's
    /// standing priority (breadth over throughput) — a SIMD form is a follow-up, not a
    /// prerequisite, same as the IQ-quant dequantizers.
    /// </summary>
    public static void XieluInPlace(float* x, int n, float alphaN, float alphaP, float beta, float eps)
    {
        for (int i = 0; i < n; i++)
        {
            float v = x[i];
            x[i] = v > 0f
                ? alphaP * v * v + beta * v
                : alphaN * (MathF.Exp(MathF.Min(v, eps)) - 1f - v) + beta * v;
        }
    }

    // ================================================================
    //  Final-logit softcap (AVX2 + scalar)
    // ================================================================

    /// <summary>
    /// Apply <c>x[i] = tanh(x[i] / cap) * cap</c> in place. Used for the
    /// Gemma 4 final-logit softcap (cap=30) to clip extreme logits while
    /// preserving a smooth gradient near the boundary.
    /// </summary>
    public static void SoftcapInPlace(float* x, int n, float cap)
    {
        if (Fma.IsSupported && n >= 8)
        {
            var one = Vector256.Create(1.0f);
            var two = Vector256.Create(2.0f);
            var capV = Vector256.Create(cap);
            var invCap = Vector256.Create(1.0f / cap);
            // Clamp 2*arg before exp so an extreme pre-softcap logit doesn't overflow
            // ExpApprox256 to inf. |2*arg|>20 already saturates tanh to ±1 well within
            // float precision so the clamp is invisible to the final cap*tanh result.
            var clampHi = Vector256.Create(20.0f);
            var clampLo = Vector256.Create(-20.0f);
            int i = 0;
            for (; i + 8 <= n; i += 8)
            {
                var v = Avx.LoadVector256(x + i);
                var arg = Avx.Multiply(v, invCap);
                // tanh(arg) = (exp(2*arg) - 1) / (exp(2*arg) + 1)
                var twoArg = Avx.Max(clampLo, Avx.Min(clampHi, Avx.Multiply(two, arg)));
                var e2x = ExpApprox256(twoArg);
                var tanh = Avx.Divide(Avx.Subtract(e2x, one), Avx.Add(e2x, one));
                Avx.Store(x + i, Avx.Multiply(tanh, capV));
            }
            for (; i < n; i++)
                x[i] = MathF.Tanh(x[i] / cap) * cap;
        }
        else
        {
            for (int i = 0; i < n; i++)
                x[i] = MathF.Tanh(x[i] / cap) * cap;
        }
    }

    // ================================================================
    //  Add in-place (AVX2)
    // ================================================================

    public static void AddInPlace(float* dst, float* src, int size)
    {
        if (Avx.IsSupported)
        {
            int i = 0;
            for (; i + 8 <= size; i += 8)
                Avx.Store(dst + i, Avx.Add(Avx.LoadVector256(dst + i), Avx.LoadVector256(src + i)));
            for (; i < size; i++) dst[i] += src[i];
        }
        else
        {
            for (int i = 0; i < size; i++) dst[i] += src[i];
        }
    }

    /// <summary>Multiply every element of <paramref name="x"/> by a scalar.</summary>
    public static void ScaleInPlace(float* x, float scale, int size)
    {
        if (Avx.IsSupported)
        {
            var sv = Vector256.Create(scale);
            int i = 0;
            for (; i + 8 <= size; i += 8)
                Avx.Store(x + i, Avx.Multiply(Avx.LoadVector256(x + i), sv));
            for (; i < size; i++) x[i] *= scale;
        }
        else
        {
            for (int i = 0; i < size; i++) x[i] *= scale;
        }
    }

    /// <summary>Weighted accumulate in-place: dst[i] += weight * src[i].</summary>
    public static void WeightedAddInPlace(float* dst, float* src, float weight, int size)
    {
        if (Fma.IsSupported && size >= 8)
        {
            var wv = Vector256.Create(weight);
            int i = 0;
            for (; i + 8 <= size; i += 8)
                Avx.Store(dst + i, Fma.MultiplyAdd(wv, Avx.LoadVector256(src + i), Avx.LoadVector256(dst + i)));
            for (; i < size; i++)
                dst[i] += weight * src[i];
        }
        else
        {
            for (int i = 0; i < size; i++)
                dst[i] += weight * src[i];
        }
    }

    // ================================================================
    //  RoPE (precomputed sin/cos, SIMD rotation)
    // ================================================================

    /// <summary>
    /// Apply RoPE using precomputed cos/sin tables (avoids recomputing trig 48× per token).
    /// </summary>
    public static void ApplyRoPECached(float* x, float* cosTab, float* sinTab, int numHeads, int headDim)
    {
        int halfDim = headDim / 2;
        for (int h = 0; h < numHeads; h++)
        {
            float* head = x + h * headDim;
            if (Avx.IsSupported && halfDim >= 4)
            {
                int i = 0;
                for (; i + 4 <= halfDim; i += 4)
                {
                    var v = Avx.LoadVector256(head + 2 * i);
                    var c = Vector256.Create(cosTab[i], cosTab[i], cosTab[i + 1], cosTab[i + 1],
                                             cosTab[i + 2], cosTab[i + 2], cosTab[i + 3], cosTab[i + 3]);
                    var s = Vector256.Create(sinTab[i], sinTab[i], sinTab[i + 1], sinTab[i + 1],
                                             sinTab[i + 2], sinTab[i + 2], sinTab[i + 3], sinTab[i + 3]);
                    var swapped = Avx.Shuffle(v, v, 0b10_11_00_01);
                    var signMask = Vector256.Create(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
                    var result = Fma.MultiplyAdd(v, c, Avx.Multiply(swapped, Avx.Multiply(s, signMask)));
                    Avx.Store(head + 2 * i, result);
                }
                for (; i < halfDim; i++)
                {
                    float x0 = head[2 * i], x1 = head[2 * i + 1];
                    head[2 * i] = x0 * cosTab[i] - x1 * sinTab[i];
                    head[2 * i + 1] = x0 * sinTab[i] + x1 * cosTab[i];
                }
            }
            else
            {
                for (int i = 0; i < halfDim; i++)
                {
                    float x0 = head[2 * i], x1 = head[2 * i + 1];
                    head[2 * i] = x0 * cosTab[i] - x1 * sinTab[i];
                    head[2 * i + 1] = x0 * sinTab[i] + x1 * cosTab[i];
                }
            }
        }
    }

    /// <summary>
    /// "Normal" (GPT-J-style interleaved) RoPE with PARTIAL rotation. Rotates only the first
    /// <paramref name="ropeDim"/> dims of each head as consecutive pairs (2i, 2i+1); dims
    /// [ropeDim, headDim) pass through unchanged. GLM4 (non-multimodal) is the first user:
    /// LLAMA_ROPE_TYPE_NORM with rope.dimension_count=64, headDim=128 — confirmed against
    /// llama_model_rope_type()'s LLM_ARCH_GLM4 case in llama-model.cpp. The plain
    /// (non-partial) ApplyRoPECached above has no ropeDim awareness at all, so a model whose
    /// RopeDim &lt; headDim needs this instead — mirrors ApplyRoPECachedNeoxPartial below,
    /// just for the interleaved pairing instead of the NEOX halfDim-offset one.
    /// </summary>
    public static void ApplyRoPECachedPartial(
        float* x, float* cosTab, float* sinTab,
        int numHeads, int headDim, int ropeDim)
    {
        if (ropeDim <= 0 || (ropeDim & 1) != 0)
            throw new ArgumentException("ropeDim must be a positive even number", nameof(ropeDim));
        if (ropeDim > headDim)
            throw new ArgumentException("ropeDim must be <= headDim", nameof(ropeDim));
        int halfRope = ropeDim / 2;
        for (int h = 0; h < numHeads; h++)
        {
            float* head = x + h * headDim;
            for (int i = 0; i < halfRope; i++)
            {
                float x0 = head[2 * i], x1 = head[2 * i + 1];
                head[2 * i] = x0 * cosTab[i] - x1 * sinTab[i];
                head[2 * i + 1] = x0 * sinTab[i] + x1 * cosTab[i];
            }
            // Dims [ropeDim, headDim) pass through unchanged — nothing to do.
        }
    }

    /// <summary>
    /// NEOX-style RoPE (used by Qwen, Phi, Gemma, Falcon, etc.):
    /// rotates dim pair (i, i + headDim/2) instead of consecutive (2i, 2i+1).
    /// </summary>
    public static void ApplyRoPECachedNeox(float* x, float* cosTab, float* sinTab, int numHeads, int headDim)
    {
        int halfDim = headDim / 2;
        for (int h = 0; h < numHeads; h++)
        {
            float* head = x + h * headDim;
            int i = 0;
            if (Avx.IsSupported)
            {
                for (; i + 8 <= halfDim; i += 8)
                {
                    var x0 = Avx.LoadVector256(head + i);
                    var x1 = Avx.LoadVector256(head + i + halfDim);
                    var c = Avx.LoadVector256(cosTab + i);
                    var s = Avx.LoadVector256(sinTab + i);
                    var r0 = Fma.MultiplySubtract(x0, c, Avx.Multiply(x1, s));
                    var r1 = Fma.MultiplyAdd(x0, s, Avx.Multiply(x1, c));
                    Avx.Store(head + i, r0);
                    Avx.Store(head + i + halfDim, r1);
                }
            }
            for (; i < halfDim; i++)
            {
                float x0 = head[i], x1 = head[i + halfDim];
                head[i] = x0 * cosTab[i] - x1 * sinTab[i];
                head[i + halfDim] = x0 * sinTab[i] + x1 * cosTab[i];
            }
        }
    }

    /// <summary>
    /// NEOX-style RoPE with PARTIAL rotation. Rotates only the first <paramref name="ropeDim"/>
    /// dims of each head; dims <c>[ropeDim, headDim)</c> pass through unchanged.
    ///
    /// Pair convention: for each head and <c>i ∈ [0, ropeDim/2)</c>, the pair
    /// <c>(x[i], x[i + ropeDim/2])</c> is rotated by <c>(cosTab[i], sinTab[i])</c>.
    /// Both <paramref name="cosTab"/> and <paramref name="sinTab"/> must point at the
    /// per-position slice of a table sized with <c>BuildRopeTable(..., ropeDim, theta)</c>
    /// (i.e. <c>ropeDim/2</c> entries).
    ///
    /// Matches llama.cpp's <c>ggml_compute_forward_rope_flt</c> NEOX path with
    /// <c>n_dims=ropeDim</c>: the tail dims are passed through (see ggml ops.cpp:
    /// "fill the remain channels with data from src tensor").
    /// </summary>
    /// <remarks>
    /// Used by hybrid models with partial RoPE (notably qwen35moe: ropeDim=64, headDim=256).
    /// The scalar inner loop is sufficient for the small ropeDim/2 typical for these models;
    /// SIMD on the partial path is a future optimization.
    /// </remarks>
    public static void ApplyRoPECachedNeoxPartial(
        float* x, float* cosTab, float* sinTab,
        int heads, int headDim, int ropeDim)
    {
        if (ropeDim <= 0 || (ropeDim & 1) != 0)
            throw new ArgumentException("ropeDim must be a positive even number", nameof(ropeDim));
        if (ropeDim > headDim)
            throw new ArgumentException("ropeDim must be <= headDim", nameof(ropeDim));
        int halfRope = ropeDim / 2;
        for (int h = 0; h < heads; h++)
        {
            float* head = x + h * headDim;
            for (int i = 0; i < halfRope; i++)
            {
                float x0 = head[i];
                float x1 = head[i + halfRope];
                head[i]            = x0 * cosTab[i] - x1 * sinTab[i];
                head[i + halfRope] = x0 * sinTab[i] + x1 * cosTab[i];
            }
            // Dims [ropeDim, headDim) pass through unchanged — nothing to do.
        }
    }

    public static void ApplyRoPE(float* x, int position, int numHeads, int headDim, float theta)
    {
        int halfDim = headDim / 2;

        // Precompute cos/sin tables (shared across all heads)
        float* cosTab = stackalloc float[halfDim];
        float* sinTab = stackalloc float[halfDim];
        for (int i = 0; i < halfDim; i++)
        {
            float freq = 1.0f / MathF.Pow(theta, 2.0f * i / headDim);
            float angle = position * freq;
            cosTab[i] = MathF.Cos(angle);
            sinTab[i] = MathF.Sin(angle);
        }

        // Apply rotation to all heads
        // Interleaved pairs: rotate (x[2i], x[2i+1])
        // Reinterpret as pairs and apply rotation using cos/sin tables
        for (int h = 0; h < numHeads; h++)
        {
            float* head = x + h * headDim;

            if (Avx.IsSupported && halfDim >= 4)
            {
                // Process 4 pairs (8 floats) at a time
                int i = 0;
                for (; i + 4 <= halfDim; i += 4)
                {
                    // Load 8 consecutive floats: (x0,x1, x2,x3, x4,x5, x6,x7)
                    var v = Avx.LoadVector256(head + 2 * i);
                    var c = Vector256.Create(cosTab[i], cosTab[i], cosTab[i + 1], cosTab[i + 1],
                                             cosTab[i + 2], cosTab[i + 2], cosTab[i + 3], cosTab[i + 3]);
                    var s = Vector256.Create(sinTab[i], sinTab[i], sinTab[i + 1], sinTab[i + 1],
                                             sinTab[i + 2], sinTab[i + 2], sinTab[i + 3], sinTab[i + 3]);

                    // Even elements (x0, x2, x4, x6) and odd elements (x1, x3, x5, x7)
                    // x0' = x0*cos - x1*sin,  x1' = x0*sin + x1*cos
                    // Shuffle to get (x1,x0, x3,x2, x5,x4, x7,x6)
                    var swapped = Avx.Shuffle(v, v, 0b10_11_00_01);
                    // Signs: (-sin, sin, -sin, sin, ...) for even positions,
                    //        (cos, cos, cos, cos, ...) already correct
                    // Actually: result = v*cos + swapped * (-sin_even, sin_odd, ...)
                    var signMask = Vector256.Create(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
                    var sFlipped = Avx.Multiply(s, signMask);
                    var result = Fma.MultiplyAdd(v, c, Avx.Multiply(swapped, sFlipped));
                    Avx.Store(head + 2 * i, result);
                }
                // Scalar remainder
                for (; i < halfDim; i++)
                {
                    float x0 = head[2 * i];
                    float x1 = head[2 * i + 1];
                    head[2 * i] = x0 * cosTab[i] - x1 * sinTab[i];
                    head[2 * i + 1] = x0 * sinTab[i] + x1 * cosTab[i];
                }
            }
            else
            {
                for (int i = 0; i < halfDim; i++)
                {
                    float x0 = head[2 * i];
                    float x1 = head[2 * i + 1];
                    head[2 * i] = x0 * cosTab[i] - x1 * sinTab[i];
                    head[2 * i + 1] = x0 * sinTab[i] + x1 * cosTab[i];
                }
            }
        }
    }

    /// <summary>
    /// Precompute RoPE cos/sin tables for all positions [0, maxSeqLen).
    /// cosOut and sinOut must each point to maxSeqLen * (headDim / 2) floats.
    /// </summary>
    public static void BuildRopeTable(float* cosOut, float* sinOut, int maxSeqLen, int headDim, float theta)
        => BuildRopeTable(cosOut, sinOut, maxSeqLen, headDim, theta, null);

    /// <summary>
    /// Variant accepting a per-pair frequency factor array (e.g. Gemma 4
    /// <c>rope_freqs.weight</c> for global layers). When non-null, the raw
    /// inverse frequency is divided by <c>freqFactors[i]</c> for pair i,
    /// so a factor of 1e30 zeros out the rotation for that pair (identity).
    /// </summary>
    public static void BuildRopeTable(float* cosOut, float* sinOut, int maxSeqLen, int headDim, float theta, float* freqFactors)
    {
        int halfDim = headDim / 2;
        float* freqs = stackalloc float[halfDim];
        for (int i = 0; i < halfDim; i++)
        {
            float inv = 1.0f / MathF.Pow(theta, 2.0f * i / headDim);
            if (freqFactors != null) inv /= freqFactors[i];
            freqs[i] = inv;
        }

        for (int p = 0; p < maxSeqLen; p++)
        {
            float* c = cosOut + (long)p * halfDim;
            float* s = sinOut + (long)p * halfDim;
            for (int i = 0; i < halfDim; i++)
            {
                float angle = p * freqs[i];
                c[i] = MathF.Cos(angle);
                s[i] = MathF.Sin(angle);
            }
        }
    }

    /// <summary>
    /// Precompute YaRN-scaled RoPE cos/sin tables for all positions [0, maxSeqLen). Reference:
    /// rope_yarn / rope_yarn_corr_dims / ggml_rope_cache_init in llama.cpp's ggml-cpu/ops.cpp
    /// (MIT-licensed, itself citing https://github.com/jquesnelle/yarn). cosOut/sinOut must each
    /// point to maxSeqLen * (headDim / 2) floats, matching <see cref="BuildRopeTable"/>'s layout
    /// so either can back the same lookup table.
    ///
    /// <para>Degenerates to plain <see cref="BuildRopeTable"/> when <paramref name="freqScale"/> is
    /// 1 and <paramref name="extFactor"/> is 0 (ramp_mix never applies, theta stays the
    /// unscaled extrapolated angle, mscale stays attnFactor) -- callers don't need a separate
    /// "is YaRN active" branch at the call site, just correct (1, 0, 1) defaults when a model has
    /// no rope.scaling metadata.</para>
    /// </summary>
    /// <param name="attnFactor">Baseline magnitude scale (llama.cpp default 1.0 absent an explicit
    /// {arch}.rope.scaling.attn_factor key). NOT the same as ModelHyperparams.RopeYarnLogMul's
    /// separate attention-softmax-only correction (see ModelGraph.cs) -- this one is baked into
    /// the cos/sin table itself.</param>
    public static void BuildYarnRopeTable(float* cosOut, float* sinOut, int maxSeqLen, int headDim,
        float theta, int origCtxLen, float freqScale, float extFactor, float attnFactor,
        float betaFast = 32f, float betaSlow = 1f)
    {
        int halfDim = headDim / 2;
        for (int p = 0; p < maxSeqLen; p++)
            BuildYarnRopeRow(cosOut + (long)p * halfDim, sinOut + (long)p * halfDim, p, headDim,
                theta, origCtxLen, freqScale, extFactor, attnFactor, betaFast, betaSlow);
    }

    /// <summary>
    /// One position's row of <see cref="BuildYarnRopeTable"/> (headDim / 2 cos and sin values), for
    /// forward passes that compute RoPE per decode step instead of holding a full table.
    /// </summary>
    public static void BuildYarnRopeRow(float* c, float* s, int position, int headDim,
        float theta, int origCtxLen, float freqScale, float extFactor, float attnFactor,
        float betaFast = 32f, float betaSlow = 1f)
    {
        int halfDim = headDim / 2;

        // rope_yarn_corr_dim: n_dims * log(n_ctx_orig / (n_rot * 2*PI)) / (2*log(base))
        static float CorrDim(int nDims, int nCtxOrig, float nRot, float b) =>
            nDims * MathF.Log(nCtxOrig / (nRot * 2f * MathF.PI)) / (2f * MathF.Log(b));

        float corrLow = 0f, corrHigh = halfDim * 2f - 1f;
        if (origCtxLen > 0)
        {
            corrLow = MathF.Max(0f, MathF.Floor(CorrDim(headDim, origCtxLen, betaFast, theta)));
            corrHigh = MathF.Min(headDim - 1, MathF.Ceiling(CorrDim(headDim, origCtxLen, betaSlow, theta)));
        }

        float thetaScale = MathF.Pow(theta, -2.0f / headDim);
        float thetaExtrap = position; // theta_base for this position; scaled by thetaScale each step below
        for (int i = 0; i < halfDim; i++)
        {
            float thetaInterp = freqScale * thetaExtrap;
            float thetaFinal = thetaInterp;
            float mscale = attnFactor;
            if (extFactor != 0f)
            {
                // rope_yarn_ramp(low, high, i0) with i0 = 2*i (rope_yarn indexes by the
                // ungrouped dim, this table by the pair index).
                float y = (i - corrLow) / MathF.Max(0.001f, corrHigh - corrLow);
                float rampMix = (1f - MathF.Min(1f, MathF.Max(0f, y))) * extFactor;
                thetaFinal = thetaInterp * (1f - rampMix) + thetaExtrap * rampMix;
                mscale *= 1f + 0.1f * MathF.Log(1f / freqScale);
            }
            c[i] = MathF.Cos(thetaFinal) * mscale;
            s[i] = MathF.Sin(thetaFinal) * mscale;
            thetaExtrap *= thetaScale;
        }
    }

    // ================================================================
    //  Single-row dequantization (for embedding lookup)
    // ================================================================

    /// <summary>
    /// Dequantize a single row from a quantized 2D tensor.
    /// rowData points to (cols/blockSize)*bytesPerBlock bytes.
    /// </summary>
    public static void DequantRow(byte* rowData, float* output, int cols, DType dtype)
    {
        Dequantize.ToFloat32(
            new ReadOnlySpan<byte>(rowData, (cols / DTypeInfo.BlockSize(dtype)) * DTypeInfo.BytesPerBlock(dtype)),
            new Span<float>(output, cols),
            dtype, cols);
    }

    // ================================================================
    //  Helpers
    // ================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HSum256(Vector256<float> v)
    {
        var hi = Avx.ExtractVector128(v, 1);
        var lo = v.GetLower();
        var sum = Sse.Add(lo, hi);
        sum = Sse.Add(sum, Sse.MoveHighToLow(sum, sum));
        sum = Sse.AddScalar(sum, Sse.Shuffle(sum, sum, 1));
        return sum.ToScalar();
    }

    /// <summary>Horizontal sum of a Vector256&lt;int&gt; to a single int (exact, no FP).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HSumI32_256(Vector256<int> v)
    {
        var lo = v.GetLower();
        var hi = Avx.ExtractVector128(v, 1);
        var s = Sse2.Add(lo, hi);
        s = Sse2.Add(s, Sse2.Shuffle(s, 0x4E)); // [2,3,0,1]
        s = Sse2.Add(s, Sse2.Shuffle(s, 0xB1)); // [1,0,3,2]
        return s.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HMax256(Vector256<float> v)
    {
        var hi = Avx.ExtractVector128(v, 1);
        var lo = v.GetLower();
        var m = Sse.Max(lo, hi);
        m = Sse.Max(m, Sse.MoveHighToLow(m, m));
        m = Sse.Max(m, Sse.Shuffle(m, m, 1));
        return m.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HalfToFloat(byte lo, byte hi)
    {
        ushort bits = (ushort)(lo | (hi << 8));
        return HalfConv.ToFloat(bits);
    }

    // ================================================================
    //  Q4_K 8-row repack (perf-loop iteration 39) — the layout that lets a
    //  single AVX2 load hold 8 bytes from each of 4 weight ROWS, so one
    //  maddubs covers 8 elements x 4 rows and four of them chain into a
    //  32-element sub-block. Ported from llama.cpp's block_q4_Kx8
    //  (ggml/src/ggml-cpu/repack.cpp, make_block_q4_Kx8).
    // ================================================================

    /// <summary>Bytes per repacked group of 8 Q4_K rows, one 256-element super-block deep.</summary>
    public const int Q4Kx8BlockBytes = 32 + 32 + 128 + 1024;   // d[8], dmin[8], sc/mn, qs

    /// <summary>
    /// Repack 8 consecutive Q4_K weight rows into the interleaved <c>block_q4_Kx8</c> form.
    ///
    /// <para>Layout, per 256-element super-block (<see cref="Q4Kx8BlockBytes"/> bytes):
    /// <list type="bullet">
    /// <item><c>float d[8]</c> at 0 — the 8 rows' super-block scales.</item>
    /// <item><c>float dmin[8]</c> at 32.</item>
    /// <item><c>byte sc[64]</c> at 64 then <c>byte mn[64]</c> at 128 — the 6-bit scales/mins
    /// ALREADY DECODED, laid out sub-block-major as <c>[subblock 0..7][row 0..7]</c>. llama.cpp
    /// keeps them re-bit-packed and unpacks inside the kernel; decoding here instead removes
    /// <c>GetScaleMinK4</c> from the hot loop entirely and lets the kernel fetch 8 rows' scales
    /// for one sub-block as a single 8-byte read.</item>
    /// <item><c>byte qs[1024]</c> at 192 — the 8 rows' 128 nibble-bytes each, interleaved in
    /// 8-byte round-robin: row0[0..7], row1[0..7], ... row7[0..7], row0[8..15], ...</item>
    /// </list></para>
    ///
    /// <para>.NET note: <c>d</c>/<c>dmin</c> are stored as <c>float</c>, not <c>ggml_half</c>.
    /// C# has no F16C intrinsic, so keeping halves would force a conversion per super-block in the
    /// hot loop; 64 bytes per 1216-byte block is the better trade and is strictly cheaper than
    /// what llama.cpp pays.</para>
    /// </summary>
    /// <param name="src">First of 8 consecutive Q4_K rows.</param>
    /// <param name="dst">Destination, numBlocks x <see cref="Q4Kx8BlockBytes"/> bytes.</param>
    /// <param name="numBlocks">256-element super-blocks per row (cols / 256).</param>
    /// <param name="srcRowStrideBytes">Byte stride between consecutive source rows.</param>
    public static void RepackQ4K8Rows(byte* src, byte* dst, int numBlocks, long srcRowStrideBytes)
    {
        for (int b = 0; b < numBlocks; b++)
        {
            byte* o = dst + (long)b * Q4Kx8BlockBytes;
            float* dOut = (float*)o;
            float* dminOut = (float*)(o + 32);
            byte* scOut = o + 64;
            byte* mnOut = o + 128;
            byte* qsOut = o + 192;   // 32 d + 32 dmin + 64 sc + 64 mn

            for (int r = 0; r < 8; r++)
            {
                byte* x = src + r * srcRowStrideBytes + (long)b * 144;
                dOut[r] = HalfConv.ToFloat(x);
                dminOut[r] = HalfConv.ToFloat(x + 2);

                byte* sc = x + 4;
                for (int j = 0; j < 8; j++)
                {
                    GetScaleMinK4(j, sc, out byte s, out byte m);
                    scOut[j * 8 + r] = s;
                    mnOut[j * 8 + r] = m;
                }
            }

            // 8-byte round-robin interleave of each row's 128 nibble-bytes.
            for (int i = 0; i < 128; i++)
            {
                int srcRow = i & 7;
                int srcOff = (i >> 3) * 8;
                byte* from = src + srcRow * srcRowStrideBytes + (long)b * 144 + 16 + srcOff;
                Buffer.MemoryCopy(from, qsOut + (long)i * 8, 8, 8);
            }
        }
    }


    /// <summary>
    /// AVX2 dot of a repacked 8-row Q4_K group against one Q8_KS-quantized token, producing 8 row
    /// results (perf-loop iteration 40).
    ///
    /// <para><b>Why this is faster than eight row-major dots.</b> The
    /// <see cref="RepackQ4K8Rows"/> interleave puts the ROW dimension in the vector lanes: a
    /// 32-byte load at <c>qs + cg*64 + g*32</c> holds 8 source bytes from each of 4 rows. One
    /// <c>maddubs</c> against the same 8 activation bytes (broadcast 4x via a 64-bit
    /// <c>Vector256.Create</c>) therefore covers 8 elements x 4 rows, and chaining four of them in
    /// int16 covers a full 32-element sub-block for 4 rows at once. A single <c>madd_epi16</c> then
    /// applies each row's 6-bit scale from its own lane and widens to int32 — after which row r of
    /// the group occupies int32 lanes 2r and 2r+1, so the per-row super-block scale <c>d[r]</c> can
    /// be applied lane-wise too.</para>
    ///
    /// <para>Net: ~10 instructions per (sub-block, 4 rows) = 128 MACs, against the row-major path's
    /// 4 instructions per (sub-block, 1 row) = 32 MACs. The remaining <c>cvt</c>+<c>fma</c> per
    /// sub-block is forced by Q8_KS carrying eight activation scales per super-block; Q8_K's single
    /// scale would let the int32 accumulate across all eight sub-blocks instead.</para>
    /// </summary>
    public static void DotQ4Kx8_Q8KS_Avx2(byte* packed, byte* scratch, int numBlocks, float* outRows)
    {
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 32);
        short* bsumsArr = (short*)(scratch + numBlocks * 32 + numBlocks * 256);

        var m0F = Vector256.Create((byte)0x0F);
        // Two row groups of 4: group g covers rows 4g..4g+3.
        var facc0 = Vector256<float>.Zero;
        var facc1 = Vector256<float>.Zero;
        var fmin0 = Vector256<float>.Zero;
        var fmin1 = Vector256<float>.Zero;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* o = packed + (long)b * Q4Kx8BlockBytes;
            float* d = (float*)o;
            float* dmin = (float*)(o + 32);
            byte* scAll = o + 64;
            byte* mnAll = o + 128;
            byte* qs = o + 192;

            float* dSub = dArr + b * 8;
            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            for (int j = 0; j < 8; j++)
            {
                int chunk = j >> 1;
                bool low = (j & 1) == 0;
                byte* scJ = scAll + j * 8;
                byte* mnJ = mnAll + j * 8;
                int bsum = (int)bsums[2 * j] + (int)bsums[2 * j + 1];
                float ds = dSub[j];

                for (int g = 0; g < 2; g++)
                {
                    int r0 = g * 4;
                    var iacc = Vector256<short>.Zero;

                    for (int t = 0; t < 4; t++)
                    {
                        // 4 rows x 8 source bytes for this 8-element slice of the sub-block.
                        var v = Vector256.LoadUnsafe(ref *(qs + (long)(chunk * 4 + t) * 64 + g * 32));
                        var nib = low
                            ? Avx2.And(v, m0F)
                            : Avx2.And(Avx2.ShiftRightLogical(v.AsInt16(), 4).AsByte(), m0F);
                        // The same 8 activation bytes, replicated to all four 64-bit lanes.
                        long actBits = Unsafe.ReadUnaligned<long>(q8 + j * 32 + t * 8);
                        var act = Vector256.Create(actBits).AsSByte();
                        iacc = Avx2.Add(iacc, Avx2.MultiplyAddAdjacent(nib, act));
                    }

                    // Row r of the group sits in int16 lanes 4r..4r+3, so its 6-bit scale is
                    // replicated four times; madd_epi16 then folds pairs into int32 lanes 2r,2r+1.
                    short s0 = scJ[r0], s1 = scJ[r0 + 1], s2 = scJ[r0 + 2], s3 = scJ[r0 + 3];
                    var scaleVec = Vector256.Create(s0, s0, s0, s0, s1, s1, s1, s1,
                                                    s2, s2, s2, s2, s3, s3, s3, s3);
                    var i32 = Avx2.MultiplyAddAdjacent(iacc, scaleVec);

                    // d[r] applied lane-wise (row r -> int32 lanes 2r, 2r+1).
                    float e0 = d[r0], e1 = d[r0 + 1], e2 = d[r0 + 2], e3 = d[r0 + 3];
                    var dVec = Avx.Multiply(Vector256.Create(e0, e0, e1, e1, e2, e2, e3, e3),
                                            Vector256.Create(ds));

                    // Formulated to match DotQ4Kx8_Q8KS_8In TERM FOR TERM, not merely to be
                    // mathematically equal. The driver uses the 8-token kernel for full groups and
                    // this one for the ragged tail, so any difference in association makes a
                    // prompt's result depend on its token count — which through 24 layers amplifies
                    // a 1e-6 kernel difference into a ~0.25 logit difference and breaks
                    // chunked-vs-full prefill equality. Same discipline as the row-major
                    // _8In/_4In/_2In/single family (perf-loop iteration 38).
                    float g0 = dmin[r0] * mnJ[r0], g1 = dmin[r0 + 1] * mnJ[r0 + 1],
                          g2 = dmin[r0 + 2] * mnJ[r0 + 2], g3 = dmin[r0 + 3] * mnJ[r0 + 3];
                    var mRow = Vector256.Create(g0, 0f, g1, 0f, g2, 0f, g3, 0f);
                    var mScale = Vector256.Create(ds * bsum);

                    if (g == 0)
                    {
                        facc0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i32), dVec, facc0);
                        fmin0 = Fma.MultiplyAdd(mRow, mScale, fmin0);
                    }
                    else
                    {
                        facc1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i32), dVec, facc1);
                        fmin1 = Fma.MultiplyAdd(mRow, mScale, fmin1);
                    }
                }
            }
        }

        // Row r of a group = lanes 2r + 2r+1 of that group's accumulator, minus its min term.
        for (int k = 0; k < 4; k++)
        {
            outRows[k] = facc0.GetElement(2 * k) + facc0.GetElement(2 * k + 1) - fmin0.GetElement(2 * k);
            outRows[4 + k] = facc1.GetElement(2 * k) + facc1.GetElement(2 * k + 1) - fmin1.GetElement(2 * k);
        }
    }


    /// <summary>
    /// Repacked 8-row x 8-token Q4_K dot (perf-loop iteration 41) — the fair counterpart to
    /// <see cref="DotQ4K_Q8KS_8In"/>.
    ///
    /// <para>The single-token <see cref="DotQ4Kx8_Q8KS_Avx2"/> amortises the weight decode over 8
    /// ROWS; the existing <c>_8In</c> amortises it over 8 TOKENS. Only a kernel doing both at once
    /// is a like-for-like comparison, which is what this is: the nibble extraction for a
    /// (sub-block, row-group, slice) happens ONCE and feeds eight tokens' <c>maddubs</c>.</para>
    ///
    /// <para>Register pressure is the known risk: 16 float accumulators (8 tokens x 2 row groups)
    /// plus 8 int16 accumulators is 24 live vectors against 16 architectural YMM, so RyuJIT will
    /// spill. Named locals are used rather than arrays because RyuJIT will not keep a
    /// <c>Vector256[]</c> in registers at all. Whether the spill traffic eats the instruction win
    /// is exactly what the benchmark has to answer.</para>
    /// </summary>
    public static void DotQ4Kx8_Q8KS_8In(byte* packed,
        byte* s0, byte* s1, byte* s2, byte* s3, byte* s4, byte* s5, byte* s6, byte* s7,
        int numBlocks, float* outRows)
    {
        float* dArr0 = (float*)s0; sbyte* qs0 = (sbyte*)(s0 + numBlocks * 32); short* bs0 = (short*)(s0 + numBlocks * 32 + numBlocks * 256);
        float* dArr1 = (float*)s1; sbyte* qs1 = (sbyte*)(s1 + numBlocks * 32); short* bs1 = (short*)(s1 + numBlocks * 32 + numBlocks * 256);
        float* dArr2 = (float*)s2; sbyte* qs2 = (sbyte*)(s2 + numBlocks * 32); short* bs2 = (short*)(s2 + numBlocks * 32 + numBlocks * 256);
        float* dArr3 = (float*)s3; sbyte* qs3 = (sbyte*)(s3 + numBlocks * 32); short* bs3 = (short*)(s3 + numBlocks * 32 + numBlocks * 256);
        float* dArr4 = (float*)s4; sbyte* qs4 = (sbyte*)(s4 + numBlocks * 32); short* bs4 = (short*)(s4 + numBlocks * 32 + numBlocks * 256);
        float* dArr5 = (float*)s5; sbyte* qs5 = (sbyte*)(s5 + numBlocks * 32); short* bs5 = (short*)(s5 + numBlocks * 32 + numBlocks * 256);
        float* dArr6 = (float*)s6; sbyte* qs6 = (sbyte*)(s6 + numBlocks * 32); short* bs6 = (short*)(s6 + numBlocks * 32 + numBlocks * 256);
        float* dArr7 = (float*)s7; sbyte* qs7 = (sbyte*)(s7 + numBlocks * 32); short* bs7 = (short*)(s7 + numBlocks * 32 + numBlocks * 256);

        var m0F = Vector256.Create((byte)0x0F);
        var fa0_0 = Vector256<float>.Zero; var fm0_0 = Vector256<float>.Zero;
        var fa0_1 = Vector256<float>.Zero; var fm0_1 = Vector256<float>.Zero;
        var fa0_2 = Vector256<float>.Zero; var fm0_2 = Vector256<float>.Zero;
        var fa0_3 = Vector256<float>.Zero; var fm0_3 = Vector256<float>.Zero;
        var fa0_4 = Vector256<float>.Zero; var fm0_4 = Vector256<float>.Zero;
        var fa0_5 = Vector256<float>.Zero; var fm0_5 = Vector256<float>.Zero;
        var fa0_6 = Vector256<float>.Zero; var fm0_6 = Vector256<float>.Zero;
        var fa0_7 = Vector256<float>.Zero; var fm0_7 = Vector256<float>.Zero;
        var fa1_0 = Vector256<float>.Zero; var fm1_0 = Vector256<float>.Zero;
        var fa1_1 = Vector256<float>.Zero; var fm1_1 = Vector256<float>.Zero;
        var fa1_2 = Vector256<float>.Zero; var fm1_2 = Vector256<float>.Zero;
        var fa1_3 = Vector256<float>.Zero; var fm1_3 = Vector256<float>.Zero;
        var fa1_4 = Vector256<float>.Zero; var fm1_4 = Vector256<float>.Zero;
        var fa1_5 = Vector256<float>.Zero; var fm1_5 = Vector256<float>.Zero;
        var fa1_6 = Vector256<float>.Zero; var fm1_6 = Vector256<float>.Zero;
        var fa1_7 = Vector256<float>.Zero; var fm1_7 = Vector256<float>.Zero;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* o = packed + (long)b * Q4Kx8BlockBytes;
            float* d = (float*)o;
            float* dmin = (float*)(o + 32);
            byte* scAll = o + 64;
            byte* mnAll = o + 128;
            byte* qsW = o + 192;

            float* dS0 = dArr0 + b * 8; sbyte* q0 = qs0 + b * 256; short* bsum0 = bs0 + b * 16;
            float* dS1 = dArr1 + b * 8; sbyte* q1 = qs1 + b * 256; short* bsum1 = bs1 + b * 16;
            float* dS2 = dArr2 + b * 8; sbyte* q2 = qs2 + b * 256; short* bsum2 = bs2 + b * 16;
            float* dS3 = dArr3 + b * 8; sbyte* q3 = qs3 + b * 256; short* bsum3 = bs3 + b * 16;
            float* dS4 = dArr4 + b * 8; sbyte* q4 = qs4 + b * 256; short* bsum4 = bs4 + b * 16;
            float* dS5 = dArr5 + b * 8; sbyte* q5 = qs5 + b * 256; short* bsum5 = bs5 + b * 16;
            float* dS6 = dArr6 + b * 8; sbyte* q6 = qs6 + b * 256; short* bsum6 = bs6 + b * 16;
            float* dS7 = dArr7 + b * 8; sbyte* q7 = qs7 + b * 256; short* bsum7 = bs7 + b * 16;

            for (int j = 0; j < 8; j++)
            {
                int chunk = j >> 1;
                bool low = (j & 1) == 0;
                byte* scJ = scAll + j * 8;
                byte* mnJ = mnAll + j * 8;

                int bsv0 = (int)bsum0[2 * j] + (int)bsum0[2 * j + 1]; float ds0 = dS0[j];
                int bsv1 = (int)bsum1[2 * j] + (int)bsum1[2 * j + 1]; float ds1 = dS1[j];
                int bsv2 = (int)bsum2[2 * j] + (int)bsum2[2 * j + 1]; float ds2 = dS2[j];
                int bsv3 = (int)bsum3[2 * j] + (int)bsum3[2 * j + 1]; float ds3 = dS3[j];
                int bsv4 = (int)bsum4[2 * j] + (int)bsum4[2 * j + 1]; float ds4 = dS4[j];
                int bsv5 = (int)bsum5[2 * j] + (int)bsum5[2 * j + 1]; float ds5 = dS5[j];
                int bsv6 = (int)bsum6[2 * j] + (int)bsum6[2 * j + 1]; float ds6 = dS6[j];
                int bsv7 = (int)bsum7[2 * j] + (int)bsum7[2 * j + 1]; float ds7 = dS7[j];

                for (int g = 0; g < 2; g++)
                {
                    int r0 = g * 4;
                    var ia0 = Vector256<short>.Zero;
                    var ia1 = Vector256<short>.Zero;
                    var ia2 = Vector256<short>.Zero;
                    var ia3 = Vector256<short>.Zero;
                    var ia4 = Vector256<short>.Zero;
                    var ia5 = Vector256<short>.Zero;
                    var ia6 = Vector256<short>.Zero;
                    var ia7 = Vector256<short>.Zero;

                    for (int t = 0; t < 4; t++)
                    {
                        var v = Vector256.LoadUnsafe(ref *(qsW + (long)(chunk * 4 + t) * 64 + g * 32));
                        // Decoded ONCE here, then reused by all eight tokens below.
                        var nib = low
                            ? Avx2.And(v, m0F)
                            : Avx2.And(Avx2.ShiftRightLogical(v.AsInt16(), 4).AsByte(), m0F);
                        int off = j * 32 + t * 8;
                        ia0 = Avx2.Add(ia0, Avx2.MultiplyAddAdjacent(nib, Vector256.Create(Unsafe.ReadUnaligned<long>(q0 + off)).AsSByte()));
                        ia1 = Avx2.Add(ia1, Avx2.MultiplyAddAdjacent(nib, Vector256.Create(Unsafe.ReadUnaligned<long>(q1 + off)).AsSByte()));
                        ia2 = Avx2.Add(ia2, Avx2.MultiplyAddAdjacent(nib, Vector256.Create(Unsafe.ReadUnaligned<long>(q2 + off)).AsSByte()));
                        ia3 = Avx2.Add(ia3, Avx2.MultiplyAddAdjacent(nib, Vector256.Create(Unsafe.ReadUnaligned<long>(q3 + off)).AsSByte()));
                        ia4 = Avx2.Add(ia4, Avx2.MultiplyAddAdjacent(nib, Vector256.Create(Unsafe.ReadUnaligned<long>(q4 + off)).AsSByte()));
                        ia5 = Avx2.Add(ia5, Avx2.MultiplyAddAdjacent(nib, Vector256.Create(Unsafe.ReadUnaligned<long>(q5 + off)).AsSByte()));
                        ia6 = Avx2.Add(ia6, Avx2.MultiplyAddAdjacent(nib, Vector256.Create(Unsafe.ReadUnaligned<long>(q6 + off)).AsSByte()));
                        ia7 = Avx2.Add(ia7, Avx2.MultiplyAddAdjacent(nib, Vector256.Create(Unsafe.ReadUnaligned<long>(q7 + off)).AsSByte()));
                    }

                    short c0 = scJ[r0], c1 = scJ[r0 + 1], c2 = scJ[r0 + 2], c3 = scJ[r0 + 3];
                    var scaleVec = Vector256.Create(c0, c0, c0, c0, c1, c1, c1, c1,
                                                    c2, c2, c2, c2, c3, c3, c3, c3);
                    float e0 = d[r0], e1 = d[r0 + 1], e2 = d[r0 + 2], e3 = d[r0 + 3];
                    var dRow = Vector256.Create(e0, e0, e1, e1, e2, e2, e3, e3);
                    float g0 = dmin[r0] * mnJ[r0], g1 = dmin[r0 + 1] * mnJ[r0 + 1],
                          g2 = dmin[r0 + 2] * mnJ[r0 + 2], g3 = dmin[r0 + 3] * mnJ[r0 + 3];
                    var mRow = Vector256.Create(g0, 0f, g1, 0f, g2, 0f, g3, 0f);

                    if (g == 0)
                    {
                        fa0_0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia0, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds0)), fa0_0);
                        fm0_0 = Fma.MultiplyAdd(mRow, Vector256.Create(ds0 * bsv0), fm0_0);
                        fa0_1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia1, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds1)), fa0_1);
                        fm0_1 = Fma.MultiplyAdd(mRow, Vector256.Create(ds1 * bsv1), fm0_1);
                        fa0_2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia2, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds2)), fa0_2);
                        fm0_2 = Fma.MultiplyAdd(mRow, Vector256.Create(ds2 * bsv2), fm0_2);
                        fa0_3 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia3, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds3)), fa0_3);
                        fm0_3 = Fma.MultiplyAdd(mRow, Vector256.Create(ds3 * bsv3), fm0_3);
                        fa0_4 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia4, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds4)), fa0_4);
                        fm0_4 = Fma.MultiplyAdd(mRow, Vector256.Create(ds4 * bsv4), fm0_4);
                        fa0_5 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia5, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds5)), fa0_5);
                        fm0_5 = Fma.MultiplyAdd(mRow, Vector256.Create(ds5 * bsv5), fm0_5);
                        fa0_6 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia6, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds6)), fa0_6);
                        fm0_6 = Fma.MultiplyAdd(mRow, Vector256.Create(ds6 * bsv6), fm0_6);
                        fa0_7 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia7, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds7)), fa0_7);
                        fm0_7 = Fma.MultiplyAdd(mRow, Vector256.Create(ds7 * bsv7), fm0_7);
                    }
                    else
                    {
                        fa1_0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia0, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds0)), fa1_0);
                        fm1_0 = Fma.MultiplyAdd(mRow, Vector256.Create(ds0 * bsv0), fm1_0);
                        fa1_1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia1, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds1)), fa1_1);
                        fm1_1 = Fma.MultiplyAdd(mRow, Vector256.Create(ds1 * bsv1), fm1_1);
                        fa1_2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia2, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds2)), fa1_2);
                        fm1_2 = Fma.MultiplyAdd(mRow, Vector256.Create(ds2 * bsv2), fm1_2);
                        fa1_3 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia3, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds3)), fa1_3);
                        fm1_3 = Fma.MultiplyAdd(mRow, Vector256.Create(ds3 * bsv3), fm1_3);
                        fa1_4 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia4, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds4)), fa1_4);
                        fm1_4 = Fma.MultiplyAdd(mRow, Vector256.Create(ds4 * bsv4), fm1_4);
                        fa1_5 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia5, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds5)), fa1_5);
                        fm1_5 = Fma.MultiplyAdd(mRow, Vector256.Create(ds5 * bsv5), fm1_5);
                        fa1_6 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia6, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds6)), fa1_6);
                        fm1_6 = Fma.MultiplyAdd(mRow, Vector256.Create(ds6 * bsv6), fm1_6);
                        fa1_7 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(ia7, scaleVec)), Avx.Multiply(dRow, Vector256.Create(ds7)), fa1_7);
                        fm1_7 = Fma.MultiplyAdd(mRow, Vector256.Create(ds7 * bsv7), fm1_7);
                    }
                }
            }
        }

        // outRows is [token][row]: row r of group g lives in int32 lanes 2r/2r+1.
        for (int k = 0; k < 4; k++)
        {
            outRows[0 * 8 + k] = fa0_0.GetElement(2 * k) + fa0_0.GetElement(2 * k + 1) - fm0_0.GetElement(2 * k);
            outRows[0 * 8 + 4 + k] = fa1_0.GetElement(2 * k) + fa1_0.GetElement(2 * k + 1) - fm1_0.GetElement(2 * k);
            outRows[1 * 8 + k] = fa0_1.GetElement(2 * k) + fa0_1.GetElement(2 * k + 1) - fm0_1.GetElement(2 * k);
            outRows[1 * 8 + 4 + k] = fa1_1.GetElement(2 * k) + fa1_1.GetElement(2 * k + 1) - fm1_1.GetElement(2 * k);
            outRows[2 * 8 + k] = fa0_2.GetElement(2 * k) + fa0_2.GetElement(2 * k + 1) - fm0_2.GetElement(2 * k);
            outRows[2 * 8 + 4 + k] = fa1_2.GetElement(2 * k) + fa1_2.GetElement(2 * k + 1) - fm1_2.GetElement(2 * k);
            outRows[3 * 8 + k] = fa0_3.GetElement(2 * k) + fa0_3.GetElement(2 * k + 1) - fm0_3.GetElement(2 * k);
            outRows[3 * 8 + 4 + k] = fa1_3.GetElement(2 * k) + fa1_3.GetElement(2 * k + 1) - fm1_3.GetElement(2 * k);
            outRows[4 * 8 + k] = fa0_4.GetElement(2 * k) + fa0_4.GetElement(2 * k + 1) - fm0_4.GetElement(2 * k);
            outRows[4 * 8 + 4 + k] = fa1_4.GetElement(2 * k) + fa1_4.GetElement(2 * k + 1) - fm1_4.GetElement(2 * k);
            outRows[5 * 8 + k] = fa0_5.GetElement(2 * k) + fa0_5.GetElement(2 * k + 1) - fm0_5.GetElement(2 * k);
            outRows[5 * 8 + 4 + k] = fa1_5.GetElement(2 * k) + fa1_5.GetElement(2 * k + 1) - fm1_5.GetElement(2 * k);
            outRows[6 * 8 + k] = fa0_6.GetElement(2 * k) + fa0_6.GetElement(2 * k + 1) - fm0_6.GetElement(2 * k);
            outRows[6 * 8 + 4 + k] = fa1_6.GetElement(2 * k) + fa1_6.GetElement(2 * k + 1) - fm1_6.GetElement(2 * k);
            outRows[7 * 8 + k] = fa0_7.GetElement(2 * k) + fa0_7.GetElement(2 * k + 1) - fm0_7.GetElement(2 * k);
            outRows[7 * 8 + 4 + k] = fa1_7.GetElement(2 * k) + fa1_7.GetElement(2 * k + 1) - fm1_7.GetElement(2 * k);
        }
    }


    /// <summary>Bytes needed to hold a whole Q4_K matrix in the 8-row repacked form.</summary>
    public static long Q4Kx8PackedBytes(int rows, int cols)
        => (long)(rows / 8) * (cols / 256) * Q4Kx8BlockBytes;

    /// <summary>Whether a matrix shape can use the repacked path at all.</summary>
    public static bool CanRepackQ4Kx8(int rows, int cols)
        => Avx2.IsSupported && Fma.IsSupported && rows % 8 == 0 && cols % 256 == 0 && rows > 0 && cols > 0;

    /// <summary>
    /// Repack a whole row-major Q4_K weight matrix into consecutive 8-row groups. Group g holds
    /// rows 8g..8g+7 and occupies <c>(cols/256) * Q4Kx8BlockBytes</c> bytes.
    /// </summary>
    public static void RepackQ4KMatrix(byte* src, byte* dst, int rows, int cols)
    {
        int numBlocks = cols / 256;
        long bytesPerRow = (long)numBlocks * 144;
        long bytesPerGroup = (long)numBlocks * Q4Kx8BlockBytes;
        int groups = rows / 8;
        Parallel.For(0, groups, g =>
        {
            RepackQ4K8Rows(src + (long)g * 8 * bytesPerRow,
                           dst + (long)g * bytesPerGroup,
                           numBlocks, bytesPerRow);
        });
    }

    /// <summary>
    /// Batched prefill matmul over a repacked Q4_K matrix (perf-loop iteration 42).
    ///
    /// <para>Measured 2.6x over <see cref="DotQ4K_Q8KS_8In"/> at the trunk's Q4_K shape
    /// (cols = 2048) — the row interleave lets one nibble decode feed 4 rows, on top of the
    /// existing 8-token amortisation. Falls back to the caller's path when the shape or ISA does
    /// not qualify.</para>
    ///
    /// <para>Output layout matches <see cref="MatMulBatched"/>: <c>output[token * rows + row]</c>.</para>
    /// </summary>
    /// <summary>
    /// Gate + up over two repacked Q4_K matrices with one shared activation quantisation and one
    /// dispatch (Path 2 only). Bitwise identical to two <see cref="TryMatMulBatchedQ4Kx8"/> calls on
    /// Path 2. Returns false when Path 2 is off or declines; the caller then makes the two calls.
    /// </summary>
    public static bool TryMatMulBatchedQ4Kx8Dual(float* output1, byte* packed1, float* output2, byte* packed2,
        float* input, int batchSize, int rows, int cols)
    {
        if (!CanRepackQ4Kx8(rows, cols) || batchSize < 1 || batchSize > 512) return false;
        return GemmPathConfig.UsePath2 &&
            RepackedGemmPath2.TryMatMulBatchedDual(output1, packed1, output2, packed2, input, batchSize, rows, cols);
    }

    public static bool TryMatMulBatchedQ4Kx8(float* output, byte* packed, float* input,
        int batchSize, int rows, int cols)
    {
        if (!CanRepackQ4Kx8(rows, cols) || batchSize < 1) return false;

        // Path 2 (docs/repack-gemm/port-log.md) is the literal port of llama.cpp's AVX2
        // ggml_gemm_q4_K_8x8_q8_K, and is the DEFAULT since 2026-08-02 (1.83x isolated, 1.11x
        // end-to-end, PPL no worse — see GemmPathConfig.ReadFromEnvironment). STINGRAY_GEMM_PATH=1
        // opts back out. It may decline any shape it does not yet handle, in which case we fall
        // through to Path 1 below — so an incomplete Path 2 can only cost speed, never correctness.
        if (GemmPathConfig.UsePath2 &&
            RepackedGemmPath2.TryMatMulBatched(output, packed, input, batchSize, rows, cols))
            return true;

        return TryMatMulBatchedQ4Kx8Q8KS(output, packed, input, batchSize, rows, cols);
    }

    /// <summary>Repacked Q4_K multiplication using the Q8_KS activation quantization of the row-major path.</summary>
    public static bool TryMatMulBatchedQ4Kx8Q8KS(float* output, byte* packed, float* input,
        int batchSize, int rows, int cols)
    {
        if (!CanRepackQ4Kx8(rows, cols) || batchSize < 1) return false;

        const int MaxChunk = 512;
        if (batchSize > MaxChunk)
        {
            bool ok = true;
            for (int start = 0; start < batchSize; start += MaxChunk)
            {
                int n = Math.Min(MaxChunk, batchSize - start);
                ok &= TryMatMulBatchedQ4Kx8Q8KS(output + (long)start * rows, packed,
                                            input + (long)start * cols, n, rows, cols);
            }
            return ok;
        }

        int numBlocks = cols / 256;
        int scratchPerToken = Q8KSScratchBytes(cols);
        long bytesPerGroup = (long)numBlocks * Q4Kx8BlockBytes;
        int groups = rows / 8;

        byte* scratchBase = (byte*)NativeMemory.Alloc((nuint)((long)scratchPerToken * batchSize));
        try
        {
            if (batchSize >= 4)
                Parallel.For(0, batchSize, n =>
                    QuantizeRowToQ8KS(input + (long)n * cols, cols, scratchBase + (long)n * scratchPerToken));
            else
                for (int n = 0; n < batchSize; n++)
                    QuantizeRowToQ8KS(input + (long)n * cols, cols, scratchBase + (long)n * scratchPerToken);

            Parallel.For(0, groups, g =>
            {
                byte* pk = packed + (long)g * bytesPerGroup;
                int rowBase = g * 8;
                float* tmp = stackalloc float[64];   // 8 tokens x 8 rows

                int t = 0;
                for (; t + 8 <= batchSize; t += 8)
                {
                    byte* a0 = scratchBase + (long)(t + 0) * scratchPerToken;
                    byte* a1 = scratchBase + (long)(t + 1) * scratchPerToken;
                    byte* a2 = scratchBase + (long)(t + 2) * scratchPerToken;
                    byte* a3 = scratchBase + (long)(t + 3) * scratchPerToken;
                    byte* a4 = scratchBase + (long)(t + 4) * scratchPerToken;
                    byte* a5 = scratchBase + (long)(t + 5) * scratchPerToken;
                    byte* a6 = scratchBase + (long)(t + 6) * scratchPerToken;
                    byte* a7 = scratchBase + (long)(t + 7) * scratchPerToken;
                    DotQ4Kx8_Q8KS_8In(pk, a0, a1, a2, a3, a4, a5, a6, a7, numBlocks, tmp);
                    for (int k = 0; k < 8; k++)
                        for (int r = 0; r < 8; r++)
                            output[(long)(t + k) * rows + rowBase + r] = tmp[k * 8 + r];
                }
                // Ragged token tail: the single-token repacked kernel still gets the 8-row win.
                for (; t < batchSize; t++)
                {
                    DotQ4Kx8_Q8KS_Avx2(pk, scratchBase + (long)t * scratchPerToken, numBlocks, tmp);
                    for (int r = 0; r < 8; r++)
                        output[(long)t * rows + rowBase + r] = tmp[r];
                }
            });
        }
        finally
        {
            NativeMemory.Free(scratchBase);
        }
        return true;
    }

    /// <summary>
    /// Reference (scalar) dot of a repacked 8-row group against one Q8_KS-quantized token,
    /// producing 8 row results. Exists to prove the <see cref="RepackQ4K8Rows"/> layout
    /// independently of any vectorised kernel: it walks the interleaved bytes by construction, so
    /// if the layout is wrong this diverges from the row-major path immediately.
    /// </summary>
    public static void DotQ4Kx8_Q8KS_Scalar(byte* packed, byte* scratch, int numBlocks, float* outRows)
    {
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + numBlocks * 32);
        short* bsumsArr = (short*)(scratch + numBlocks * 32 + numBlocks * 256);

        for (int r = 0; r < 8; r++) outRows[r] = 0f;

        for (int b = 0; b < numBlocks; b++)
        {
            byte* o = packed + (long)b * Q4Kx8BlockBytes;
            float* d = (float*)o;
            float* dmin = (float*)(o + 32);
            byte* scAll = o + 64;
            byte* mnAll = o + 128;
            byte* qs = o + 192;

            float* dSub = dArr + b * 8;
            sbyte* q8 = qsArr + b * 256;
            short* bsums = bsumsArr + b * 16;

            for (int j = 0; j < 8; j++)          // sub-block
            {
                int bsum = (int)bsums[2 * j] + (int)bsums[2 * j + 1];
                for (int r = 0; r < 8; r++)
                {
                    int acc = 0;
                    for (int e = 0; e < 32; e++)  // element within the sub-block
                    {
                        // Q4_K element mapping, matching DotQ4K_Q8KS_Avx2: byte qs[chunk*32 + e]
                        // holds element chunk*64+e in its LOW nibble (sub-block 2*chunk) and
                        // element chunk*64+32+e in its HIGH nibble (sub-block 2*chunk+1). So the
                        // nibble half is selected by j & 1, not by j < 4.
                        int chunk = j >> 1;
                        int within = chunk * 32 + e;
                        int chunkIdx = within >> 3;            // which 8-byte interleave chunk
                        int inChunk = within & 7;
                        byte packedByte = qs[(chunkIdx * 8 + r) * 8 + inChunk];
                        int nib = ((j & 1) == 0) ? (packedByte & 0xF) : (packedByte >> 4);
                        acc += nib * q8[j * 32 + e];
                    }
                    outRows[r] += dSub[j] * (d[r] * scAll[j * 8 + r] * acc
                                             - dmin[r] * mnAll[j * 8 + r] * bsum);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GetScaleMinK4(int j, byte* q, out byte scale, out byte min)
    {
        if (j < 4)
        {
            scale = (byte)(q[j] & 63);
            min = (byte)(q[j + 4] & 63);
        }
        else
        {
            scale = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            min = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    /// <summary>Load 8 bytes into a Vector128 for vpmovzxbd.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<byte> LoadBytes8(byte* ptr)
    {
        return Vector128.CreateScalar(Unsafe.ReadUnaligned<long>(ptr)).AsByte();
    }

    /// <summary>
    /// Faithful port of ggml's actual vectorized exp (<c>ggml_v_expf</c>,
    /// examples/ggml/src/ggml-cpu/vec.h, AVX2 branch) -- the "round via magic-constant add" bit
    /// trick for the integer exponent, a two-constant Cody-Waite range reduction, and ggml's own
    /// 5-term minimax polynomial with its own literal coefficients. Deliberately NOT the same
    /// algorithm as <see cref="ExpApprox256"/> (independently-derived Taylor-style polynomial) --
    /// two different, individually-accurate exp approximations do not round identically per
    /// element, which matters here because this feeds softmax (see <see cref="SoftmaxInPlace"/>'s
    /// doc comment).
    ///
    /// <para><b>Extreme-input clamp (FIXED, see docs/audio-review-progress.md's Fish Speech S2
    /// Pro entry).</b> This was previously undocumented as a gap: ggml's real implementation
    /// handles an extreme input range (roughly |x| beyond ~87) with a separate denormal/overflow
    /// correction branch this port omitted, on the assumption that every caller feeds it
    /// <c>x - max</c> (softmax's own max-subtraction, always <c>&lt;= 0</c>) and real model
    /// activations never get remotely close to that threshold. That assumption was FALSE for
    /// Fish Speech S2 Pro: legitimate hidden-state magnitudes reach the thousands by its deep
    /// layers (~1538 by layer 33), and the resulting attention-score spread at layer 34 pushed
    /// some <c>x - max</c> values well past -87. Without a clamp, the magic-constant-add trick
    /// below produces a rounded integer <c>n</c> outside the valid IEEE-754 exponent range
    /// (roughly [-126, 127]); shifting that out-of-range value into the exponent field via
    /// <c>ShiftLeftLogical(..., 23)</c> does not degrade gracefully -- it produces a garbage bit
    /// pattern that reinterprets as NaN or Inf, not the mathematically-correct underflow to 0.
    /// Fixed the same way <see cref="ExpApprox256"/> already does it: clamp <c>x</c> before the
    /// range reduction so <c>n</c> always stays in a range the exponent-shift trick can encode.</para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> GgmlExpf256(Vector256<float> x)
    {
        x = Avx.Max(x, Vector256.Create(-87.0f));
        x = Avx.Min(x, Vector256.Create(88.0f));
        var r = Vector256.Create(12582912.0f);              // 0x1.8p23f
        var log2e = Vector256.Create(1.4426950216293335f);  // 0x1.715476p+0f
        var z = Fma.MultiplyAdd(x, log2e, r);
        var n = Avx.Subtract(z, r);

        var ln2Hi = Vector256.Create(0.693145751953125f);        // 0x1.62e4p-1f
        var ln2Lo = Vector256.Create(0.000001428606765330187f);  // 0x1.7f7d1cp-20f
        var inner = Fma.MultiplyAddNegated(n, ln2Hi, x);
        var b = Fma.MultiplyAddNegated(n, ln2Lo, inner);

        // 2^n via the classic "shift the rounded integer into the exponent field" trick: z's raw
        // bits already encode n in its low mantissa bits (guaranteed by the magic-constant-add
        // round), so shifting left 23 repositions it as an IEEE-754 exponent.
        var e = Avx2.ShiftLeftLogical(z.AsInt32(), 23);
        var k = Avx2.Add(e, Vector256.Create(0x3F800000)).AsSingle(); // + bits of 1.0f

        var u = Avx.Multiply(b, b);
        var c1 = Vector256.Create(0.008247390389442444f);
        var c2 = Vector256.Create(0.04189976677298546f);
        var c3 = Vector256.Create(0.16668395698070526f);
        var c4 = Vector256.Create(0.4999912679195404f);
        var c5 = Vector256.Create(0.9999994039535522f);
        var j = Fma.MultiplyAdd(
            Fma.MultiplyAdd(Fma.MultiplyAdd(c1, b, c2), u, Fma.MultiplyAdd(c3, b, c4)),
            u,
            Avx.Multiply(c5, b));

        return Fma.MultiplyAdd(j, k, k); // k * (j + 1) = 2^n * exp(b) = exp(x)
    }

    /// <summary>
    /// Fast exp approximation for Vector256 using the standard
    /// Cephes-style range reduction + polynomial.
    /// Relative error about 1.5e-7 near zero, about 3e-6 at x = -50 to -70, under 1e-5 on [-87, 5] (measured by ExpKernelsTests).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> ExpApprox256(Vector256<float> x)
    {
        // Clamp to avoid overflow/underflow
        x = Avx.Max(x, Vector256.Create(-87.3365f));
        x = Avx.Min(x, Vector256.Create(88.7228f));

        // t = x / ln(2)
        var t = Avx.Multiply(x, Vector256.Create(1.44269504088896341f));

        // Round to nearest integer
        var ti = Avx.RoundToNearestInteger(t);
        var n = Avx.ConvertToVector256Int32(ti);

        // Fractional part: f = t - round(t)
        var f = Avx.Subtract(t, ti);

        // Polynomial approximation of 2^f on [-0.5, 0.5]
        // Coefficients: Taylor series of 2^x = e^(x·ln2), i.e. (ln2)^k / k!
        var p = Vector256.Create(1.5403530e-4f);
        p = Fma.MultiplyAdd(p, f, Vector256.Create(1.3333558e-3f));
        p = Fma.MultiplyAdd(p, f, Vector256.Create(9.6181291e-3f));
        p = Fma.MultiplyAdd(p, f, Vector256.Create(5.5504109e-2f));
        p = Fma.MultiplyAdd(p, f, Vector256.Create(2.4022651e-1f));
        p = Fma.MultiplyAdd(p, f, Vector256.Create(6.9314718e-1f));
        p = Fma.MultiplyAdd(p, f, Vector256.Create(1.0f));

        // 2^n via IEEE 754 exponent manipulation
        var pow2n = Avx2.ShiftLeftLogical(Avx2.Add(n, Vector256.Create(127)), 23).AsSingle();
        return Avx.Multiply(p, pow2n);
    }

    public static void AttentionSwa(float* q, float* kCache, float* vCache, float* output,
                                   float* scoresScratch, int position, int windowSize,
                                   int headDim, int numHeads, int numKvHeads, int maxSeqLen)
    {
        int startPos = Math.Max(0, position + 1 - windowSize);
        int windowLen = Math.Min(position + 1 - startPos, maxSeqLen);
        if (windowLen <= 0) return;
        float scale = 1.0f / MathF.Sqrt(headDim);

        int headsPerKv = numHeads / numKvHeads;

        for (int h = 0; h < numHeads; h++)
        {
            int kvHead = h / headsPerKv;
            float* qHead = q + (long)h * headDim;
            float* outHead = output + (long)h * headDim;

            float maxScore = float.NegativeInfinity;
            for (int w = 0; w < windowLen; w++)
            {
                int p = (startPos + w) % maxSeqLen;
                float* kPtr = kCache + ((long)p * numKvHeads + kvHead) * headDim;
                float dot = 0f;
                for (int d = 0; d < headDim; d++)
                {
                    dot += qHead[d] * kPtr[d];
                }
                dot *= scale;
                if (scoresScratch != null) scoresScratch[h * windowLen + w] = dot;
                if (dot > maxScore) maxScore = dot;
            }

            float sumExp = 0f;
            for (int w = 0; w < windowLen; w++)
            {
                float s = scoresScratch != null
                    ? scoresScratch[h * windowLen + w]
                    : 0f;
                if (scoresScratch == null)
                {
                    int p = (startPos + w) % maxSeqLen;
                    float* kPtr = kCache + ((long)p * numKvHeads + kvHead) * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += qHead[d] * kPtr[d];
                    s = dot * scale;
                }
                float expVal = MathF.Exp(s - maxScore);
                if (scoresScratch != null) scoresScratch[h * windowLen + w] = expVal;
                sumExp += expVal;
            }

            float invSum = 1.0f / sumExp;
            for (int d = 0; d < headDim; d++) outHead[d] = 0f;

            for (int w = 0; w < windowLen; w++)
            {
                int p = (startPos + w) % maxSeqLen;
                float weight = scoresScratch != null
                    ? scoresScratch[h * windowLen + w] * invSum
                    : 0f;
                if (scoresScratch == null)
                {
                    float* kPtr = kCache + ((long)p * numKvHeads + kvHead) * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += qHead[d] * kPtr[d];
                    weight = MathF.Exp(dot * scale - maxScore) * invSum;
                }

                float* vPtr = vCache + ((long)p * numKvHeads + kvHead) * headDim;
                for (int d = 0; d < headDim; d++)
                {
                    outHead[d] += weight * vPtr[d];
                }
            }
        }
    }
}
