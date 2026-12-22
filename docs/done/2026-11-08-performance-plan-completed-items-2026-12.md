# Completed items split from 2026-11-08-performance-plan.md (2026-12-22)

Finished items moved word for word out of [../4-performance/2026-11-08-performance-plan.md](../4-performance/2026-11-08-performance-plan.md). Open items stay there. Each block notes the section it came from.

> from: ### A10. Expert GEMM for CPU MoE prefill, step 0 (the NLL gate)

### A11. Q4_K decode row kernel: 2-row versus 1-row on the Q8_KS path (opened 2026-11-24)

- **Why:** `MatVecQ4K`'s parallel fast path dispatches row pairs to `DotQ4K_Q8KS_2Row`, and its single-thread path does the same. The 2026-10-30 findings (pickup guide, now in done/) measured the 2-row kernel about 38% slower per row than the 1-row `DotQ4K_Q8KS` on DRAM-sized matrices, and noted the switch to 1-row as a cheap bit-identical lead, untested end to end. Decode is the path that matters on this machine (8 physical threads by default).
- **Claimed:** each row of `DotQ4K_Q8KS_2Row` is bit-identical to `DotQ4K_Q8KS` (the code comments say so). Not yet tested.
- **First step:** (1) per-row microbenchmark with `tools/kernel-bench-cs q4k-dot` (1-row and 2-row against ggml, DRAM-sized shapes), three or more runs; (2) a bit-identity test of the two kernels on random rows; (3) only if (1) and (2) hold: switch the parallel and single-thread fast paths to 1-row, and measure decode on SmolLM2-1.7B Q4_K_M and Qwen2.5-1.5B Q4_K_M at 8 threads, interleaved A/B, equal greedy output.
- **Done when:** the microbenchmark, the bit-identity test and the end-to-end decode numbers are recorded in PerformanceLeague-LOG.md, with the default changed only if it wins on repeat runs with equal output. Otherwise the result is recorded as not worth it.
- **Status 2026-11-24: closed, not worth changing.** Microbenchmark: 1-row is 16 to 19% faster per row at DRAM sizes, not the 38% the 2026-10-30 notes gave; 2-row is slightly faster in cache. Bit identity holds (`DotQ4K2RowBitIdentityTests`, 3 of 3). End to end on the CPU route (SmolLM2-1.7B Q4_K_M, interleaved A/B, identical text in 6 of 6 pairs): 1-row is about 3% slower at the default thread count and about 9% slower at 4 threads, and no different at 16. The default stays on the 2-row kernel and no switch is kept. Full record: [PerformanceLeague-LOG.md](../4-performance/PerformanceLeague-LOG.md), section "Q4_K row kernel, 1-row versus 2-row".

---
