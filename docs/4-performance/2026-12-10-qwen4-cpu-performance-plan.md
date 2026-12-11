# Qwen4-35B-A3B CPU performance plan (2026-12-10)

Goal: Qwen4-35B-A3B (`qwen4exp`, Q4_K_M) on CPU at or past llama.cpp speed, without changing its output.
Owner direction (2026-12-10): performance is the next hill; run the tests in chunks. Qwen 3.8 Flash Next is on the far backlog.

## How it is measured

- Machine: Ryzen 7 5700G (8 cores, 16 threads), 64 GB RAM, no discrete GPU. Model on K:
  (`K:\_other_models\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, 30.6 GiB).
- Stingray: `stingray -m <gguf> -f prompt.txt -n 128 --temp 0 --repeat-penalty 1.0 -g 0 -t 8 --single-turn`.
  The prompt is a 141-token "write a long essay" request. The figures come from the CLI's `Prefill: ... | Decode: ...` line.
- llama.cpp de96f03 (`example\llama.cpp\build\bin`, CPU build): `llama-bench -m <gguf> -p 142 -n 128 -t 8 -r 3 -ngl 0`.
- One engine process at a time, at least 45 GB free RAM. The first run after the model has been evicted is cold
  (page faults from K:), so it is discarded.
- Output check: the run's whole stdout (thinking text included) must be byte-identical to the baseline
  (md5 `4b8479d3a3aad64f45a170629154bfca`). The perplexity check against llama.cpp is in "Accuracy" below.
- Stage profile: `STINGRAY_Q4E_PROFILE=1` prints per-stage times at process exit (opt-in, off by default).

## Accuracy (same day)

- Token ids match llama.cpp after the `qwen4` pre-tokenizer fix (a0d136db).
- On `acc-text-lf.txt` (-c 512), over the same 255 scored targets, llama.cpp gives 4.7630 and Stingray gives 4.8705.

## Baseline (warm, 2026-12-10, before any change)

| Engine | Prefill (tok/s) | Decode (tok/s) |
|---|---|---|
| llama.cpp de96f03 | 45.98 +/- 2.25 | 6.67 +/- 2.41 |
| Stingray 1c0d32de | 5.8 | 6.2 |

Stage profile, warm, two runs (269 tokens each, 160 ms per token):

| Stage | ms/token | Share |
|---|---|---|
| HC mix (hyper-connection low-rank mixes, 80 per token) | 60.7 | 38% |
| Routed MoE (8 of 256 experts) | 37.4 | 23% |
| GDN mixer (30 layers) | 35.1 | 22% |
| QSA mixer (10 layers) | 14.1 | 9% |
| Output logits (per token that needs them) | 6.1 | 4% |
| Shared expert | 4.5 | 3% |
| PLE (warm; 16 rows per token from the 10.7 GiB IQ4_NL table) | 0.8 | 0.5% |

The cold run showed PLE at 164 ms per token. That cost is page faults on the n-gram table, not compute.

### Correction (same day): llama.cpp decode was under-measured

The 6.67 +/- 2.41 tok/s decode figure above came from the K: copy while its pages were not all resident (note the
spread). On the bartowski Q4_K_M (`C:\_models\qwen4-bartowski\Qwen4-35B-A3B-Q4_K_M.gguf`, 34.7 GiB, 41 blocks
including the nextn layer), warm, the owner's standard is llama.cpp at `-t 12`:

| Engine | Threads | Prefill (tok/s) | Decode (tok/s) |
|---|---|---|---|
| llama.cpp de96f03 | 12 | 59.71 +/- 0.24 | 10.40 +/- 0.32 |
| Stingray (layer-major prefill build) | 12 | 15.1 / 15.2 | 7.9 / 7.5 |
| Stingray (layer-major prefill build) | 8 | 14.2 / 14.3 | 7.9 / 8.0 |

So llama.cpp decodes about 30% faster and prefills about 4x faster. The statements below that Stingray decode is
ahead of llama.cpp are withdrawn.

## Items

- [x] Prefill skips the output projection for every token except the last. 5.8 -> 6.2 tok/s prefill; output identical.
- [x] Opt-in stage profiler (`STINGRAY_Q4E_PROFILE=1`).
- [x] HC mix: the low-rank down/up projections ran single-threaded F32 dot loops over weights dequantised to F32
  (about 16 MB read per mix). The rows are now split across threads, keeping each row's dot and each output's
  summation order, so the result stays bit-identical (unit test `GatedResidual_Mix_Parallel_IsBitIdenticalToSerialReference`).
  Measured, two warm runs each: prefill 6.2 -> 7.1/7.2 tok/s, decode 6.2 -> 7.3/7.3 tok/s, HC mix 60.7 -> 38.3 ms per
  token, output md5 unchanged.
- [x] HC mix numerics: `RoundActivations` rounded to the Q8 grid for every HC tensor, including the BF16 ones.
  The stored-weight path fixed this.
- [x] HC mix on the stored Q8_0/BF16 weights (`Qwen4ExpGatedResidual.MixStored`), with the activation rounded as
  ggml does per weight type: Q8_0 blocks for Q8_0, BF16 for BF16. `STINGRAY_Q4E_HC_F32=1` restores the F32 path
  for A/B runs. Warm run: prefill 7.8 tok/s, decode 8.1 tok/s, HC mix 38.3 -> 22.7 ms per token.
  This also closed the accuracy gap. On the same 255 targets, with 0 token mismatches, llama.cpp scores 4.7630,
  Stingray before this change 4.8705 and Stingray now **4.7517** (mean per-token NLL difference -0.0024, median 0).
  The old path rounded the activations of the BF16 `hc_ffn_*` / `output_hc_*` matmuls to the Q8 grid. Greedy text
  changes slightly: one word in the thinking, and the plan list diverges at line 8.
  New baseline md5 `876fcc5353b78e4df50adcbb206c8a42`.
- [x] Layer-major prefill (`Qwen4ExpForwardPass.PrefillLayerMajor`, chunks of 128, `STINGRAY_Q4E_PREFILL_CHUNK`).
  The HC mixes, the mixer input and output projections, and the routed and shared experts run for the whole chunk
  through `MultiTokenMatVec`. That kernel uses the same per-row dot kernels as `SimdKernels.MatVec`, so the result
  is bit-identical to token-by-token prefill (36+ bit-identity unit tests). The GDN recurrence, QSA attention and PLE
  stay per token. Routed experts run in parallel across experts; an A/B over three runs gave routed-MoE time
  3.3-5.8 s parallel against 6.0-7.5 s serial. `STINGRAY_Q4E_PREFILL_TOKEN=1` restores token-by-token prefill.
  The batching adapter (server path) uses it through `PrefillSequence`.
  - K: copy, -t 8: prefill 7.8 -> 15.9 tok/s, text md5 unchanged.
  - With the 4-token dot kernels (`DotQ8_0_Q8_0_4In`, `DotQ4K_Q8KS_4In`, both pinned bit-identical to the single dot),
    bartowski at -t 12: prefill 15.2 -> 17.7 / 20.7 / 19.3 tok/s, text unchanged. Another session's `dotnet test`
    (4 testhost processes) was running during these runs, so the figures are noisy.
  - Kernel coding (MultiTokenMatVec and its tests) was delegated to a Haiku coder, and its diff was reviewed.
    The forward-pass restructure was written in the main session, because it needed the bit-exactness context.
- [x] Tried, no gain, removed: decode MoE with all experts' gate/up in one dispatch and the downs in another (24 -> 2
  or 3 dispatches per layer). Bit-identical, but decode stayed at 7.5-8.0 tok/s on bartowski. `STINGRAY_CPU_POOL=spin`:
  8.2 against about 7.9, within noise. Decode is not limited by dispatch overhead.
- [ ] Prefill, remaining gap to llama.cpp (59.7 tok/s at -t 12). Prefill-only profile on bartowski (58.5 ms/token):
  routed MoE 21.3, GDN mixer 14.6, HC mix 11.8, QSA 7.0, shared 2.2. Next: 8-token Q4_K kernel
  (`DotQ4K_Q8KS_8In`, check its bit-identity test first), Q6_K experts (bartowski has some) in MultiTokenMatVec,
  and tiling the token loop inside row blocks for the routed experts.
- [x] MultiTokenMatVec: Q6_K and the 8-token Q4_K dot (d4c07bf3). Prefill 21.0 / 20.5 tok/s, text unchanged.
- [x] QSA attention heads in parallel; score rows moved off the stack, which also fixes a stack overflow at long
  context (4c13d607). QSA attention 5.5 -> 2.4 ms per token; decode 8.0 -> 8.6-8.8 tok/s; text unchanged.
- [ ] Decode, remaining gap (llama.cpp 10.4 tok/s at -t 12). Decode-heavy profile (39-token prompt, 200 generated,
  about 105 ms per token): routed experts 29.5 (about 1 G Q4_K weights per token, compute-bound in the Q4_K x Q8KS
  dot: 8 float FMAs per 256-value block against ggml's one), GDN 31 (about 1 GB of Q8_0 per token, near
  bandwidth), HC mix 17.5, logits 10.7, QSA 10, shared 4.
  - [x] Owner decision made into a setting (rule 2026-12-10): `STINGRAY_Q4E_Q4K_Q8K=1` gives Q4_K matvecs with
    ggml's Q8_K activation (`Q4KQ8KKernels`, an instruction-for-instruction port of ggml_vec_dot_q4_K_q8_K).
    Speed shows no difference from the default Q8_KS (decode 8.0-8.1 against 8.2), so the default stays Q8_KS.
    So the routed experts are not limited by the per-32 float FMAs, and the cause of their ~29 ms is still open.
    - [ ] Its perplexity on the fixed model (after b81ce026) is not measured yet.
  - [x] HC mix: GatedCollapse split across threads, bit-identical (default text unchanged).
- [x] **Accuracy bug on the bartowski file, fixed (b81ce026).** Stingray ran the in-file MTP block (blk.40,
  block_count 41, nextn_predict_layers 1) as a 41st trunk layer. Perplexity was 13.69 against llama.cpp's 4.7031.
  After the fix (trunk = block_count - nextn_predict_layers, as llama.cpp's n_layer()) it is 4.7136, with 0 token
  mismatches and a median per-token difference of 0. Earlier bartowski Stingray timings therefore ran one layer
  too many. After the fix, -t 12: prefill 23.3 / 22.1, decode 8.7 / 8.5 tok/s.
- [ ] GDN mixer and routed MoE decode: profile the parts (projection matvecs against the recurrence and scalar
  loops) before changing anything.
- [ ] Jinja: the chat template uses the `sort` filter, which Stingray passes through unchanged (warning at load).
  Check whether the rendered prompt differs from llama.cpp's for tool calls. Correctness, not speed.
