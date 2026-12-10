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

## Items

- [x] Prefill skips the output projection for every token except the last. 5.8 -> 6.2 tok/s prefill; output identical.
- [x] Opt-in stage profiler (`STINGRAY_Q4E_PROFILE=1`).
- [x] HC mix: the low-rank down/up projections ran single-threaded F32 dot loops over weights dequantised to F32
  (about 16 MB read per mix). The rows are now split across threads, keeping each row's dot and each output's
  summation order, so the result stays bit-identical (unit test `GatedResidual_Mix_Parallel_IsBitIdenticalToSerialReference`).
  Measured, two warm runs each: prefill 6.2 -> 7.1/7.2 tok/s, decode 6.2 -> 7.3/7.3 tok/s, HC mix 60.7 -> 38.3 ms per
  token, output md5 unchanged. Decode is now ahead of llama.cpp's 6.67.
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
- [ ] Batched prefill: run the layers layer-major over the whole prompt, as `ForwardImageChunk` does. Batch the
  HC mixes, the GDN/QSA projections and the shared expert as matmuls, and the routed experts through
  `MoeBatchedExperts`. The GDN recurrence and QSA attention stay per token. This is the main prefill gap (8x).
  Gate: per-token NLL within noise of the token-by-token path on `acc-text-lf.txt`, and greedy text identical or
  the first divergence explained.
- [ ] GDN mixer and routed MoE decode: profile the parts (projection matvecs against the recurrence and scalar
  loops) before changing anything.
- [ ] Jinja: the chat template uses the `sort` filter, which Stingray passes through unchanged (warning at load).
  Check whether the rendered prompt differs from llama.cpp's for tool calls. Correctness, not speed.
