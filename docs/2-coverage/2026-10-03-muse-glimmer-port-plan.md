# Muse-Glimmer port plan (`muse-glimmer`)

> Completed items moved to [done/2026-10-03-muse-glimmer-port-plan-completed-items-2026-10.md](../done/2026-10-03-muse-glimmer-port-plan-completed-items-2026-10.md) on 2026-10-30. This file keeps only open work.

**Status (revised 2026-10-03): ADMITTED, text only, CPU only.** Real-weight verified against llama.cpp (`admit-arch` 8/8, a 3,748-token prompt past the real window, patched-window runs); prefill is about 10x slower than llama.cpp. Vision tower, DFlash and batched prefill for gated models are not done. **Policy was:** port now, prove later. Not admitted, not
advertised until checkpoint-verified (CLAUDE.md rule 14; [ported-families-todo](ported-families-todo.md)); the checkpoint check has now been done. Licence: Apache 2.0 per secondary sources (2026-10-31; the Hub card was not fetched).

## Architecture (text tower)

**Primary references:**
- Hugging Face Transformers `MuseGlimmer` official implementation.
- Upstream llama.cpp `src/models/muse-glimmer.cpp` (204 lines, in local source checkout since pull to `bed0a8566`).
Secondary: TensorSharp `docs/models/muse-glimmer.md`, `Models/MuseGlimmer/`.
Local Stingray oracle: none in current vendored llama.cpp b10306 binaries (requires newer build).

The 30B model: 52 dense layers, `n_embd` 6656, `n_ff` 19968, 32 Q heads / 2 KV heads, head_dim 128, vocab 202048.

### Upstream specification & GGUF conversion semantics

1. **Embedding:**
   `h = rmsnorm_unweighted(embed, eps = 1e-5)`
2. **Layer Schedule (39 SWA + 13 Full/NoPE layers):**
   - SWA layers: `l % 4 < 3` -> layers 0, 1, 2, 4, 5, 6, ..., 48, 49, 50 (39 layers).
   - Full/NoPE layers: `l % 4 == 3` -> layers 3, 7, 11, ..., 47, 51 (13 layers).
   - RoPE runs on SWA layers only; Full layers use NoPE (no rotary embedding).
   - RoPE representation: HF uses rotate-half layout; GGUF conversion unpermutes into GGML NORM/interleaved form. Stingray operates on the converted GGUF representation.
3. **Sliding-Window Attention Boundary:**
   - Window size `n_swa = 2048`.
   - Query at position $p$ sees positions $[\max(0, p - 2047), p]$ (exactly 2048 visible keys including self).
4. **Per-Layer Norm Weights (`weight + 1` conversion folding):**
   - The original architecture uses centered RMSNorm with $(1 + W)$.
   - The llama.cpp conversion script performs `data_torch = data_torch + 1` for all four per-layer norm tensors (`attn_norm`, `attn_post_norm`, `ffn_norm`, `ffn_post_norm`).
   - The GGUF file therefore stores the already-shifted $(1 + W)$ weights; Stingray and llama.cpp evaluate standard RMSNorm directly on the stored tensors.
   - Post-attention and post-FFN norms use hardcoded `post_norm_eps = 1e-8f`.
5. **QK Scaling & Attention Output Gate:**
   - `qk_scale_factor = 3.87f`, standard attention scale $1/\sqrt{128} \approx 0.088388$.
   - GGUF conversion synthesizes `attn_q_norm.weight = 3.87f` and `attn_k_norm.weight = 1.0f`, absorbing the scale directly into the Q norm.
   - Attention output gate: `gate = sigmoid(attn_gate @ pre_attn_normed_x)` before $W_o$:
     `attn_out = Wo @ (attn * gate)`.
6. **Final Output Norm & Logits:**
   - Final `output_norm`: standard weighted RMSNorm (`eps = 1e-5f`), **untouched** by the `+1` conversion shift.
   - Output multiplier: `output_multiplier = 0.19611613513818404f` (stored in `muse-glimmer.logit_scale`).
   - Softcap: 20 (stored in `muse-glimmer.final_logit_softcapping`).
   - Logits computation contract:
     `logits = 20 * tanh((lm_head(output_norm(h)) * 0.19611613513818404) / 20)`.

```
h  = rmsnorm_unweighted(embed, eps = norm_eps)
per layer (52 total: 39 SWA, 13 Full):
  cur = rmsnorm(h, attn_norm)                                  (converted weight already includes +1)
  gate = wqkv_gate @ cur
  q, k, v = build_qkv(cur)
  q = rmsnorm(q, attn_q_norm)                                  (attn_q_norm = 3.87)
  k = rmsnorm(k, attn_k_norm)                                  (attn_k_norm = 1.0)
  if (is_swa): RoPE(q, k, NORM/interleaved)
  attn = causal_attention(q, k, v, scale = 1/sqrt(head_dim), window = 2048 on SWA, none on Full)
  attn_out = Wo @ (attn * sigmoid(gate))
  h1 = h  + rmsnorm(attn_out, post_attention_norm, eps = 1e-8) (converted weight already includes +1)
  h2 = h1 + rmsnorm(SwiGLU(rmsnorm(h1, ffn_norm)), post_ffw_norm, eps = 1e-8)
logits = 20 * tanh((lm_head(rmsnorm(h2, output_norm)) * 0.19611613513818404) / 20)
```

Metadata: `muse-glimmer.attention.sliding_window_pattern` (scalar period 4),
`muse-glimmer.attention.sliding_window` (2048), `muse-glimmer.logit_scale` (0.19611613513818404),
`muse-glimmer.final_logit_softcapping` (20.0).

## Reuse in Stingray

- The cohere2 branch in `ModelGraph` (scalar SWA period, `RopeOnlySwaLayers`).
- QK-norm and sandwich-norm detection from tensor presence (Gemma 4 path).
- `LogitScale` (multiply, cohere2 convention), `FinalLogitSoftcap`, applied in that order.
- NORM RoPE (the non-NeoX default).

## New work

- [x] Prefill (done 2026-12-26, figures in [the 1.5 check](#muse-glimmer-15-checked-2026-12-26)):
  - Note: attention gate `sigmoid(Wgate @ norm_in) * attn` is inherently batchable (standard GEMM).
  - The gate, the norm on the input and the post-norm epsilon are now part of `PrefillCore`.

## Deferred (not in the initial port)

The vision tower (50-layer ViT, 1536 hidden width, merge size 2, erf-GELU, Lanczos-3), DFlash speculative drafter (companion drafter model, explicitly out of scope for initial port), batched prefill GEMM for gated models, and GPU paths.

## Verification (levels as in [ported-families-todo](ported-families-todo.md))

- [ ] **Independent implementation, synthetic (level 3):** the synthetic-GGUF comparison against llama.cpp was never run
   as such; a CPU llama.cpp build at `bed0a8566` now exists (`examples/llama.cpp/llama.cpp/build-ref`), so it is cheap to do. The
   level-4 result below makes it lower priority. **Status 2026-11-08: not run.** The binary loads and reports `bed0a8566`, but
   the synthetic writer in `tests/OpenTail.Stingray.Tests.ForwardPass.Fast/MuseGlimmerSyntheticTests.cs` writes no tokenizer
   metadata, so llama cannot load its file as is. Also unchecked: how to get logits out of the pinned binary
   (`llama-eval-callback.exe` exists in `build-ref/bin`; its options are not confirmed yet). Next: a llama-loadable variant of
   the writer (tokenizer keys, the keys in `src/models/muse-glimmer.cpp`), then one logit comparison.
- [x] **Follow-up (rule 7 performance pass):** wire `attn_gate` and the embedding norm into the batched `PrefillCore` GEMM path.
   Done 2026-12-26, see [the 1.5 check](#muse-glimmer-15-checked-2026-12-26).

**Effort:** port + specification test ~2-4 hours; level-4 text check done 2026-10-03. Remaining:
closeout performance + DRY pass, batched prefill, and admission are separate.

---

## Muse Glimmer 1.5, checked 2026-12-26

`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15,686,273,440 bytes, checksum as on Hugging Face). Same family, same code; the window pattern is written as a list in this file.

- **Perplexity**, first 512 tokens of wiki.test, 255 scored, 0 different token ids: llama.cpp 4.7593 with its default cache and 4.7697 with an exact one, Stingray 4.7774. No word differs from llama.cpp by more than 0.40 (llama.cpp's own two runs: 0.69).
- **Recording** (llama-server `36d818e16`, exact cache): 15 of 16 and 46 of 48. Two of the three misses are near ties. The third (long text, word 2) is outside our tolerance: our gap is 0.127 where llama.cpp's own margin was 0.073. So this file is accepted on its perplexity, not on the recording.
- **Prompts in batches.** 512 tokens took 338 s one at a time and 90 s in batches, with other programs running, and every one of the 511 scores is the same to the last printed digit. LFM3-Omni 2B: 168 s and 15 s, again all 511 scores the same, its golden exact both ways. Spark-X2.6 4B (not admitted; its perplexity of 170 on this text is not explained): 125 s and 27 s, all 511 scores the same. On by default. Trinity (`afmoe`) does not gain: experts with post norms still go one by one.
- **Chat.** The reply showed the model's thoughts and markers as text; they are now kept apart (`c6c8d176`).
- **A long question** (1,390 tokens, greedy): the model copies the text into its thoughts and reached no answer within 300 tokens. llama.cpp `36d818e16` writes the same words over the 160 tokens compared, so this is the model. Its template asks for the highest reasoning strength (512) unless told otherwise.
- **Speed and memory** with other programs running: prompt 7.4 tokens a second over 1,390 tokens, answers 1.6 to 2.5; loaded in 29 s; highest memory 15.5 GB with the mapped file, 0.9 GB without.
- **Template:** `x is sameas false` without brackets is now read (its list of tools). Open: llama.cpp's prompt has a line "Current date: ..." that ours leaves out, because `strftime_now is defined` is false in our template engine; making it true would change the prompts of other families too.
- **Seen on the way:** Trinity's golden (21 of 22, 30 of 32, unchanged since October) no longer passes since the near-tie rule was tightened on 2026-11-29 (`ab551760`): two of its three misses have gaps of 0.13 and 0.15. Open.
- **Not done:** pictures (`mmproj` file), the DFlash drafter, tool calls, the graphics chip.

## Research findings (2026-10-31)

Facts are in [research/2026-10-31-coverage-facts.md](research/2026-10-31-coverage-facts.md).

- **Licence:** secondary sources say Apache 2.0. The Hub card was not fetched, so the licence is recorded here as "per secondary sources". Confirm it on `meta-models/Muse-Glimmer-30B` before any distribution.
- **Size and footprint:** one summary says the BF16 base weights are 59.6 GB, while others say more than 55 GB; quantised footprints are reported as under 20 GB. These conflict, so the disk and RAM numbers in this plan should come from the actual GGUF files.
- **Architecture:** the card describes a ~29.6B dense transformer with a ~1.8B ViT-G/14 perception encoder, which matches the plan's vision-tower deferral.

**Next check:** fetch the model card and the GGUF file list for the licence and the exact sizes.

## CPU vision and 1.5 video, checked 2026-12-29

The 30B and 1.5 30B still-image routes and the 1.5 visual-video route are
admitted on CPU with their matching projectors. Muse-Glimmer 1.0 video,
separate audio, GPU execution and DFlash remain outside this admission.
Video uses bounded MP4 decoding through the operator's ffmpeg/ffprobe and
samples at approximately 2 fps. It does not encode the soundtrack.

The managed tower uses TensorSharp's BSD-3-Clause preprocessing and temporal
sampling as a starting point. The pinned llama.cpp CPU reference is
`ce54623002ad98e7dca6620e43af2a5ca1086a73`, built with BLAS and GPU
backends disabled. The reproducible harness and fixture hashes are in
[the vision reference README](../../tests/OpenTail.Stingray.Tests.Vision/Fixtures/MuseGlimmer/README.md).

| Fixture | Relative RMS | Cosine |
| --- | --- | --- |
| 30B image, six rows | 5.9740% | 0.99822256 |
| 1.5 image, six rows | 3.0863% | 0.99955284 |
| 1.5 video pair, four rows | 3.3610% | 0.99944136 |

The fixtures exercise the projection with synthetic pixels. Both real-weight
HTTP image requests named red and blue. The 1.5 video HTTP request identified
the ordered red then blue frames. Thinking was disabled for these short
acceptance requests. The two image cases passed in 302.1 s, with a combined
test-process peak of 32.47 GiB. The separate video case passed in 100.8 s,
peaking at 16.64 GiB. These are single observed test runs on the Ryzen 7
5700G, including load and inference, and do not establish throughput.

30B: `meta-models/Muse-Glimmer-30B-GGUF@b44f1072cf75e918a1b82a3a17b45c4389b076e7`.
Text SHA-256 `4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e`;
projector SHA-256 `f48b452316f9b213758e8659444029b961a24a07f99a1abb2a9f88b06f7c00c6`.
1.5: `meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6737f6e99751310a7d4c569f21da516aa`.
Text SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`;
projector SHA-256 `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827`.
The model cards declare Apache-2.0. Text and image quantizations are recorded
in the checkpoint inventory and must be paired with the corresponding variant.
