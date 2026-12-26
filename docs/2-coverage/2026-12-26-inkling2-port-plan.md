# Inkling 2 Mini (`inkling2_loop`) port plan (2026-12-26)

Dmitri's target list of 26 December: Flint, Inkling 2 Mini, Muse Glimmer 1.5. This is the plan for the second one. Status: **in work, not admitted**.

- Checkpoint: `lmstudio-community/Inkling-2-Mini-GGUF` @ `23c938b028945d4b0fa9f71fb603b5cd1a683e71`, `Inkling-2-Mini-Q4_K_M.gguf`, SHA-256 `dac3702abcb5684cbcb1fbd148d94b2d531283be974630ac61964d194db483de`, in `E:\_models\llm\inkling-2-mini\`.
- Reference: llama.cpp `src/models/inkling2.cpp` and `inkling2-loop.cpp`, read at `5fb05ec`; programs built from `3a4d304` (processor, no BLAS).
- Target: text on the processor. Pictures, the DSpark drafter and the graphics chip are not part of it.

## What the model is

24 layers of width 2304, 24 query heads and 8 key/value heads of 128, 128 experts of which 8 answer, vocabulary 200058 (padded to 201024). Layers 6 to 17 run three times with the same weights, each time with a cache of their own: 48 layer steps for a token.

## Contracts this must satisfy (each from the reference)

| # | Part | What it does |
|---|---|---|
| 1 | Embedding | RMS norm with `token_embd_norm`. No rotary positions anywhere. |
| 2 | Attention input | A mix over depth: softmax of `query . norm(state) / sqrt(width)` over the earlier block states and the current one, applied to the normalised states. Window layers mix once, full layers once each for Q, K and V. Layer 0 has no mix. |
| 3 | Blocks | The first layer of every 6 puts its input on the block list and starts a new residual stream: its attention output is not added to the input. |
| 4 | Convolutions | K, V, the attention output and the FFN output each go through a causal convolution of 4 with a residual, `(x + conv) / sqrt(5)`. Full layers add taps computed from the input for K and V, `/ sqrt(9)`. The last three inputs are kept per layer step. |
| 5 | Clipping | Q (after a learned scale) and K to a length of at most 22.627, V to unit RMS, the position vector R (after a scale) to 8. Full layers multiply Q and R by `1 + 0.1 ln(max(1, (pos + 1) / 8192))`. |
| 6 | Positions | A bias per head and distance, `rel_bias[distance] . R`, for distances below 1024, otherwise 0. |
| 7 | Sink | One logit per head from the input. It takes part in the softmax only. |
| 8 | Window | Window layers see distances below 1024. Layers 5, 11, 17 and 23 see everything. |
| 9 | Gate | The attention result is multiplied by `sigmoid(gate . input)` before the output projection. |
| 10 | Experts | Sigmoid scores, chosen with a bias, weighted without it, divided by their sum + 1e-20, times 8. Activation SiTU: `4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)`. |
| 11 | Loop | Every pass starts from the state before layer 6. From the second pass on, each layer gets four messages mixed from the previous pass (its block state at layer 12 and its output), and Q, K, V and the FFN input each become `(1 - forget) x + gain * message`. |
| 12 | Output | One last mix, RMS norm, logits `30 tanh(x / 30)`, padding dropped. |
| 13 | Text pieces | `inkling2`: the GPT-4o rule, whole vocabulary entries taken without merges, no start token. |

`IForwardPass`: the convolution keeps only its last inputs, so going back works to a saved point and to zero, not to any length (`SupportsPartialRewind` false, snapshots true).

## Steps

- [ ] 1. Pre-tokenizer entry; token ids equal to `llama-tokenize`.
- [x] 2. Settings, tensors, forward pass (`Inkling2ForwardPass`), prompts in chunks.
- [x] 3. Tests on a small made-up model: chunk equals token by token, snapshots, window edge, a hand-made convolution, clip and mix.
- [ ] 4. Golden against llama.cpp on the real file, short and long.
- [ ] 5. Mutants on the golden.
- [ ] 6. Chat through the command line and the server; speed and peak memory.
- [ ] 7. Performance and DRY pass (rule 7).
- [ ] 8. Admission: Dmitri's word.

## Log

- 2026-12-26: steps 2 and 3 written (`Inkling2Model`, `Inkling2ForwardPass`, 8 tests on a made-up model, all passing). Nothing has been compared with llama.cpp yet: the real file is still downloading.
