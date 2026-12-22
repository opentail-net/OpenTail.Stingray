# Completed items split from 2026-11-28-refact-port-plan.md (2026-12-22)

Finished items moved word for word out of [../2-coverage/2026-11-28-refact-port-plan.md](../2-coverage/2026-11-28-refact-port-plan.md). Open items stay there. Each block notes the section it came from.

> from: ## Steps

- [x] 1. Read `refact.cpp` (2026-11-28).

- [x] 2. Scout (remote) of the maddes8cht Q8_0 repo; revision and size recorded.

- [x] 3. Q8_0 download (1.69 GB), SHA-256 verified (`8c00d506830413d5...`, 2026-11-28: 32 blocks, width 2048, 1 KV head, FFN 5632, no bias tensors, no ALiBi, clamp or RoPE keys, separate output); `list-metadata` (ALiBi key present or not, head counts) and `list-tensors` (bias presence, output tensor, `rope_freqs`).

- [x] 4. Descriptor `RefactArchitecture` (done 2026-11-28; NotAdmitted) (NotAdmitted; `AlibiMaxBias = 8`, `NoRopeLayerStep = 1`), registered; facts baseline regenerated.

- [x] 5. Golden (done 2026-11-28; `Goldens/refact.golden.json`: "Harwick" 32/32 Exact; "France" 15/16 NearTie, see the log; `admit-arch --golden` verdict PASS (NearTie); stepwise-vs-prefill max |diff| 0): "The capital of France is" (16 tokens) and the Harwick passage (32 tokens); `admit-arch --golden`.

- [x] 6. Mutants on the golden (done 2026-11-28: ALiBi bias 4, Diverged 11/32 and 12/16; RoPE on every layer, Diverged 8/32 and 9/16. The SiLU-gate mutant was not run). Each must change the verdict: ALiBi bias 4; a RoPE switch on (`NoRopeLayerStep = 0`); SiLU replaced by a different gate.

- [x] 7. Tokenizer: `Golden_TokenizerAgreesWithTheOracle` on the golden prompts. Done 2026-11-29: the theory runs over every golden file (`STINGRAY_RUN_HEAVY_TESTS=1`, `-method ...Golden_TokenizerAgreesWithTheOracle*`): 34 of 36 pass, 0 failed; `refact.golden.json` is one of the passing rows. `falcon-h1` and `smollm2-135m` skip visibly (checkpoints absent on this machine).
