# llama.cpp port wave: models in examples/ to Stingray (2026-11-28)

**Owner update (2026-11-28):** port models that exist in `examples/TensorSharp/` and `examples/llama.cpp/` to OpenTail.Stingray. A port need not be a copy-paste; it must work. Priority over the older backlog items while this wave runs.

**Status:** planning and inventory. No port is started yet. Updated as items close.

## Contracts this must satisfy

- **Admission rule (CLAUDE.md rule 14):** a family ported before a real checkpoint is verified stays **NotAdmitted**: its descriptor has `Status = AdmissionStatus.NotAdmitted` with a `RefusalReason`, it is absent from `docs/STATUS.md`, the README, WHAT-YOU-CAN-DO, RUNNING and the catalogs, and it is listed in the "Ported, not verified" table of `docs/2-coverage/2026-10-02-tensorsharp-takeaways-plan.md`.
- **Promotion (playbook, `docs/reference/architecture-admission-agent-playbook.md`):** scout first (`stingray scout`), then the real checkpoint, an independent reference (golden), timed real-weight runs, then descriptor status, golden, tests and STATUS change together.
- **Mechanics:** one `*Architecture.cs` beside `src/OpenTail.Stingray.Engine/Architectures/ArchitectureDescriptor.cs` plus one line in `BuiltInArchitectures.cs` (`docs/reference/adding-an-architecture.md`).
- **Reference (rule 8):** the llama.cpp source at `examples/llama.cpp/llama.cpp` (revision `36d818e16`) is the primary reading. Its `src/models/<arch>.cpp` is the port source.
- **Oracle binaries:** `tools/llama.cpp` is b10306 (`llama-cli.exe`, `llama-server.exe`, `llama-perplexity.exe`, `llama-tokenize.exe`). Architectures newer than b10306 need a build of `examples/llama.cpp` at `36d818e16` (CMake and MSVC 14.51 are installed; `examples/llama.cpp/llama.cpp/build` is configured for "Visual Studio 18 2026").
- **TensorSharp:** `examples/TensorSharp/TensorSharp` is Alex Weaver's 2016 N-dimensional array library (C#, .NET Framework 4.0). It has **no model architectures**, so nothing in it is a port source. The LLM engine TensorSharp (`zhongkaifu`) is not present locally (`docs/2-coverage/research/2026-11-25-llama-cpp-refresh-and-tensorsharp-survey.md`, section 1). Ports come from llama.cpp.
- **Never** load, run or use OpenBLAS. Never delete anything from `tools/`.

## Inventory (measured 2026-11-28)

- llama.cpp `36d818e16`: 180 GGUF architecture names in `src/llama-arch.cpp` (list in scratchpad `llamacpp_archs.txt`).
- OpenTail registry: 66 admitted and 9 NotAdmitted ids, aliases included (scratchpad `opentail_archs.txt`).
- Names in llama.cpp with **no exact match** in the OpenTail registry: **108**. Some are naming differences, not gaps (for example `granite_swa` vs `granite-swa`, `nemotron` vs `nemotron_h`), so each row below is verified by reading the code before a port starts.
- **Oracle check:** a name appearing in `tools/llama.cpp/llama.dll` (b10306) is a string-presence signal only. It does not prove the b10306 build loads that architecture. Confirm by loading a checkpoint before using it as a golden.

### Oracle signal (string presence in b10306 `llama.dll`)

Present: falcon-h1, mamba2, jamba, bailingmoe, bailingmoe2, dots1, ernie4_5-moe, arcee, bitnet, command-r, cohere2, minicpm3, seed_oss, limite, step35, hunyuan_vl, hy_v3, mimo2, exaone-moe, kimi-linear, minimax-m2, plamo2, rwkv6qwen2, chameleon, cogvlm, openelm, bloom, mpt, gptj, baichuan, dbrx, grok, arctic, mistral4, qwen3tts.

Absent (needs the newer build): k2-horizon, maion-coder, zaya1, flint, sensenova_u1, zonos3, tiny-voca, kokoro, pockettts, granite_swa.

## Queue (in order; a blocked item gets a one-line note and the next item starts)

### Wave 1: text models that fit this host and have a b10306 oracle

- [x] **1. falcon-h1** (ADMITTED 2026-11-28 for CPU text generation, Q8_0 0.5B; see the admission note below) (parallel attention + Mamba-2 per layer; attention and SSM outputs are summed, then the FFN). Done when: golden matches b10306 on greedy tokens and per-position logprobs, and the admission ladder steps below are met.
  - **Status 2026-11-28 (NotAdmitted, numerics NOT yet correct):** code is in place: `HybridKind.Mamba2Parallel`, `ModelGraph.Mamba2ParallelWithAttention`, the parallel mixer state (`ForwardPass.Mamba2.cs`), the decode and prefill join (`ForwardPass.Decode.cs`, `ForwardPass.PrefillCore.cs`), `FalconH1Architecture.cs` (NotAdmitted, `UsesNeoxRope = true`). Build clean (Engine and CLI Release, 0 warnings). Structural tests pass: `ModelHyperparamsTests` 5 of 5 (new `FalconH1_EveryLayerKeepsAttentionAndAddsAParallelMamba2Mixer` mutation-checked: forcing the flag off fails it, restored green); `ArchitectureDocsContractTests` 4 of 4, `ArchitectureDescriptorContractTests` 11 of 11, `ArchitectureCapabilitiesBaselineTests` 14 of 14 after regenerating two baselines (see below); `ForwardPass.Fast` `PrefillHandoffFamiliesTests` 31 of 31 (regression smoke only).
  - **Oracle (b10306, `tools/llama.cpp`):** loads falcon-h1 and generates. Prompt `The capital of France is` tokenizes to `[17, 1243, 7889, 813, 10513, 860]` (no BOS), the same in our tokenizer. Reference greedy continuation (16 tokens, from the full-text tokenization): `[16430, 537, 16430, 860, 3354, 878, 1611, 29019, 3489, 17269, 1712, 948, 784, 933, 3172, 842]`.
  - **Golden attempt 1 (no NEOX):** `admit-arch` ran the forward pass (gate bypassed by design): 0 of 16 matched, first divergence at position 0 (engine 12051, reference 16430).
  - **Fix 1:** the descriptor did not declare NEOX RoPE. llama.cpp `llama_model_rope_type` groups FALCON_H1 with the NEOX-offset families. Adding `UsesNeoxRope = true` changed the output (engine now 8510) but did not fix it: attempt 2, still 0 of 16, first divergence at position 0.
  - **Ruled out by reading (2026-11-28):** metadata has no attention, embedding, residual or logit multiplier keys (`list-metadata`), so the graph has no scalars to apply; RoPE dimension defaults to head dim 64, which matches llama.cpp (`attention.key_length` 64); the planner routes falcon-h1 to the dense pass (`HasCpuHybridGdnPass` false, `IsHybridSsm` false); `UseParallelResidual` is false (no `falcon-h1.use_parallel_residual` key); the Mamba-2 gate, D skip and absent `ssm_norm` match `build_mamba2_layer`; the join order (bias, then SSM add, then residual) matches `falcon-h1.cpp`.
  - **Next step:** per-stage comparison at layer 0 and at the last prompt position. The engine has `StageCapture` taps (`AttnNorm`, `OProj`, ...), and `HybridStageDivergenceTests` shows the pattern. Dump the same stages from llama.cpp at `36d818e16` (an `eval-callback` build, or b10306 if the names line up). The first stage that differs localises the bug. Suspects in order: the decode/prefill ordering of the mixer against the attention norm (the SSM reads `_normBuf` before attention runs), the Mamba-2 conv and state update over a 6-token prefill, and the paged-cache block reservation (`HasNonAttentionLayers` is true for falcon-h1 through `HasRecurrentState`).
  - **2026-11-28 golden after the fix (oracle b10306, Q8_0, prompt `The capital of France is`, 16 greedy tokens):**
    - **Root cause:** falcon-h1 writes its FFN norm as `blk.N.ffn_norm` with no `.weight` (llama.cpp `falcon-h1.cpp`: `tn(LLM_TENSOR_FFN_NORM, i)`). `ForwardPass.cs` looked only for `.ffn_norm.weight` and fell back to the attention norm, the Falcon-7B shortcut, so every layer normalised its FFN input with the wrong weights. Fixed by also accepting `blk.N.ffn_norm`. Greedy match: 0 of 16 before, 2 of 16 after.
    - **Found by** a per-stage diff against llama.cpp `eval-callback` (CPU build of `36d818e16` in `examples/llama.cpp/llama.cpp/build-cpu-evalcb`, git-ignored). The engine's layer-0 FFN norm at position 1 was `2.169` at index 1 against llama's `-0.00519`; after the fix it matches to five decimals.
    - **Layer 0 after the fix:** positions 0 and 1 agree with llama to about 1e-3 (attention output, SSM output derived as `layer_out - attn_out`, FFN output, layer output).
    - **Position 2 is a near-tie.** llama puts `" Paris"` (16430) ahead of 228 by 0.041 nats (logprob -1.95725 vs -1.99863). The engine's top logits: 228 -1.76597, 1007 -1.76893, 16430 -1.77951, so it puts 228 ahead by 0.014 nats.
    - **Teacher-forced over all 16 reference tokens** (log-probability of the reference token at each position): mean absolute error 0.0165 nats, maximum 0.088 at position 4, positions 11 to 15 within 0.004.
    - **Layer drift at position 3** (relative RMS of the residual stream against llama `l_out`): 3.7e-3 at layer 0, 1.2 to 1.5e-2 from layer 4 to layer 34, no growth beyond that. Consistent with Q8 quantisation noise, not with a structural error.
    - **Regression:** full `Tests.ForwardPass.Fast` 1248 total, 0 failed, 16 skipped (35 s) with the fix. The before/after golden above is the mutation check; a synthetic regression test for the `blk.N.ffn_norm` lookup needs a synthetic GGUF writer and is an open item.
    - **Still needed before admission (CLAUDE.md rule 10):** a second prompt family with large reference margins, `capture-golden` output, timed real-weight runs, the Mamba-2 state term in `HostMemoryEstimator`, the STATUS row, and the descriptor status change, all together.
  - **Admitted 2026-11-28** (CPU text generation, `tiiuae/Falcon-H1-0.5B-Instruct-GGUF` Q8_0, revision `9bf0c2d4391c`). Done: descriptor `Admitted` with `StatusAnchor` and `EvidenceDoc = docs/STATUS.md`; STATUS.md row with the scope limits; takeaways row moved out; admitted snapshot updated (`ArchitectureDescriptorContractTests`); facts baseline regenerated (status only). Heavy test `GoldenParityTests.FalconH1_Q8_GoldenMatchesTheRecordedReference` green on the real weights. Scout now `allowed` with every stage passed. CLI (`stingray -m … -p "Once upon a time" -n 128`, three runs): wall 4.46, 3.68, 3.55 s including load; the CLI reports decode 50.6 tokens/s, prefill 103.0 tokens/s on the last run. Scope not verified: other sizes of the family, contexts past the golden prompts, GPU backends.
  - **Evidence set (2026-11-28):**
    - **Second prompt family** `Once upon a time` (ids `17,10528,4498,774,1404`): Q8_0 greedy matches 7 of 16 before a near-tie at position 7 (llama margin 0.092 nats; engine has 598 ahead by 0.156 logits). Teacher-forced MAE 0.0228 nats, max 0.092.
    - **BF16 checkpoint** (same repo and revision, file `Falcon-H1-0.5B-Instruct-BF16.gguf`, SHA-256 verified by `pull`, local at `E:\_models\falcon-h1-05b-f16`). Teacher-forced against llama-server on BF16: family 1 MAE 0.0017 (max 0.012); family 2 MAE 0.0029 (max 0.008). The Q8 gap is therefore mostly quantisation: the forward pass agrees with llama.cpp at full precision.
    - **Golden** captured with `stingray capture-golden` (llama-server 10306, 6b5c2efb4) to `tests/OpenTail.Stingray.Tests.ForwardPass/Goldens/falcon-h1.golden.json`: two teacher-forced cases, no machine paths. `admit-arch --golden` (engine, Q8_0): `falcon-h1: PASS (NearTie)`, 15 of 16 matched per case, stepwise-vs-prefill argmax agrees with max |diff| 0. Evidence line from the tool: sha256 `93f36c2423ea…`.
    - **Timed** (CPU, Q8_0, `admit-arch -n 128`, wall clock including load): 2.97, 2.99, 2.98 s. Golden decode 51.1 and 55.8 tokens/s. The normal CLI refuses the family until it is admitted (`PlanNotExecutableException`), which is the intended gate.
    - **Remaining before promotion:** the heavy real-weight parity test (mirror `GraniteHybridGreedyParityTests`, mutation-checked), descriptor `Admitted` with a `StatusAnchor`, the STATUS.md row, and the takeaways-table row moved out. Licence on the Hub is "other"; recorded, no licence blocker.
  - **Estimator (2026-11-28, done):** `EstimateMamba2Parallel` in `HostMemoryEstimator`, dispatched on `Mamba2ParallelWithAttention`. Terms: eager conv and SSM state per layer, KV over all layers, the dense prefill scratch and the mixer's per-call prefill buffers. Base is the hybrid 448 MiB, not measured for this family. Tests: `HostMemoryEstimatorTests` 39 of 39 green, with 3 new falcon-h1 cases. Mutation of the dispatch fails 2 of the 3; the third checks the Unknown path and still passes under that mutation. Scout feasibility now Passed (estimated peak 1.5 GiB at 4096 tokens against a 32 GiB budget, decision `allowed`). Stage 1 still fails on the intended `scout.arch.not_admitted`. Licence "other" on the Hub is recorded above; the static blocker is now `scout.arch.not_admitted`, the intended gate.
  - **Baseline note:** `ArchitectureLiterals.txt` grew (`GgufTokenizer.cs` 15→16, `ModelGraph.cs` 1→2, `PreTokenizerPatterns.cs` 30→33). Registering `falcon-h1` makes the existing `"falcon-h1"` literals (tokenizer pre-type labels, the NEOX list at `ModelGraph.cs` ~759) count, so no new code literal was added. The literal lists could move onto descriptors (CLAUDE.md, architecture-literal rule); that is an open item, not done here.
  - **Checkpoint (2026-11-28):** `tiiuae/Falcon-H1-0.5B-Instruct-GGUF` at commit `9bf0c2d4391c`, file `Falcon-H1-0.5B-Instruct-Q8_0.gguf` (556,316,832 bytes; SHA-256 verified by `pull`), at `E:\_models\falcon-h1-05b\`. Licence on the Hub: "other" (record it; the project ships no weights). Scout output: `scratchpad\scout-falcon-h1-local.json`.
  - **Scout (2026-11-28):** the static gate fails on one confirmed blocker, `scout.arch.not_registered`. Feasibility is Blocked: the working-set estimate is Unknown because the recurrent state of this family is not modelled (`HostMemoryEstimator.cs`). Nearest admitted parent is `llama` (hypothesis only).
  - **Reference read (2026-11-28):** `examples/llama.cpp/llama.cpp/src/models/falcon-h1.cpp` (revision `36d818e16`). Per layer: `attn_out` from `build_attn` on `attn_norm(inpL)`, and `ssm_out` from `build_mamba2_layer` on the same normed input; `layer_out = attn_out + ssm_out`; `inpSA = layer_out + inpSA`; then FFN with `ffn_norm`, SiLU, parallel gate/up with biases; output norm and LM head. The layers are never sequential hybrids. Attention has optional QKV and output biases. The SSM has `ssm_in`, `conv1d` (+ optional bias), `dt.bias`, `ssm_a`, `ssm_d`, optional `ssm_norm`, `ssm_out`. Layer count: 36 layers for 0.5B. No muP multipliers appear in this graph file.
  - **Gap to check next:** `ForwardPassFamily.HybridGdn` with `CommonForwardPassFactory.CreateHybridGdn` (granitehybrid) is a sequential hybrid. Read whether its Mamba-2 path can run attention and SSM in the same layer. If not, the port needs a parallel layer path.
  - **Estimator gap:** `HostMemoryEstimator` models Mamba-2 state as Unknown. The exact per-layer state (conv `(d_conv-1) x conv_dim` plus SSM `heads x head_dim x d_state`) must be added with a test, per the playbook step 6(a).
- [ ] **2. seed-oss** (dense Llama-style, QKV bias, `attn_post_norm` used as the pre-FFN norm). `src/models/seed-oss.cpp` (140 lines). Checkpoint: Seed-OSS 36B is about 21 GB at Q4_K_M, which is over the models budget for a download; verify on a synthetic model first, and defer the real checkpoint until disk allows.
- [x] **3. arcee** (ADMITTED 2026-11-28, CPU text generation, AFM-4.5B Q8_0 `arcee-ai/AFM-4.5B-GGUF` @ `741fded55739`). Evidence: Exact golden 16 of 16 in both cases (short and ~60-token prompt); heavy test green with `requireExact`; ReLU² off diverges (0 of 16); YaRN off fails the Exact requirement (14 and 9 of 16). CLI decode 8.3 tokens/s over three 128-token runs (prefill 55.8); scout allowed. Not verified: other AFM sizes, contexts past the golden prompts, GPU backends.
- [ ] **4. bitnet** (BitNet b1.58 2B4T, ternary weights). `src/models/bitnet.cpp` (159 lines). Needs the ternary dtype: check `DType` for the I2_S-style format before starting.
- [ ] **5. minicpm3** (`src/models/minicpm3.cpp`, 240 lines). Read the attention layout (MLA-style) before sizing.
- [ ] **6. limite** (`src/models/limite.cpp`, 265 lines; about 1B). Size unconfirmed.

### Wave 2: larger MoE models (checkpoint sizes first; each needs a fit check)

- [ ] **7. bailingmoe2** (`src/models/bailingmoe2.cpp`, 207 lines), **8. bailingmoe** (166 lines).
- [x] **9. ernie4_5-moe** (ADMITTED 2026-11-28, CPU text, 21B-A3B Q5_K_M: Exact golden 16 of 16 in both cases; heavy test green with requireExact; selection bias off fails the Exact requirement; fast suite unchanged 1248/0; CLI decode 11.6–11.8 tokens/s over three 128-token runs; scout allowed) (128 lines; about 21B-A3B, about 12 GB at Q4).
- [ ] **10. jamba** (196 lines; hybrid Mamba and MoE).
- [ ] **11. dots1** (189 lines). Checkpoint about 142B total: likely too large; record the fit result.

### Wave 3: needs the newer oracle (build `examples/llama.cpp` at `36d818e16` first)

- [ ] **12. Build the newer oracle.** CMake configure and build of the `llama-cli`, `llama-tokenize` and `llama-perplexity` targets from `examples/llama.cpp/llama.cpp`, outputs in the scratchpad. Check free RAM first. Never use OpenBLAS.
- [x] **13. k2-horizon** (ADMITTED 2026-11-28, CPU text generation, 1B Q8_0; evidence: Exact golden 16 of 16 in both cases (short and ~60-token prompt), heavy test green, NEOX off fails, YaRN off drops to 13 and 15 of 16 (the verdict still reads NearTie); tokenizer prompt IDs identical to llama-tokenize on the 66-token prompt; CLI decode 34.0 to 34.3 tokens/s over three 128-token runs; scout allowed. Repo name says 0.9B, file is the 28-layer 1B.) (0.9B, under 1 GB, Apache 2.0). Smallest real test of a new architecture. Read `src/models/k2-horizon.cpp` (356 lines).
- [ ] **14. maion-coder** (Maincoder-1B, 145 lines; sliding-window pattern, no RoPE on full-attention layers, post-norms).
- [ ] **15. zaya1** (ZAYA1-8B, about 5 GB at Q4; two-KV-head attention). `src/models/zaya1.cpp` (337 lines).
- [ ] **16. flint**, **17. sensenova_u1** (see the hardware-fit study, `docs/2-coverage/research/2026-11-25-new-llama-cpp-archs-hardware-fit.md`).

### Wave 4: audio and speech (separate track; kokoro is already in Stingray)

- [ ] **18. tiny-voca** (4.5M parameters, about 9 MB), **19. zonos3** (Mini about 0.8B), **20. pockettts**, **21. qwen3tts** (the current QwenTTS is procedural, not real; see the completion plan in memory).

### Excluded on this host (record the fit result, do not port now)

- Too large for 63 GB RAM or the models budget: mistral-large4 (1.05T), kimi-k31 (2.8T), muse-spark (816B), inkling2 (594B), step35, minimax-m2, grok, arctic, dbrx, minimax-01/m3, exaone-moe (large variant), kolibri1 (78B, borderline).
- Licence unclear: moshi, inkling2.

## Admission ladder (per port; shared definition)

`NOT STARTED -> PORTED (NotAdmitted descriptor) -> SYNTHETIC VERIFIED -> REAL-WEIGHT VERIFIED -> ADMITTED`

1. **Scout** the checkpoint (`stingray scout -r <repo> -f <file> --budget <host RAM> -c <ctx>`) before any download. A blocked gate means do not run it.
2. **Port** from `src/models/<arch>.cpp` into a new `*Architecture.cs`, NotAdmitted, plus one registry line.
3. **Structural and synthetic tests** (shapes, loading, invariants), named as synthetic. Mutation-check each new test.
4. **Golden:** `capture-golden` against the oracle with the same prompt, tokenization compared separately from forward-pass parity; record exact, near-tie or diverged with margins.
5. **Timed real-weight runs** (CLAUDE.md rule 12: check the timing, not only "passed").
6. **Promote** only with the evidence above: descriptor status, golden, tests and STATUS change together.
7. **Performance pass and DRY pass** once the port is complete (CLAUDE.md rule 7).

## Owner decisions (recorded, not acted on)

- **Push:** local `main` is 9 commits ahead of `origin/main`: `8c458641` (another session's docs commit marked "not pushed") and the falcon-h1 and k2-horizon commits. Pushes are held until the owner decides.
- **NearTie verdict is weaker than the per-case counts.** With YaRN disabled, the K2-Horizon golden still reads `PASS (NearTie)` while the matched counts fall from 16 to 13 and 15 of 16. Decide whether admitted families should require Exact (or a per-case matched threshold) in the golden test, rather than the NearTie verdict alone.

## Log

- 2026-11-28 (scout and reading, no ports): **MiniCPM3-4B** (`openbmb/MiniCPM3-4B-GGUF` @ `816dc79b35f9`, arch `minicpm3`, Q4_K_M 2.30 GiB): llama.cpp `minicpm3.cpp` is MLA attention (q_lora and kv_lora with the rope applied to the trailing `qk_rope` dims, `wkv_b` decompression), residual branches scaled by `scale_depth / sqrt(n_layer)` (1.4 / sqrt(62)), embeddings scaled by 12, LM head scaled by `256 / n_embd`, and LongRoPE short and long factor tensors. The engine has the MLA path (DeepSeek2 family), the MiniCPM residual semantics (`FamilyModelSemantics.Granite(..., miniCpm: true)`) and LongRoPE for Phi, so this is a composition. Not started.
- 2026-11-28 (scout and reading): **BitNet** (`microsoft/bitnet-b1.58-2B-4T-gguf` @ `a1f2f1c76581`, MIT). The GGUF declares `general.architecture = bitnet-b1.58`; llama.cpp 36d818e16 registers only `bitnet` (`llama-arch.cpp:98`). **Blocked:** the reference cannot load this file as published, so there is no golden. Item 4 is blocked until a loadable file or an oracle that knows `bitnet-b1.58` is found.
- 2026-11-28: **ERNIE-4.5 MoE (item 9) started** with `unsloth/ERNIE-4.5-21B-A3B-PT-GGUF` @ `de45a831ceac` (Apache-2.0, arch `ernie4_5-moe`), Q5_K_M 14.5 GiB, download to `E:\_models\ernie45-21b-a3b`. Open question for the port: the generic router applies the selection bias (`exp_probs_b`) only in the sigmoid path (`ForwardPass.Moe.cs:RouteExperts`); ERNIE's gating function from the GGUF decides whether that is enough.

- 2026-11-28 (scout, no downloads): **maion-coder (item 14) is not the Maincoder-1B checkpoint.** `Maincode/Maincoder-1B-GGUF` @ `602967f81be4` (Apache-2.0) declares `general.architecture = maincoder`, which the registry already admits (`OtherAdmittedArchitectures.Maincoder`). llama.cpp has both `LLM_ARCH_MAINCODER` ("maincoder") and `LLM_ARCH_MAION_CODER` ("maion-coder"). No checkpoint for `maion-coder` has been found yet; item 14 is parked until one is identified.
- 2026-11-28 (scout, no downloads): `openbmb/MiniCPM3-4B-GGUF` @ `816dc79b35f9` (arch `minicpm3`, licence not stated); `microsoft/bitnet-b1.58-2B-4T-gguf` @ `a1f2f1c76581` (MIT; the file declares arch `bitnet-b1.58`, which is not the llama.cpp name `bitnet`, so the name mapping needs checking before any port).
- 2026-11-28: **arcee (item 3) started with `arcee-ai/AFM-4.5B-GGUF` @ `741fded55739`** (Apache-2.0); admitted the same day (see item 3). Graph: Llama dense, NORM RoPE, non-gated ReLU² FFN (`UsesReluSquared`, the same as jais2). `ArceeArchitecture.cs` added NotAdmitted. Q8_0 downloaded to `E:\_models\afm-4.5b\AFM-4.5B-Q8_0.gguf` (4,452,606,073 bytes at the time of writing; the download was still finishing).

- 2026-11-28: inventory done (108 unmatched names; oracle signal from `llama.dll`); queue written.
- 2026-11-28: item 1 started. Falcon-H1 0.5B Q8_0 downloaded to `E:\_models\falcon-h1-05b`, SHA verified; scout run; reference graph read; gaps recorded above. No code changed yet.
- 2026-11-28 (question from the owner, answered in chat): .NET 11 vs .NET 10. The box has only SDK 11.0.100 installed. `global.json` pins 10.0.301 with `rollForward: latestMajor`, so builds run on the SDK 11 toolchain. The projects are documented as net10.0 (CLAUDE.md). Microsoft's draft .NET 11 breaking-change list (partial) includes CBOR nesting limits, ZIP CRC checks, DateOnly/TimeOnly parse exceptions, DeflateStream headers, TAR checksums, MemoryStream capacity limits, `Environment.TickCount` changes, SslStream AIA off by default, named-pipe permissions, NativeAOT `lib` prefix on Unix, and `.runtimeconfig.dev.json` precedence. No performance comparison was measured here. Relevance to this repo is unchecked (NativeAOT on Windows is unaffected by the `lib` prefix).
