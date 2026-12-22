# Porting inventory: architectures the registry does not admit (2026-11-29)

Owner standing instruction (handover step 4): list the llama.cpp and TensorSharp architectures the OpenTail registry does not admit, rank them by value on CPU, then verify or port one at a time with golden, mutants and a STATUS row. Playbook: [architecture-admission-agent-playbook.md](../reference/architecture-admission-agent-playbook.md). Rule 14: a family ported before a real checkpoint was checked stays not admitted.

This version corrects the first one (59e3c31f). That version took "not admitted" from a family's position in the registry's grouping comment. Admission is the descriptor's `Status` field (`AdmissionStatus.Admitted` or `NotAdmitted`), and the STATUS row agrees with it. Ten families in the bottom group are in fact admitted.

## Method and sources

- **Reference:** llama.cpp 36d818e16, checked out at `examples/llama.cpp/llama.cpp` (git-ignored; present on this machine only). Architecture names come from the `LLM_ARCH` table in `src/llama-arch.cpp` (306 entries, 181 unique names). Source files are in `src/models/` (188 files); their line counts are an effort proxy only.
- **Registry status:** each descriptor's `Id` and `Status` in `src/OpenTail.Stingray.Engine/Architectures/` (91 entries in all). Comparing the llama.cpp names with the registry ids gives 94 names with no descriptor (section B).
- **Local checkpoints:** the folders on `E:\_models`, `F:\_models`, `H:\_models` and `models\_models`, listed and sized on 2026-11-29. A checkpoint is "present" only if a GGUF is in the folder.
- **Scout:** run on `openelm` only (2026-11-29, `--budget 60G`). Its verdict agrees with the descriptor (`Admitted`).
- **TensorSharp:** `examples/TensorSharp/TensorSharp` exists but is not yet compared with the registry.
- **Not done here:** scout runs on the other candidates, reference runs, downloads, licence checks (not raised: owner rule), and identification of the section B5 names.

## A. Registry status of the candidates with a local checkpoint

### A1. Not admitted, checkpoint on disk (the verification queue)

Rule 14 applies: a family stays refused until a real checkpoint, an independent reference, timed runs and a STATUS row all exist.

| Family (registry id) | Status | Local checkpoint | Size | State in the family plan (2026-11-29) | What blocks admission |
|---|---|---|---|---|---|
| `refact` | NotAdmitted | `E:\_models\refact-1.6b-q8` (Q8_0) | 1.57 GB | golden: Harwick 32/32 Exact; "The capital of France is" 15/16 NearTie (2026-11-28) | owner NearTie decision (plan step 8); the tokenizer golden row passes (step 7, 2026-11-29) |
| `spark2_5` (top group) | NotAdmitted | `E:\_models\llm\spark-x2.6-4b` (Q4_K_M) | 3.30 GB | three Exact cases, the 640-token case included (2026-11-25, llama.cpp 33aeb17); timed CPU runs 2026-11-26 | position-logit certificate open at k=2 and k=3 (plan section "Not verified"); STATUS row; admission "not requested" (plan, open decision 3) |
| `nanbeige` | NotAdmitted | `models\_models\nanbeige42-3b-q8` (Q8_0) | 4.13 GB | no golden: a looped model (22 blocks, loop count 2, block count 44); the pinned reference 36d818e16 cannot load it (2026-11-28) | reference-side blocker: a reference build that reads the loop keys (`nanbeige.num_loops` is absent here) |
| `smallthinker` | NotAdmitted | `E:\_models\llm\smallthinker-4b` (Q8_0) | 4.23 GB | short 16/16 Exact; long (158-token prompt, 32 tokens) 31/32 NearTie | owner NearTie decision, or an Exact long case |
| `minicpm3` | NotAdmitted | `E:\_models\minicpm3-4b-f16` (F16) | 7.59 GB | F16 short 16/16 Exact; F16 long 31/32 NearTie; Q4_K_M short 15/16 NearTie | owner NearTie decision |
| `bailingmoe3` | NotAdmitted | `E:\_models\llm\ling3-tiny-q8` (Q8_0) | 7.83 GB | long (158-token passage, 32 tokens) 32/32 Exact; short 15/16 NearTie | owner NearTie decision for the short case |
| `bailingmoe2` | NotAdmitted | deleted 2026-12-22 (owner), download again to resume; was `E:\_models\llm\ring-mini-2-q8` (Q8_0; MoE) | 16.12 GB | short 15/16 NearTie; prompt tokens equal llama-tokenize; the long case run 2026-11-29: NearTie, 30 of 32 (both cases NearTie) | owner NearTie decision; run the long case |
| `laguna` (top group) | NotAdmitted | deleted 2026-12-22 (owner), download again to resume; was `E:\_models\llm\laguna-xs-2.1` (Q4_K_M) | 18.88 GB | re-checked 2026-11-29 on the pinned 36d818e16: the short prompt Exact 16/16; the 32-token continuation of the 157-token Harwick passage DIVERGES (30/32, confident at position 23). Batched prefill and stepwise decode agree on that prompt, so the open question is the decode path at context about 180 | more prompts, a prompt beyond the 512-token window, YaRN beyond 8192, timed runs, STATUS row (owner decision) |
| `nemotron_h_moe` (top group) | NotAdmitted | `E:\_models\llm\nemotron-3.5-lightning-30b-a3b` (Q4_0) | 17.60 GB | Exact on the default, second and long cases (2026-11-25; re-run 2026-11-27) | rule-7 performance and DRY passes (open); STATUS row and descriptor flip (owner decision; the plan says "AFK: not done") |
| `diffusion-gemma` | NotAdmitted | `E:\_models\llm\diffusiongemma-26b-a4b-it-gguf` (Q4_K_M) | 15.65 GB | its own port plan | a diffusion LM, a separate runtime |
| `flint` | NotAdmitted | `H:\_models\llm\flint-slice-l6-e32` (3.52 GB); `J:\_models\llm\flint-q4kxl` (23.3 GB) | 3.5 / 23.3 GB | — | **Owner decision (NearTie) pending. Do not act.** |

Descriptor status is the source for "NotAdmitted". The family plans are the source for the golden states, and the plans' own status lines were read on 2026-11-29; no new golden was run for this table.

### A2. Not admitted, no usable checkpoint here

| Family | Status | Local state | Next step |
|---|---|---|---|
| `deepseek4` | NotAdmitted | none: checkpoint deleted 2026-12-22 (owner); download again to resume (was `E:\_models\deepseek-v4-flash`, three shards, about 77 GB) | larger than the 63 GB host RAM; run scout with `--budget` to get the gate's verdict |
| `glm-dsa` | NotAdmitted | none: checkpoint deleted 2026-12-22 (owner); download again to resume (was `E:\_models\glm53-flash`, IQ1_S, about 87 GB) | same as deepseek4 |
| `glm5next`, `deepseek41`, `deepseek32` | NotAdmitted | none found for `deepseek41` or `deepseek32`. For `glm5next`: the first shard of `E:\_models\glm53-flash` (the IQ1_S checkpoint above, about 87 GB, deleted 2026-12-22) read `general.architecture` = `glm5-next` (checked 2026-11-29, iteration 32). The registry id `glm5next` does not match that reference name `glm5-next`, so this checkpoint is not routed to any descriptor | fix the id to the reference name `glm5-next` first; the checkpoint is above the 63 GB host RAM this inventory records, so scout's gate must decide before any run |

### A3. Admitted despite the bottom group's comment (no admission work)

The bottom group of `BuiltInArchitectures.cs` is headed "Ported, not verified", but these ten are `Admitted` in their descriptors and have STATUS rows: `openelm` (2026-11-28; scout confirms), `mamba`, `falcon-h1`, `k2-horizon`, `bloom`, `jamba`, `mpt`, `arcee`, `qwen4exp` (this resolves the earlier "conflict" with the backlog, which says admitted 2026-11-09), and `ernie4_5-moe`. The grouping comment is therefore stale; fixing it is a small code-comment change, recorded in D.

## B. Not ported: 94 llama.cpp names with no descriptor

Grouped by what they are. Effort is the line count of the llama.cpp file (a proxy, not an estimate of our port work). Value is my judgement from the family and its size, to be checked with scout before any port.

**B1. Encoders (partly served already).** `bert`, `nomic-bert`, `jina-bert-v2` are served by the GGUF encoder config (`src/OpenTail.Stingray.Engine/Encoders/EncoderConfig.cs`, lines 71 to 97). `modern-bert` is done (encoder track). Not served: `jina-bert-v3` (66 lines, same file as v2), `neo-bert` (123) and `eurobert` (113), blocked because the handover records no GGUF and no converter in the pinned tree. `gemma-embedding` and `gemma-embedding2` (168): `GemmaEmbeddingSyntheticTests` exist, so check how far the Gemma path serves them before porting. `nomic-bert-moe` (56), `pangu-embedded` (160), `t5` (368) and `t5encoder` (44) are not checked. `llama-embed` (6) and `mistral4` (6) are stubs.

**B2. Speech and audio (the audio track owns these).** `kokoro` (145), `pockettts` (135), `moshi` (132), `wavtokenizer-dec` (262), `zonos3` (351), `qwen3tts` (3, stub). Kokoro already has a GGUF locally (`F:\_models\kokoro-82m-q8_0.gguf`).

**B3. Vision and multimodal.** `clip` (18, dummy in llama-quantize), `cogvlm` (174), `chameleon` (193), `hunyuan_vl` (14, stub), `sensenova_u1` (192), `qwen3vlmoe` (177). `qwen3vlmoe` is the MoE variant of `qwen3vl`, which is admitted, so it is a cheap candidate once a checkpoint is found (none local).

**B4. Not standalone decoders.** Diffusion language models: `llada` (156), `llada-moe` (152), `dream` (133), `rnd1` (167). Draft heads for speculative decoding: `eagle3` (325), `gemma4-assistant` (197), `dflash` (635). These need a non-autoregressive runtime or a draft-model path, not a decoder port.

**B5. Unidentified.** `(unknown)`, `beam` (255), `clover_moe` (428), `clef` (641), `domynedge` (no file), `gptj` (no file), `graniteswitch` (no file), `tiny-voca` (171), `vllm-decision2` (185), `xing4_0` (820), `maion-coder` (145), `maple` (141), `limite` (265), `ricursive` (229), `hrm_text` (217), `talkie` (140), `sensenova_u1` (above). Read each file's header and scout before ranking.

**B6. Variants of admitted families (cheap, check checkpoints).** `granite_swa` (uses `granite-hybrid.cpp`; the granite hybrid is admitted), `rwkv6qwen2` (RWKV6 is admitted), `arwkv7` (RWKV7 is admitted), `cohere2moe` (413; Cohere2 is admitted), `exaone-moe` (238; Exaone is admitted), `qwen3vlmoe` (above), `nemotron` (dense, 142; the hybrid `nemotron_h` is admitted and `nemotron_h_moe` is in the top group, A1).

**B7. Large or frontier MoE (value limited by the 63 GB host; effort high).** `arctic` (169), `dbrx` (143), `grok` (212), `minimax-01` (473), `minimax-m2` (noted "too large" in the backlog), `minimax-m3` (473), `kimi-linear`, `kimi-k3`, `kimi-k31` (605), `mistral-large4` (467), `hy_v3`, `hy_v4` (363), `step35` (532), `inkling2` (483), `inkling2_loop` (123), `zaya1` (337), `mellum` (373), `metis16` (403), `dots1` (189), `dots3note` (438), `grovemoe` (189), `bailingmoe` (166), `plm` (196).

**B8. Dense or older decoders (lower value on CPU).** `baichuan` (141), `chatglm` (150), `command-r` (140; 35B class), `deci` (184), `deepseek` (186, v1), `plamo` (125), `plamo2` (418), `plamo3` (179), `seed_oss` (140; 36B dense), `mamba2` (88; the `mamba` family is admitted, A3), `bitnet` (159).

`bitnet` is worth a closer look. The engine already reads the ternary types `TQ1_0` and `TQ2_0` (`src/OpenTail.Stingray.Core/Tensor.cs`, `src/OpenTail.Stingray.Cpu/Dequantize.cs`), so its new work is the architecture itself: attention and FFN sub-norms (`src/models/bitnet.cpp` lines 24, 36, 93, 127). BitNet is admitted (2026-11-29, STATUS row). Its checkpoint is `H:\_models\bitnet_b1_58-large\bitnet_b1_58-large.f16.gguf` (F16, 1.36 GB, present). Its open step is the performance and DRY passes (plan step 13).

## C. Ranking for the next work (value on CPU, cost, blocker)

1. **Work the loop can do without an owner decision** (engineering evidence or passes, in this order):
   - `nemotron_h_moe`: the rule-7 performance and DRY passes (the plan's lines 71 and 72). Measurable; the golden is already Exact.
   - `bailingmoe2`: done 2026-11-29: the long case is NearTie, 30 of 32 (both cases NearTie); the owner's NearTie decision is the remaining question.
   - `refact`: step 7 (the tokenizer row) is done as of 2026-11-29; the owner's NearTie decision (step 8) is the only open step.
   - `spark2_5`: the position-logit certificate at k=2 and k=3, with the per-layer diff at those positions (the numerics method); positions 6 and 7 are not yet diffed.
   - `laguna`: a second prompt, a prompt beyond 512 tokens, and timed CPU runs; first reconcile the NEAR-TIE and Exact status lines.
   - `nanbeige`: find a reference build that reads the loop keys. This is a reference-side blocker, not a model-side one.
   - The stale comment in `BuiltInArchitectures.cs` (section A3).
   Each family that becomes Exact on every case still needs the descriptor flip and the STATUS row, which are owner decisions (item 2).
2. **Owner decisions to record, not act on:** the NearTie rule (`refact`, `smallthinker`, `minicpm3`, `bailingmoe2`, `bailingmoe3`'s short case, `laguna`'s header, `flint`); admission requests (`spark2_5` is "not requested" in its plan; `nemotron_h_moe` and `laguna` need the owner's STATUS row and descriptor flip).
3. **Ports from B, once a checkpoint is in hand:** `bitnet` (admitted 2026-11-29; step 13, the performance and DRY passes, is open; plan `docs/2-coverage/2026-11-29-bitnet-port-plan.md`), `qwen3vlmoe` (a variant of an admitted VL family), `cohere2moe` and `exaone-moe` (variants). Each needs a checkpoint first.
4. **Not now:** `deepseek4`, `glm-dsa` (checkpoints exceed the host RAM; scout's gate must decide first). Section B7 (large MoE). Section B4 (not decoders). `diffusion-gemma` (its own port plan). `flint` (owner decision).

## D. Open items and blockers

- Owner decision: flint admission under NearTie. Not acted on.
- Blocked: `neo-bert`, `eurobert` (no GGUF or converter in the pinned tree).
- Stale comment: the bottom group of `BuiltInArchitectures.cs` is headed "Ported, not verified" but holds ten admitted families (A3). A comment-only fix, to be made in a code commit.
- Not checked: scout output for the candidates other than openelm; the TensorSharp comparison; the identity of the section B5 names; the licences of the local checkpoints (not raised, owner rule).

## E. Scouting for the next port (2026-11-30, iteration 38)

Scout is advisory (CLAUDE.md rule 15): its structural matches are hypotheses. Every remote scout below read only the GGUF index (`stingray scout -r`, no weights), with `--budget 40G -c 4096` (host RAM 48 GB). Scout build 1.0.10+f70c6720.

**Backlog (`stingray scout --backlog --limit 100 --triage 10`).** The twelve unregistered families with the most 30-day downloads among 100 repositories: "no architecture declared" (DeepSeek-V4.1 Flash repos), spark2_5, dflash (a draft head, not a decoder), strata-ple, qwen3next, glm5-next, deepseek4, bailingmoe3, glm-dsa, projector, deepseek41, nemotron_h_moe. Triage gave no nearest relative for any of the ten, and no feasibility, because no budget was passed for the backlog query. The backlog is ranked by downloads, so the families in section B8 and B6 are not in it.

**Candidates from sections B6 and B8, scouted remotely.**

| Family | Repository and file | Declared arch and status | Nearest admitted (scout) | What the reference adds (llama.cpp 36d818e16) | Decision |
|---|---|---|---|---|---|
| seed_oss | `unsloth/Seed-OSS-36B-Instruct-GGUF`, `Seed-OSS-36B-Instruct-IQ4_XS.gguf` (19.5 GB; 64 layers; 80 query and 8 KV heads; head dim 128; attention bias; post-attention norm; Apache-2.0) | seed_oss, not registered | llama, 5 structural differences | `src/models/seed-oss.cpp` is a llama-style block. Differences: the post-attention norm (`attn_post_norm`) is applied to the residual sum where llama applies its FFN norm (same arithmetic, other tensor name); the attention scale comes from the header; attention biases. Standard RoPE. | **Chosen.** Low to medium port cost; dense 36B with real CPU value (8,283 downloads in 30 days). |
| mellum | `JetBrains/Mellum2-12B-A2.5B-Instruct-GGUF`, `Mellum2-12B-A2.5B-Instruct-Q4_K_M.gguf` (8.07 GB; 28 layers; 64 experts, 8 used; 32 query and 4 KV heads; per-head RMS norm on Q and K) | mellum, not registered | qwen3moe, "structurally identical" (structure only) | `src/models/mellum.cpp` adds **iSWA**: window 1024, a 28-entry `sliding_window_pattern`, plain RoPE with no scaling on the sliding layers, and YaRN (factor 16, original context 8192) on the full layers; softmax expert gating with normalised weights. The structural match hides the per-layer RoPE and window. | Next candidate. Medium cost: the qwen3moe path needs a per-layer window and per-layer RoPE. |
| chatglm | `mradermacher/chatglm3-6b-GGUF`, `chatglm3-6b.Q4_K_M.gguf` (4.1 GB; 28 layers; 16 query heads per KV head) | chatglm, not registered | jais, 8 structural differences; fused QKV | Reference not read yet. | Ranked below Mellum2. Reference first if chosen. |
| baichuan2 | `shaowenchen/baichuan2-7b-chat-gguf`, `baichuan2-7b-chat.Q4_K.gguf` (4.6 GB) | **declared `llama`, admitted** | llama, structurally identical | None needed: the GGUF is declared `llama` and runs on the admitted llama path. | Not a port. |
| mamba2 | `rpatel622/mamba2-130m-hf-Q8_0-GGUF`, `mamba2-130m-hf-q8_0.gguf` (0.18 GB; 24 layers; SSM tensors) | mamba2, not registered | llama, 18 differences | A pure Mamba-2 model. The dense forward pass already has the Mamba-2 mixer for hybrids (Granite-H, Nemotron-H), so this family reuses it. | Low CPU value (130M parameters), high reuse, cheap checkpoint. A later candidate. |
| deci, gptj, pangu-embedded | No usable GGUF repository found. The Hugging Face search for "deci" returns unrelated names; GPT-J GGUF repositories have 0 to 100 downloads; no pangu GGUF. | — | — | — | Not ranked. |

**Decision.** Seed-OSS-36B is the port for this step: a dense 36B with real CPU value and a block close to llama, so the port is a tensor mapping and a check of the bias and post-attention norm, not a new kernel. Mellum2 is the next candidate, for its iSWA and YaRN work. Mamba-2 (130M) is a cheap later candidate.

**Download.** The pinned revision `6403aa019fffb2d698433e3aed271d8962e28a58` (the commit scout inspected; sha256 `6fa506f8…`) into `H:\_models\seed-oss-36b`, with `stingray pull -q IQ4_XS`. Only this checkpoint is downloaded (C: is not used). Status at this entry: download in progress; the port has not started.

**Cost to expect (to measure, not assumed).** Decode reads the 19.5 GB of weights per token, so on this machine expect a few tokens per second at most; the golden must be captured with llama.cpp 36d818e16 on the same file and run in short teacher-forced cases.

## F. Pruned candidate list and top five unported picks (2026-12-01, AFK)

**Owner instruction (2026-12-01):** remove old and unpopular families, and those this PC cannot run; then pick the five most downloaded of the ones we do not have yet. Sections A to E are kept as the history of how the list was built. This section is the current list.

**Criteria (my choices, stated so they can be changed):**
- **Cannot run here:** the smallest real GGUF quant is above 40 GB (the budget the repo's scout runs already use). Measured where a number is given; otherwise removed on the family size class from section B7, and marked as not measured.
- **Unpopular:** the best-matching GGUF repo has under 5,000 downloads in the last 30 days (Hugging Face `downloads` field). This is one repo per family, found by name search, not a family total.
- **Old:** released before 2024, from my own knowledge of the release dates. These are not measured.
- **Not a verified match:** the GGUF's own `general.architecture` does not match the family, or no GGUF was found.

**Removed.**

| Reason | Families |
|---|---|
| Cannot run here, measured | `step35` (Step-3.5-Flash, 197B parameters, from the repo's own count) |
| Cannot run here, size class (not measured) | `grok` (314B), `arctic` (480B), `minimax-01` (456B), `mistral-large4` (675B), `minimax-m2`, `minimax-m3`, `dbrx` (132B), `dots1` (142B), `grovemoe`, `bailingmoe` |
| Old | `t5` (2019; an encoder), `gptj` (2021), `baichuan` (2023), `chatglm` (2023), `deci` (2023; no GGUF found), `plamo` (2023), `deepseek` v1 (2023; its GGUF declares `llama`, already served) |
| Unpopular (under 5,000 downloads in 30 days) | `chatglm` 1,860; `plm` 612; `limite` 1,111; `metis16` 1,790; `arwkv7` 2,326; `talkie` 2,075; `mamba2` 3,619; `jina-bert-v3` 2,600; `baichuan` 2,515; `hrm_text` 4,225; `grovemoe` 4,020; `dots1` 3,990; `bailingmoe` 4,313; `plamo2` 1,114; `neo-bert` 278; `eurobert` 40; `pangu-embedded` 18 |
| Not a verified match | `sensenova_u1` (its GGUF declares `sensenova_loop`, not `sensenova_u1`, so the family is unconfirmed; 164,965 downloads, held back for a check); `beam` (its GGUF declares `bailingmoe3`, already wave item 22); `tiny-voca` (no `general.architecture`); `maion-coder`, `cohere2moe`, `exaone-moe`, `hy_v3` (no GGUF found) |

**Kept but not in the top five (runnable, not measured beyond the numbers below):** `xing4_0` (16,489 downloads, 31B), `maple` (10,820, 20B, Q4 5.0 GB), `zaya1` (5,982, 8.8B, smallest 3.7 GB), `command-r` (18,720, 35B; released 2024, so kept).

**Top five unported picks (verified from the GGUF metadata and file listing, 2026-12-01):**

| Rank | Family | Repo | 30-day downloads | Parameters | Smallest real quant | Notes |
|---|---|---|---|---|---|---|
| 1 | `mellum` | `JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF` | 151,872 | 12.1B total | Q4_K_M 8.1 GB | iSWA window 1024, YaRN on full layers (the wave-plan item in section E). Section B7 called it large; the file is 8 GB, so it is removed from that list. |
| 2 | `qwen3vlmoe` | `Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF` | 75,004 | 30.5B total | Q4_K_M 18.6 GB | MoE variant of the admitted `qwen3vl`; vision needs the mmproj file. |
| 3 | `clover_moe` | `Diffuspace/Clover-35B-A3B-Preview-GGUF` | 60,058 | 34.7B total | Q4_0 19.6 GB | Preview model; the GGUF declares `clover_moe`, matching the llama.cpp name. |
| 4 | `kimi-linear` | `bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF` | 50,272 | 49.1B total | IQ1_S 10.5 GB | Measured smallest is IQ1_S, a low-quality quant. The Q4 size is not measured. Section B7 called it large; the smallest file says otherwise. |
| 5 | `clef` | `ggml-org/Clef-Flash-GGUF` | 47,523 | 9.1B total | Q4_K_M 6.7 GB | Declares `clef`, matching the llama.cpp name. |

**Not in the top five, but the one already chosen:** `seed_oss` (`unsloth/Seed-OSS-36B-Instruct-GGUF`, 40,915 downloads, IQ4_XS 19.5 GB) ranks sixth by downloads. It stays the active port in section E, chosen on 2026-11-30, and is not replaced by this list.

**Next:** the ranking in section C still applies to the five picks. Scout the next one with `stingray scout -r`, which reads the GGUF index only and needs no weights. A port starts only after the checkpoint is confirmed present locally (rule 14).

### F.1 Progress, first loop tick (2026-12-01, AFK)

**1. `mellum` (JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF, revision `42f68c5f5397`)**
- **Scout (`stingray scout -r ... -f Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf --budget 40G -c 4096`, GGUF index only):** the header reads as `general.architecture = mellum`, 47 metadata keys, 339 tensors, licence Apache-2.0. Hypothesis, not proof: structurally identical to the admitted `qwen3moe` (15 of 15 tensor patterns shared, 0 differences), with per-head RMS norm on Q and K. Not registered, so `ModelCompatibility` refuses it. The working set is unknown because the architecture has no state layout yet, so execution is blocked. Static inspection passed.
- **Checkpoint:** not on any local drive before this tick. Downloaded to `E:\_models\llm\mellum2.1-12b-thinking\Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf` (7.52 GiB) at the scouted revision. The download was in progress at the time of writing. H: had 15 GB free before it, so about 7 GB remain.
- **Next:** finish the download, then `stingray hash` to pin the SHA-256 (the scout reports `ecc4d5b8…` for the Hugging Face copy). A golden needs the newer llama.cpp oracle at `36d818e16`. The b10306 oracle does not list `mellum`, so the build (wave-plan item 12) is needed first. Only then `capture-golden` and `admit-arch`, and the admission rule applies. A port is not started until the golden shows whether `mellum` can share the `qwen3moe` code path.

**2–5. `qwen3vlmoe`, `clover_moe`, `kimi-linear`, `clef`.** No checkpoint on any local drive. The files named `Qwen3VL-2B` and `kimi-vl-a3b` on F: are different models from these picks, so they do not count. Not scouted yet; they follow `mellum` in order.

**Disk:** H: is the only drive with room (C: 0.7 GB, D: 52 MB, E: 3.6 GB, F: 3.1 GB). Nothing was deleted. The existing checkpoints on H: (for example GLM-4.5-Air 45 GB, Nous-Hermes-2-Mixtral 26 GB) are not mine to remove without the owner's say-so.

**Owner rule on checkpoints (2026-12-01):** a port's checkpoint is deleted to free disk only once that port is fully finished: golden verified, admitted, and the DRY and performance passes done (CLAUDE.md rule 7). Until then it is kept. Checkpoints that belong to other work are not touched without the owner's say-so.

### F.2 `mellum`: reference read and oracle build (loop tick 2, 2026-12-01)

- **llama.cpp reference (`examples/llama.cpp/llama.cpp`, checked out at `36d818e16`), `src/models/mellum.cpp`, 373 lines.** The per-layer computation is standard: RMS norm, QKV, per-head RMS norm on Q and K, RoPE on Q and K, attention scale 1/sqrt(head dim), residual, RMS norm, then a softmax-gated MoE with SiLU and normalised expert weights, and a residual. Output norm, then the LM head. The MTP block (`nextn`) is loaded for speculative decoding only and is not part of base generation.
- **What the scout's `qwen3moe` match hides:** the model is interleaved sliding-window attention (`n_swa` from the header, a per-layer pattern). Sliding-window layers use **plain RoPE**: `ext_factor` 0, `attn_factor` 1, `beta_fast` 32, `beta_slow` 1, and their own base (`rope_freq_base_swa`). Full-attention layers use the checkpoint's normal RoPE, including YaRN. OpenTail's `qwen3moe` path has neither a per-layer window nor per-layer RoPE, so mellum is a variant to implement, not an alias. This is the answer to the alias question in the scout's "next_actions" item 1.
- **Size class:** `n_layer` 28 maps to 12B-A2.5B.
- **Oracle:** `tools/llama.cpp` is b10306, which does not list `mellum`. The `examples/llama.cpp/llama.cpp/build` directory had only the ggml DLLs, so the oracle had to be built. Started 2026-12-01 at 23:57 in the background: `cmake --build build --config Release -j 8 --target llama-cli llama-tokenize llama-perplexity`, log in the scratchpad (`build_llama_oracle.log`). Free RAM before the build: 43.4 of 63.3 GiB.
- **Checkpoint:** the download was at 6.86 GB of 8.07 GB at 23:56. It still needs its SHA-256 pinned (`stingray hash`) before any golden.

### F.3 `mellum`: checkpoint pinned, oracle rebuilt (loop tick 3, 2026-12-02)

- **Checkpoint pinned.** `E:\_models\llm\mellum2.1-12b-thinking\Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf`, 8,071,295,264 bytes. SHA-256 `ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755`, the same value scout read from the Hugging Face index at revision `42f68c5f`.
- **Why the first oracle build failed.** C: was at 0 bytes free while the build ran, so the MSVC compiler could not write its temporary files (`MSB6003`, a "could not find a part of path" error during the compiler test). Once the owner freed space, C: had about 16 GB free. The build directory was reconfigured with the same generator and no platform flag, and the build of `llama-cli`, `llama-tokenize` and `llama-perplexity` at `36d818e16` was restarted in the background (log in the scratchpad as `build_llama_oracle2.log`).
- **Disk.** The mellum checkpoint is on H: (about 6.8 GB free after it). The oracle build is in the repo's build directory on C:. Nothing was deleted.

### F.4 `mellum`: independent golden captured (loop tick 4, 2026-12-02)

- **Oracle.** `llama-cli`, `llama-tokenize`, `llama-perplexity` and `llama-completion` built from `examples/llama.cpp/llama.cpp` at `36d818e16` (`llama-cli --version`: build 12727, commit 36d818e16). The build is CPU only, with `GGML_VULKAN=OFF`. The first attempts failed inside the Vulkan shader generator's compiler test, and the disk-full cause was separate.
- **Prompt tokens.** `"The capital of France is"` tokenises to `[629, 5782, 332, 8438, 359]` (llama-tokenize, same checkpoint).
- **Golden (raw completion, greedy: `--temp 0 --top-k 1`, 24 tokens, `llama-completion`, no chat template):**
  ` Paris.\nParis is known for landmarks like the Eiffel Tower and the Louvre Museum.\nParis is a global center`
  Saved as `mellum_golden_completion.txt` in the scratchpad. The first run through `llama-cli` applied the model's chat template and went into thinking mode, so it is not the golden.
- **What this shows.** The oracle loads `mellum` and produces coherent output at 36d818e16, so the checkpoint is good and the reference is usable. It does not yet show OpenTail matches it.
- **Still open for `mellum`:** the port. OpenTail refuses `mellum` until it has a descriptor with its sliding-window layers and per-layer RoPE (see F.2). Admission follows the playbook: a golden match on this prompt, a second prompt, timed real-weight runs, the STATUS row. No admission is claimed here.

### F.5 `mellum`: what the port needs (loop tick 5, 2026-12-02)

**Metadata from the checkpoint (scout report, GGUF only):** 28 layers; 32 query heads and 4 KV heads; head dimension 128; embedding 2304; `attention.sliding_window` 1024 with a 28-entry `sliding_window_pattern`; RoPE base 500000 for both full and SWA layers (`rope.freq_base_swa` is set to the same value); YaRN on the full layers only (factor 16, original context 8192, `yarn_attn_factor` 1.2772589, beta_fast 32, beta_slow 1); 64 experts, 8 used, expert FFN length 896; softmax gating with normalised top-k weights; QK RMS-norm.

**Tokenizer:** `tokenizer.ggml.pre = mellum2`. llama.cpp's `mellum2` is two regexes: `\p{N}`, then the GPT-2 pattern. OpenTail's `PreTokenizerPatterns.cs` already maps `mellum2` to `SingleDigit()` then `Gpt2()`. This looks correct and must be confirmed against the golden's token ids `[629, 5782, 332, 8438, 359]`.

**Closest existing code:**
- Base: `qwen3moe` (`QwenArchitectures.cs`), which has the QK-norm and MoE pieces.
- Per-layer sliding window and RoPE: `LagunaArchitecture.cs` already sets `IsSwaLayer`, `SlidingWindowSize`, `RopeThetaSwa`, and per-layer `LayerRopeDim`. Laguna is ported but not admitted, so its path has no real-weight receipt yet. Reusing its mechanism is a structural match, not a verified one.

**Port steps (none started in code):**
1. A `MellumArchitecture.cs` descriptor with `Status = NotAdmitted` and a `RefusalReason` (rule 14), registered in `BuiltInArchitectures.cs`. Its semantics: `IsSwaLayer` from `sliding_window_pattern`; `SlidingWindowSize` 1024; `RopeThetaSwa` 500000; plain RoPE on SWA layers and YaRN (factor 16, attn factor 1.2772589) on full layers, as the reference's `get_rope_params` does.
2. Structural tests (synthetic, like the other families) and a check that the tokenizer ids match the golden.
3. A real-weight comparison against the golden tokens. No admission until that passes, and then the admission playbook applies (a second prompt, timed runs, the STATUS row).

**Still open:** the forward-pass numerics on real weights, and the tokenizer check. Both are unverified until step 3.

### F.6 `mellum`: first engine run against the golden (loop tick 6, 2026-12-02)

- **Descriptor committed, NotAdmitted** (`src/OpenTail.Stingray.Engine/Architectures/MellumArchitecture.cs`): `ArchitectureDescriptorContractTests` 11 of 11 pass; `ArchitectureCapabilitiesBaselineTests` 14 of 14 pass after the one intended baseline line.
- **Engine run, same settings as the golden:** the checkpoint loads (28 layers, 2304 wide, head dim 128, 98304 vocab). The run needs `STINGRAY_DIAGNOSTIC_ALLOW_UNSUPPORTED_ARCH=1`, the local-only switch for a NotAdmitted descriptor (admission status unchanged). Prompt tokens match the oracle exactly: `629, 5782, 332, 8438, 359`.
- **Output, greedy, repeat penalty off, CPU:**
  - OpenTail: ` Paris.\nParis is the political, cultural, and economic center of France.\nParis is known for landmarks like the`
  - Oracle (llama-completion, 36d818e16): ` Paris.\nParis is known for landmarks like the Eiffel Tower and the Louvre Museum.\nParis is a global center`
  - The first six tokens agree. The first divergence is the token after `Paris is`: OpenTail picks ` the`, the oracle picks ` known`.
- **Checked and ruled out as the cause:**
  - YaRN magnitude: `yarn_attn_factor` (1.27726) is a key llama.cpp's loader does not read, so the reference uses 1.0 and OpenTail's `RopeAttnFactor` is also 1.0. The magnitude that does apply, `1 + 0.1·ln(16) = 1.277`, is computed on both sides.
  - Sliding-window pattern: `[true, true, true, false, …]`, where `true` is a sliding-window layer in both implementations.
  - Tokenizer: the prompt ids match exactly.
- **Open:** whether this is a near-tie in the logits (float rounding flips it) or a real difference. A logit-bias probe on the oracle (penalising ` known` at −0.5, −1, −2) was started to measure the margin. If the switch happens at a small bias, it is a near-tie, and the admission rule decides what to do (owner decision on NearTie, as for other families). If it does not, a real divergence exists and the port needs a fix before admission.
- **Not admitted.** This is not a golden match.

### F.7 `mellum`: logit-bias probe result (loop tick 7, 2026-12-02)

Oracle (llama-completion at 36d818e16, greedy, `-no-cnv`) with a logit bias on the token ` known` (id 2242), prompt `The capital of France is`:

| Bias on ` known` | Continuation |
|---|---|
| none | ` Paris.\nParis is known for landmarks like the Eiffel Tower …` |
| −0.5 | ` Paris.\nParis is known for landmarks` |
| −1.0 | ` Paris.\nParis is located in the …` |
| −2.0 | ` Paris.\nParis is located in the …` |

So ` known` is ahead of its next-best alternative by between 0.5 and 1.0 logits in the oracle. That margin is far larger than float rounding, so the divergence is not a near-tie. OpenTail's engine chose ` the` at the same step, which means its logits differ from the oracle's by at least about half a logit on some token. This is a real numerical difference in the forward pass, and the port is not yet correct.

An earlier probe attempt was invalid. It omitted `-no-cnv`, so the run went through the chat template; it was stopped and rerun, and the table above is from the rerun.

**Open:** localise the difference. The established method for this project is a per-token NLL comparison against llama.cpp on the same text (see the numerics investigation method in `docs/reference/numerics-investigation-method.md`). It would show whether the error is already present at the first positions or only grows with depth. Candidates to check, in order: YaRN correction dims and mscale on the full layers (layers 3, 7, …), the plain RoPE table on sliding-window layers, and QK-norm on the MoE path.

### F.8 `mellum`: teacher-forced golden and admission check (loop tick 8, 2026-12-02)

- **Golden captured** with `stingray capture-golden` (`--mode teacherForced`, 24 tokens, case `france_short`) through `llama-server` and `llama-tokenize` built at 36d818e16 (CPU, Q4_K_M). Tokenizer agreement with llama-tokenize on the prompt: yes. The file is in the scratchpad (`mellum.golden.json`); it has no machine paths.
- **Admission check** (`stingray admit-arch --golden`, with the local diagnostic switch set): **FAIL (Diverged)**. 19 of 24 positions match, 14 of them confident (the rule needs 10, so the confident count is not the blocker). The first divergence is at position 5 (the sixth generated token): expected `2242` (` known`), got `302` (` the`). The reference's margin there is 0.883 logits, and OpenTail's gap is 0.607 the other way, a swing of about 1.5 logits. A float-rounding difference cannot explain that.
- **Ruled out (checked against the reference source, not assumed):**
  - YaRN parameters: `rope.scaling.factor` 16, `original_context_length` 8192, `yarn_beta_fast` 32, `yarn_beta_slow` 1 are all read, and `yarn_log_multiplier` is absent (0), so the reference takes its `else` branch.
  - YaRN magnitude: the reference sets its context attention factor to `1.277 × 1/1.277 = 1.0`, and ggml's rope then multiplies by `1 + 0.1·ln 16 = 1.277` on the full layers. `BuildYarnRopeTable` applies the same 1.277 to cos and sin, so q·k matches. The ramp, the correction dimensions and the frequency mixing also match ggml line by line.
  - Frequency-factor tensor: the checkpoint has no `rope_freqs` tensor.
  - Sliding-window pattern direction and tokenizer, as in F.6.
- **Next candidates** (not yet tested): the MoE path (gating normalisation and any expert weight scale), QK-norm order against RoPE on the MoE blocks, and attention numerics. If those agree, compare per-layer hidden states with the reference's eval callback, which the numerics method describes.
