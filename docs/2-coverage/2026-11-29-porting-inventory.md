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

| Family (registry id) | Status | Local checkpoint | Size | Next step |
|---|---|---|---|---|
| `refact` | NotAdmitted | `E:\_models\refact-1.6b-q8` (FIM variant, Q8_0) | 1.57 GB | scout, golden, timed run |
| `spark2_5` (top group) | NotAdmitted | `E:\_models\spark-x2.6-4b` (Q4_K_M) | 3.30 GB | scout, golden, timed run |
| `nanbeige` | NotAdmitted | `models\_models\nanbeige42-3b-q8` (Nanbeige4.2-3B Q8_0) | 4.13 GB | scout, golden, timed run |
| `smallthinker` | NotAdmitted | `E:\_models\smallthinker-4b` (Q8_0) | 4.23 GB | scout, golden, timed run |
| `minicpm3` | NotAdmitted | `E:\_models\minicpm3-4b-f16` (F16) | 7.59 GB | scout, golden, timed run |
| `bailingmoe3` | NotAdmitted | `E:\_models\ling3-tiny-q8` (Ling-3.0-tiny Q8_0) | 7.83 GB | scout, golden, timed run |
| `bailingmoe2` | NotAdmitted | `E:\_models\ring-mini-2-q8` (Ring-mini-2.0 Q8_0; MoE) | 16.12 GB | scout (RAM gate), golden, timed run |
| `laguna` (top group) | NotAdmitted | `E:\_models\laguna-xs-2.1` (Q4_K_M) | 18.88 GB | scout, golden, timed run |
| `nemotron_h_moe` (top group) | NotAdmitted | `E:\_models\nemotron-3.5-lightning-30b-a3b` (Q4_0) | 17.60 GB | scout first: confirm the GGUF's `general.architecture` before any claim |
| `diffusion-gemma` | NotAdmitted | `E:\_models\diffusiongemma-26b-a4b-it-gguf` (Q4_K_M) | 15.65 GB | diffusion LM with its own port plan (`2026-10-03-diffusiongemma-port-plan.md`) |
| `flint` | NotAdmitted | `H:\_models\flint-slice-l6-e32` (3.52 GB); `flint-q4kxl` (23.3 GB) | 3.5 / 23.3 GB | **Owner decision (NearTie) pending. Do not act.** |

### A2. Not admitted, no usable checkpoint here

| Family | Status | Local state | Next step |
|---|---|---|---|
| `deepseek4` | NotAdmitted | `E:\_models\deepseek-v4-flash` (three shards, about 77 GB) | larger than the 63 GB host RAM; run scout with `--budget` to get the gate's verdict |
| `glm-dsa` | NotAdmitted | `E:\_models\glm53-flash` (IQ1_S, about 87 GB) | same as deepseek4 |
| `glm5next`, `deepseek41`, `deepseek32` | NotAdmitted | none found | find or download a checkpoint |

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

`bitnet` is worth a closer look. The engine already reads the ternary types `TQ1_0` and `TQ2_0` (`src/OpenTail.Stingray.Core/Tensor.cs`, `src/OpenTail.Stingray.Cpu/Dequantize.cs`), so its new work is the architecture itself: attention and FFN sub-norms (`src/models/bitnet.cpp` lines 24, 36, 93, 127). No BitNet checkpoint is local; one would need a download.

## C. Ranking for the next work (value on CPU, cost, blocker)

1. **Verify A1, in size order:** `refact` (1.57 GB), `spark2_5` (3.30 GB), `nanbeige` (4.13 GB), `smallthinker` (4.23 GB), `minicpm3` (7.59 GB), `bailingmoe3` (7.83 GB), `bailingmoe2` (16.12 GB), `laguna` (18.88 GB). `nemotron_h_moe` joins once scout confirms its architecture. Each: scout (rule 15, with the real `--budget`), tokenizer and tensor triage with `admit-arch`, a reference token sequence from llama-server 36d818e16 or `llama-tokenize`, a token-for-token comparison, then timed runs. A family that fails is recorded as a blocker, not forced. A family that is admitted gets its descriptor status, its STATUS row and a golden together (rule 14).
2. **Ports from B, once a checkpoint is in hand:** `bitnet` (new sub-norms, a download needed), `qwen3vlmoe` (a variant of an admitted VL family), `cohere2moe` and `exaone-moe` (variants). Each needs a checkpoint first.
3. **Not now:** `deepseek4`, `glm-dsa` (checkpoints exceed the host RAM; scout's gate must decide first). Section B7 (large MoE). Section B4 (not decoders). `diffusion-gemma` (its own port plan). `flint` (owner decision).

## D. Open items and blockers

- Owner decision: flint admission under NearTie. Not acted on.
- Blocked: `neo-bert`, `eurobert` (no GGUF or converter in the pinned tree).
- Stale comment: the bottom group of `BuiltInArchitectures.cs` is headed "Ported, not verified" but holds ten admitted families (A3). A comment-only fix, to be made in a code commit.
- Not checked: scout output for the candidates other than openelm; the TensorSharp comparison; the identity of the section B5 names; the licences of the local checkpoints (not raised, owner rule).
