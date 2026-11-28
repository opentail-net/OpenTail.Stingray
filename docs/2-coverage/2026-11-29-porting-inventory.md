# Porting inventory: architectures the registry does not admit (2026-11-29)

Owner standing instruction (handover step 4): list the llama.cpp and TensorSharp architectures the OpenTail registry does not admit, rank them by value on CPU, then verify or port one at a time with golden, mutants and a STATUS row. Playbook: [architecture-admission-agent-playbook.md](../reference/architecture-admission-agent-playbook.md). Rule 14: a family ported before a real checkpoint was checked stays not admitted.

## Method and sources

- **Reference:** llama.cpp 36d818e16, checked out at `examples/llama.cpp/llama.cpp` (git-ignored; present on this machine only). Architecture names come from the `LLM_ARCH` table in `src/llama-arch.cpp` (306 entries, 181 unique names). Source files are in `src/models/` (188 files); their line counts are an effort proxy only.
- **Registry:** the `Id = "..."` strings in `src/OpenTail.Stingray.Engine` (`BuiltInArchitectures.cs` lists the descriptors; the bottom group, "Ported, not verified", holds 23). Comparing the two sets gives 94 llama.cpp names with no descriptor.
- **Local checkpoints:** the folders on `E:\_models`, `F:\_models`, `H:\_models` and `models\_models`, listed and sized on 2026-11-29. A checkpoint is "present" only if a GGUF is in the folder.
- **TensorSharp:** `examples/TensorSharp/TensorSharp` exists, but it is not yet compared with the registry; that comparison is part of step B below.
- **Not done in this inventory:** scout runs (rule 15), reference runs, downloads, licence checks, and identification of the names marked "unidentified".

## A. Ported but not verified (in the registry, not admitted)

Rule 14 applies: these are refused until a real checkpoint, an independent reference, timed runs and a STATUS row all exist. Local checkpoints are already on disk for most, so verification needs no new port code.

| Family (registry id) | Local checkpoint | Size | Next step |
|---|---|---|---|
| `openelm` | `E:\_models\openelm-270m-q8` (OpenELM-270M Q8_0) | 0.27 GB | scout, golden, timed run |
| `mamba` | `E:\_models\mamba-130m-f16` (mamba-130m-hf F16) | 0.25 GB | scout, golden, timed run |
| `falcon-h1` | `E:\_models\falcon-h1-05b` (Q8_0); `falcon-h1-05b-f16` (BF16) | 0.52 / 0.97 GB | scout, golden, timed run |
| `k2-horizon` | `E:\_models\k2-horizon-1b` (Q8_0) | 1.07 GB | scout, golden, timed run |
| `bloom` | `E:\_models\bloom-560m-f16` | 1.53 GB | scout, golden, timed run |
| `refact` | `E:\_models\refact-1.6b-q8` (FIM variant) | 1.57 GB | scout, golden, timed run |
| `nanbeige` | `models\_models\nanbeige42-3b-q8` (Nanbeige4.2-3B Q8_0) | 4.13 GB | scout, golden, timed run |
| `smallthinker` | `E:\_models\smallthinker-4b` (Q8_0) | 4.23 GB | scout, golden, timed run |
| `arcee` (AFM) | `E:\_models\afm-4.5b` (AFM-4.5B Q8_0) | 4.58 GB | scout, golden, timed run |
| `jamba` | `E:\_models\jamba3b-f16` (jamba-reasoning-3b F16) | 5.96 GB | scout, golden, timed run |
| `mpt` | `E:\_models\mpt-7b-q8` | 6.58 GB | scout, golden, timed run |
| `minicpm3` | `E:\_models\minicpm3-4b-f16` | 7.59 GB | scout, golden, timed run |
| `bailingmoe3` | `E:\_models\ling3-tiny-q8` (Ling-3.0-tiny Q8_0) | 7.83 GB | scout, golden, timed run |
| `bailingmoe2` | `E:\_models\ring-mini-2-q8` (Ring-mini-2.0 Q8_0) | 16.12 GB | scout, golden; MoE, check the RAM gate |
| `laguna` (top group of the registry; memory records it as ported, not admitted, commit 3699d751; not re-checked here) | `E:\_models\laguna-xs-2.1` (Q4_K_M) | 18.88 GB | confirm the status in STATUS.md first, then verify |
| `diffusiongemma` | `E:\_models\diffusiongemma-26b-a4b-it-gguf` (Q4_K_M) | 15.65 GB | diffusion LM, separate runtime; the port plan `2026-10-03-diffusiongemma-port-plan.md` owns it |
| `flint` | `H:\_models\flint-slice-l6-e32` (3.5 GB); `flint-q4kxl` (23.3 GB) | 3.52 / 23.3 GB | **Owner decision (NearTie) pending. Do not act.** |
| `qwen4exp` | `E:\_models\qwen38-flash-next` (three shards, about 67 GB in total) | 67 GB | exceeds the 63 GB host RAM; scout's budget gate has not run. Also see the conflict below. |
| `deepseek4` | `E:\_models\deepseek-v4-flash` (three shards, about 77 GB) | 77 GB | exceeds the host RAM; scout gate not run |
| `glm-dsa` | `E:\_models\glm53-flash` (IQ1_S, about 87 GB) | 87 GB | exceeds the host RAM; scout gate not run |
| `glm5-next`, `deepseek41`, `deepseek32`, `ernie4_5-moe` | none found (`E:\_models\ernie45-21b-a3b` may be the MoE; check with scout) | - | find or download a checkpoint; not checked further |

**Conflict to record, not resolved here:** `docs/00-current-work.md` section 2 says "Qwen 3.8 Flash Next (`qwen4exp`), admitted 2026-11-09", but the registry lists `qwen4exp` in the "Ported, not verified" group. Someone must reconcile them; I did not change either.

## B. Not ported: 94 llama.cpp names with no descriptor

Grouped by what they are. Effort is the line count of the llama.cpp file (a proxy, not an estimate of our port work). Value is my judgement from the family and its size, to be checked with scout before any port.

**B1. Encoders (partly served already).** `bert`, `nomic-bert`, `jina-bert-v2` are served by the GGUF encoder config (`src/OpenTail.Stingray.Engine/Encoders/EncoderConfig.cs`, lines 71 to 97). `modern-bert` is done (encoder track). Not served: `jina-bert-v3` (66 lines, same file as v2), `neo-bert` (123) and `eurobert` (113), blocked because the handover records no GGUF and no converter in the pinned tree. `gemma-embedding` and `gemma-embedding2` (168): `GemmaEmbeddingSyntheticTests` exist, so check how far the Gemma path serves them before porting. `nomic-bert-moe` (56), `pangu-embedded` (160), `t5` (368) and `t5encoder` (44) are not checked. `llama-embed` (6) and `mistral4` (6) are stubs.

**B2. Speech and audio (the audio track owns these).** `kokoro` (145), `pockettts` (135), `moshi` (132), `wavtokenizer-dec` (262), `zonos3` (351), `qwen3tts` (3, stub). Kokoro already has a GGUF locally (`F:\_models\kokoro-82m-q8_0.gguf`).

**B3. Vision and multimodal.** `clip` (18, dummy in llama-quantize), `cogvlm` (174), `chameleon` (193), `hunyuan_vl` (14, stub), `sensenova_u1` (192), `qwen3vlmoe` (177). `qwen3vlmoe` is the MoE variant of `qwen3vl`, which is admitted, so it is a cheap candidate once a checkpoint is found (none local).

**B4. Not standalone decoders.** Diffusion language models: `llada` (156), `llada-moe` (152), `dream` (133), `rnd1` (167). Draft heads for speculative decoding: `eagle3` (325), `gemma4-assistant` (197), `dflash` (635). These need a non-autoregressive runtime or a draft-model path, not a decoder port.

**B5. Unidentified.** `(unknown)`, `beam` (255), `clover_moe` (428), `clef` (641), `domynedge` (no file), `gptj` (no file), `graniteswitch` (no file), `tiny-voca` (171), `vllm-decision2` (185), `xing4_0` (820), `maion-coder` (145), `maple` (141), `limite` (265), `ricursive` (229), `hrm_text` (217), `talkie` (140), `sensenova_u1` (above). Read each file's header and scout before ranking.

**B6. Variants of admitted families (cheap, check checkpoints).** `granite_swa` (uses `granite-hybrid.cpp`; the granite hybrid is admitted), `rwkv6qwen2` (RWKV6 is admitted), `arwkv7` (RWKV7 is admitted), `cohere2moe` (413; Cohere2 is admitted), `exaone-moe` (238; Exaone is admitted), `qwen3vlmoe` (above), `nemotron` (dense, 142; the hybrid `nemotron_h` is ported and `nemotron_h_moe` is in the top group).

**B7. Large or frontier MoE (value limited by the 63 GB host; effort high).** `arctic` (169), `dbrx` (143), `grok` (212), `minimax-01` (473), `minimax-m2` (noted "too large" in the backlog), `minimax-m3` (473), `kimi-linear`, `kimi-k3`, `kimi-k31` (605), `mistral-large4` (467), `hy_v3`, `hy_v4` (363), `step35` (532), `inkling2` (483), `inkling2_loop` (123), `zaya1` (337), `mellum` (373), `metis16` (403), `dots1` (189), `dots3note` (438), `grovemoe` (189), `bailingmoe` (166), `plm` (196).

**B8. Dense or older decoders (lower value on CPU).** `baichuan` (141), `chatglm` (150), `command-r` (140; 35B class), `deci` (184), `deepseek` (186, v1), `plamo` (125), `plamo2` (418), `plamo3` (179), `seed_oss` (140; 36B dense), `mamba2` (88; the `mamba` family is in section A), `bitnet` (159).

`bitnet` is worth a closer look. The engine already reads the ternary types `TQ1_0` and `TQ2_0` (`src/OpenTail.Stingray.Core/Tensor.cs`, `src/OpenTail.Stingray.Cpu/Dequantize.cs`), so its new work is the architecture itself: attention and FFN sub-norms (`src/models/bitnet.cpp` lines 24, 36, 93, 127). No BitNet checkpoint is local; one would need a download.

## C. Ranking for the next work (value on CPU, cost, blocker)

1. **Verify section A's small checkpoints first**, in size order: `openelm`, `mamba`, `falcon-h1`, `k2-horizon`, `bloom`, `refact`, `nanbeige`, `smallthinker`, `arcee`. Cost: scout, a golden against llama-server 36d818e16, a timed run. No new code is expected. Admission follows rule 14 and the playbook; a family that fails is recorded as a blocker, not forced.
2. **Then the mid-size section A checkpoints:** `jamba`, `mpt`, `minicpm3`, `bailingmoe3`, `bailingmoe2`, `laguna`.
3. **Ports from B, after a checkpoint is in hand:** `bitnet` (new sub-norms, CPU value, a download needed); `qwen3vlmoe` (a variant of an admitted VL family); `cohere2moe` and `exaone-moe` (variants). Each needs a checkpoint first.
4. **Not now:** `qwen4exp`, `deepseek4`, `glm-dsa` (checkpoints exceed the host RAM; scout's gate must decide). Section B7 (large MoE). Section B4 (not decoders). `diffusiongemma` (its own port plan). `flint` (owner decision).

## D. Open items and blockers

- Owner decision: flint admission under NearTie. Not acted on.
- Blocked: `neo-bert`, `eurobert` (no GGUF or converter in the pinned tree).
- Conflict: `qwen4exp` admitted (backlog) vs not verified (registry). Record and reconcile.
- Not checked: scout output for every candidate; the TensorSharp comparison (`examples/TensorSharp/TensorSharp` is not yet compared with the registry); licences of the local checkpoints; the identity of the section B5 names.
