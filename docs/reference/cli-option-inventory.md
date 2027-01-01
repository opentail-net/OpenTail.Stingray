# CLI option inventory — generated from source
> **OpenBLAS: never use it. It must not be loaded, run, measured or enabled in OpenTail.Stingray (owner directive 2026-11-25; see CLAUDE.md). The opt-in gate in BlasInterop.cs stays as a guard.**

**Generated:** by `scripts/gen-cli-option-inventory.ps1`, which scans `[CommandOption]` /
`[Description]` pairs under `src/OpenTail.Stingray.Cli`. Last regenerated **2026-12-27**, seven rows added by hand on 2027-01-01, recording
**368 option declarations** across 34 command files — the same count the
`StaticPlanConfigurationTests` guard enforces against source. (Reconciled 12 rows of drift, caught
by CI failing `CliOptionInventory_DeclaredCountMatchesSource` on `main`: three new commands —
`AdmitArchCommand`, `GenVisionScaffoldCommand` and `PullCommand`, see `docs/reference/061-coverage-tooling.md` —
plus `ImageCommand`'s `--clip-g`. Six existing descriptions were refreshed from source. **The 12 new
rows are unclassified**, as are 8 `ImageCommand` rows (`--control-image`, `--control-net`,
`--control-strength`, `--init-image`, `--mask-image`, `--sampler`, `--strength`, `--video-frames`)
that were already blank; they need the classification pass described below. 2026-09-28: `ModelsCommand` and
`SetupCommand` added, docs/103 item 16; 2026-10-01: `GgufTransplantCommand` (6 rows, classified `expert`; docs/1-correctness/08); the script's attribute regex now also matches named arguments such as
`Positional = true`. 2026-10-05, reconciled by hand because the generator needs PowerShell: `CalibrateCommand` added (4 rows, unclassified: `--no-gpu`, `--no-save`, `--seconds`, `--tokens`), and the `SttCommand --model` description refreshed to include `citrinet`.)

2026-12-27: `AudioCommand --cfg-scale` added for Stable Audio guidance comparisons and classified `stable`. 2027-01-01: `DiarizeCommand` (3 rows), and `--speakers`, `--speakers-model` and `--words` of `SttCommand` and `TranscribeCommand`.

The tables below are no longer hand-maintained. Regenerate with the script rather than editing rows
by hand; `-Check` exits non-zero when they are stale.

**Generator bug found and fixed 2026-08-15.** The description parser only matched
`[Description("...")]` on a single line, so any multi-line concatenated attribute
(`[Description("..." + "..." + "...")]`, used for the longer option descriptions) silently produced
a blank cell â three rows (`RunCommand`'s `--device`, `--thinking`, `--tq-mode`) had real, detailed
descriptions in source that never made it into this doc. The parser now accumulates lines from the
attribute's opening to its closing `)]` and concatenates every quoted segment, which also correctly
handles the ordinary single-line case. Re-running after the fix reproduced the same 153-row count
with all three descriptions now populated â a pure information gain, no row/count change.

The **Class** column is hand classification, and the generator preserves existing values by command
+ option name, so a regeneration never discards it. **Classification was complete for every row
as of 2026-09-01** (20 rows are blank now; see above) â this was the outstanding half of Phase 0 deliverable 1 of
`2026-11-08-product-plan.md`, alongside the same pass on `env-var-inventory.md`.

The declared source count is test-guarded by
`StaticPlanConfigurationTests.CliOptionInventory_DeclaredCountMatchesSource`. That guard detects the
next drift immediately; it does not substitute for re-running the classification pass on any new row
that arrives blank.

Companion to `env-var-inventory.md`; together they are the starting point for the configuration work
in `2026-11-08-product-plan.md`. A current source-backed inventory is required before
the precedence chain (`CLI pin > profile > host > environment > default`) can be specified.

Class meanings (deliberately prose, not a table â a `` | `class-name` | `` row here would be
indistinguishable from an actual option row to the row-count guard below, which is exactly the
kind of accidental collision that guard exists to catch):

- **stable** â supported user configuration, the ordinary/documented way to use this flag or
  command. Belongs in profiles and effective-config output where the underlying setting is itself
  profile-worthy (RunCommand's generation/serving flags); for the introspection/diagnostic commands
  (Doctor, InspectKv, ListEnv/Metadata/Models/Tensors, ShowTemplate, Status) it means "the normal
  invocation," not "belongs in a generation profile" â those commands aren't part of the profile
  surface at all.
- **expert** â supported but sharp-edged; documented, not surfaced by default; a real operational
  lever for a sophisticated operator.
- **diagnostic** â troubleshooting only. Never written to a profile.
- **experimental** â may change or vanish without notice. Must never become a default. Used here
  specifically for the DSpark flags (parked, not scheduled per `docs/00-current-work.md`) and
  `--n-cpu-moe` (explicitly "DEFERRED / not yet supported" in its own description).

**On the "(llama.cpp compat) Not supported/Not implemented/No effect" flags** (`--batch-size`,
`--flash-attn`, `--main-gpu`, `--mlock`, `--no-mmap`, `--no-warmup`, `--numa`, `--split-mode`,
`--tensor-split`, `--ubatch-size`): classified `stable`, not `experimental` â the CONTRACT here
(accept the flag, then either warn-and-continue or explain-and-refuse) is itself the deliberate,
permanent, documented behavior, not a placeholder likely to change. `--n-cpu-moe` is the one
exception: its own description calls it "DEFERRED / not yet supported," an explicit statement that
real behavior is still pending, which is what `experimental` means here.

**Aliases share one row.** A declaration like `-m|--model` is ONE option with two spellings, so the
count above is declarations, not distinct user-visible spellings.

**The overlap with the environment surface is the point.** Where a flag and a variable set the same
thing, the precedence between them is exactly what Â§7.3 must pin down â and today it is decided ad
hoc at each read site rather than in one place.

## AdmitArchCommand

| Option | Class | Description |
|---|---|---|
| `--ctx-size <N>` |  |  |
| `--golden <PATH>` |  | Golden reference file (written by capture-golden): recorded prompt token ids and llama.cpp continuation. Runs BEFORE the allowlist gate, so an already-admitted architecture can be re-verified, and no tokenizer is involved. |
| `--model <PATH>` |  | GGUF to evaluate |
| `--prompt <TEXT>` |  | Raw prompt to tokenize and greedy-decode (no chat template applied) |
| `--reference-tokens <IDS>` |  | Comma-separated reference token ids (from llama.cpp or another oracle) to compare against, e.g. from `llama-server .../completion` with return_tokens:true |
| `--tokens <N>` |  | Number of greedy tokens to generate |

## AudioCommand

| Option | Class | Description |
|---|---|---|
| `--backend <NAME>` |  |  |
| `--cfg-scale <VALUE>` | stable | Stable Audio classifier-free guidance scale. Default 6; use 1 to disable guidance |
| `--duration <SECONDS>` |  | Length of sound/music. Default 5 seconds; a song: max duration, default 120 seconds |
| `--encoder-dir <PATH>` |  |  |
| `--lyrics <TEXT>` |  | Lyrics (YuE2, ACE-Music, or ACE-Step Turbo); the prompt describes the style |
| `--lyrics-file <PATH>` |  | A text file with the lyrics |
| `--model <PATH>` |  |  |
| `--output <PATH>` |  |  |
| `--prompt <TEXT>` |  |  |
| `--sampler <NAME>` |  | Stable Audio sampler: euler (default) or pingpong (CPU only) |
| `--score <KIND>` |  | What a song model writes before the music: full (melody and chords), melody or none. Default full |
| `--score-file <PATH>` |  | A score in ABC notation that the song follows, instead of one that the model writes |
| `--seed <N>` |  |  |
| `--shift <VALUE>` |  | ACE-Step Turbo schedule shift: 1, 2, or 3 (default 1) |
| `--steps <N>` |  | Steps from noise to sound. Default 25; a song: 32 with YuE2, 15 with ACE-Music; ACE-Step Turbo is fixed at 8 |
| `--text-encoder <PATH>` |  | ACE-Step Qwen3-Embedding GGUF (auto-found beside the model when available) |

## CalibrateCommand

| Option | Class | Description |
|---|---|---|
| `--no-gpu` |  | Skip the GPU measurements |
| `--no-save` |  | Print only; do not write the profile |
| `--seconds <N>` |  | Window per measurement in seconds (default 2) |
| `--tokens <N>` |  | Rows per expert for the prefill measurement (default 93, the OLMoE average) |

## CaptureGoldenCommand

| Option | Class | Description |
|---|---|---|
| `--case <NAME>` |  | Name of this case inside the golden (an existing case of the same name is replaced) |
| `--ctx-size <N>` |  |  |
| `--expect <LIST>` |  | Hyperparameter guards to pin in the golden, e.g. ropeDim=16,numExperts=8,hasFfnBias=true (ModelHyperparams property=value, comma separated) |
| `--min-confident <N>` |  | Require at least N matches at positions where the reference itself was confident (evidence requirement for teacher-forced cases) |
| `--mode <MODE>` |  | How the golden is checked later: free (greedy run compared until it diverges) or teacherForced (reference tokens fed, every position compared) |
| `--model <PATH>` |  | GGUF to capture a reference for |
| `--no-hash` |  | Skip the SHA-256 of the model (the golden then cannot pin the file; slow for large checkpoints) |
| `--notes <TEXT>` |  | Provenance notes recorded in the golden (no paths: the file is checked for machine-specific text) |
| `--out <PATH>` |  | Golden file to write (default: ./<architecture>.golden.json); an existing file for the same model gets the case added |
| `--prompt <TEXT>` |  | Raw prompt text, tokenized by llama-tokenize (the model's own BOS behaviour applies) |
| `--prompt-ids <IDS>` |  | Comma-separated prompt token ids, used as-is instead of tokenizing --prompt |
| `--server <EXE>` |  | llama-server executable (default: tools/llama.cpp/llama-server.exe found upward from here) |
| `--server-timeout <SECONDS>` |  | How long to wait for llama-server to load the model |
| `--source <REPO>` |  | Where the checkpoint came from (Hugging Face repo id), recorded in the golden |
| `--threads <N>` |  |  |
| `--tokenizer <EXE>` |  | llama-tokenize executable (default: tools/llama.cpp/llama-tokenize.exe found upward from here) |
| `--tokens <N>` |  | Tokens to generate |

## ChatCommand

| Option | Class | Description |
|---|---|---|
| `--backend <BACKEND>` |  | Compute backend: auto (default), cpu, or vulkan. |
| `--context-size <INT>` |  | Context size in tokens. Default: 2048. |
| `--gpu-layers <N>` |  | Number of layers to offload to GPU (-1 for auto/all). Default: -1. |
| `--ignore-preflight` | stable | Load even if the memory check says the model will not fit this machine (CPU runs only). |
| `--max-tokens <INT>` |  | Maximum tokens to generate per turn. Default: 512. |
| `--model <ID>` |  | Model catalog id (default: qwen2.5-0.5b). |
| `--model-file <PATH>` |  | Direct path to a model file (.gguf) to load. |
| `--prompt <MESSAGE>` |  | Optional single-turn message. If omitted, starts an interactive multi-turn chat. |
| `--system <TEXT>` |  | System message instructions for the conversation. |
| `--temperature <FLOAT>` |  | Sampling temperature. Default: 0.7. |
| `--thinking` |  | Display model thinking/reasoning output chunks. |

## ConfigCommand

| Option | Class | Description |
|---|---|---|
| `--show` | stable | Print the recognised settings that are set, with value (redacted where sensitive), source and class |

## DiarizeCommand

| Option | Class | Description |
|---|---|---|
| `--input <PATH>` | stable | The recording, a WAV file. |
| `--model <PATH>` | stable | The Nemotron 3 Diarization model, a .gguf file. If omitted, nemotron-3-diarization-bf16.gguf is searched for under ./models. |
| `--output <PATH>` | stable | Optional output file for the turns in the RTTM format, which other diarization tools read. |

## DoctorCommand

| Option | Class | Description |
|---|---|---|
| `--bundle <PATH>` | diagnostic | Write a redacted support bundle (.zip) for attaching to a bug report |
| `--deep` | diagnostic | Run memory allocation smoke tests and backend pipeline verification |
| `--json` | stable | Write machine-readable JSON to stdout |
| `--model <PATH>` | stable | Optional GGUF to validate structurally |
| `--no-gpu-probe` | diagnostic | Do not initialize CUDA/Vulkan; report GPU checks as not probed |

## EmbedCommand

| Option | Class | Description |
|---|---|---|
| `--dimensions <N>` | stable | Matryoshka representation dimension reduction (e.g. 512, 768, 1536). |
| `--file <PATH>` | stable | Optional path to text file containing input text or lines to embed. |
| `--model <MODEL>` | stable | HF encoder checkpoint directory (config.json + model.safetensors + tokenizer.json), GGUF file, or ONNX file. |
| `--no-norm` | stable | Disable unit L2 vector normalization. |
| `--output <PATH>` | stable | Optional output file path to write embedding vectors as JSON. |
| `--pooling <TYPE>` | stable | Sequence pooling: mean, cls, or last. Default: the model's own (sentence-transformers config or GGUF pooling_type). |
| `--prompt <TEXT>` | stable | Input text prompt to embed into a dense semantic vector. |

## GenVisionScaffoldCommand

| Option | Class | Description |
|---|---|---|
| `--arch <NAME>` |  | Short architecture name, e.g. step3vl (used for the class/file name) |
| `--mmproj <PATH>` |  | mmproj GGUF for the new architecture |

## GgufTransplantCommand

| Option | Class | Description |
|---|---|---|
| `--base` | expert | GGUF whose header, metadata and (non-replaced) tensors are kept |
| `--donor` | expert | GGUF supplying the replacement tensors (same tensor names and dimensions as the base) |
| `--dry-run` | expert | Print the replacement plan and the resulting size, write nothing |
| `--force` | expert | Overwrite the output if it exists |
| `--out` | expert | Output GGUF path (must not be the base or donor; must not exist unless --force) |
| `--tensors` | expert | Regex matched against base tensor names; matching tensors are taken from the donor |

## HashCommand

| Option | Class | Description |
|---|---|---|
| `--model <PATH>` |  | Model file to fingerprint |

## ImageCommand

| Option | Class | Description |
|---|---|---|
| `--backend` | stable | Compute backend: auto (default), cuda, vulkan, cpu. FLUX.2 dev runs on the CPU unless told vulkan |
| `--canny` |  | Make the edge drawing for a Canny ControlNet from --control-image |
| `--cfg-scale` | stable | Guidance scale — not used for Z-Image (distilled), 1.0 for FLUX schnell, 3.5 for FLUX dev (default: auto) |
| `--check` |  | Count in the finished picture what the prompt asks a number of (three bottles, two cats) and say where it differs. A Qwen3-VL looks at it: the model's own prompt reader, --qwen-encoder, or one in the folders beside the model, with its mmproj file |
| `--clip-g` |  | (SD3/3.5) Path to OpenCLIP-bigG encoder safetensors -- when given together with --clip-l and --vae, -m is read as the standalone MMDiT transformer safetensors (the standard diffusers multi-file layout) instead of a single combined checkpoint |
| `--clip-l` | stable | (FLUX) Path to CLIP-L encoder safetensors |
| `--clip-skip` |  | (SDXL) Number of final CLIP blocks to skip (1 = current/default penultimate hidden state, 2 = one block earlier) |
| `--clip-tokenizer` | stable | (FLUX) Path to CLIP tokenizer.json |
| `--control-image` |  | Path to the picture (PNG or JPEG) that the ControlNet follows: an edge drawing, a depth map or a pose, as the ControlNet was made for; with --canny, any photo |
| `--control-net` |  | Path to a ControlNet (.safetensors or .gguf), which makes the picture follow --control-image. Stable Diffusion 1.5 only |
| `--control-strength` |  | ControlNet conditioning scale/strength (default: 1.0) |
| `--device` | stable | (Z-Image) GPU to use: auto (default), none/cpu, an index (0, 1), or a named device (CUDA0, Vulkan1) |
| `--enlarge <FACTOR>` |  | Enlarge each side by this factor (default: 2). Kandinsky Flash takes 1, 2 or 4. SeedVR2 takes 1 to 4 as the model or --upscaler. A factor of 1 keeps the size |
| `--flux-tokenizer <PATH>` | expert | FLUX.2 Klein tokenizer directory, when stored separately from the checkpoint |
| `--height` | stable | Output image height in pixels — must be divisible by 16 (default: 512) |
| `--high-noise-boundary <VALUE>` |  | (Wan A14B) Noise-level boundary for high/low expert handoff (default: 0.5) |
| `--high-noise-lora <PATH>` |  | (Wan A14B) LoRA for the high-noise expert; repeatable, pair with --low-noise-lora |
| `--high-noise-model <PATH>` |  | (Wan A14B) High-noise GGUF expert; -m supplies the low-noise expert |
| `--init-image` |  | Path to a picture (PNG or JPEG) to start from, image-to-image (img2img): Stable Diffusion 1.5, SDXL and HunyuanVideo; Wan 2.2 5B makes a clip that begins with it; FLUX.2 Klein, Qwen-Image 2.1, Mage-Flow Edit and MiniMax-H3-Image change the picture as the prompt asks, and take several: repeat the option. The first picture decides the size |
| `--lora <PATH>` |  | Add-on file (LoRA, .safetensors) for a style, a subject or fewer steps, made for the same model family. Stable Diffusion 1.5, SDXL, Krea-2, MOSS-Image, Ideogram and Qwen-Image 2.1. Its strength may follow after a colon (style.safetensors:0.8). Repeatable |
| `--low-noise-lora <PATH>` |  | (Wan A14B) LoRA for the low-noise expert; repeatable, pair with --high-noise-lora |
| `--mask-image` |  | Path to a black and white picture (PNG or JPEG) of the size of --init-image: only its white part is drawn anew, the rest stays as it is. Stable Diffusion 1.5 and SDXL. To replace something altogether, add --strength 1 |
| `--model` | stable | Path to diffusion model GGUF or safetensors directory (FLUX.1, Z-Image-Turbo, …) |
| `--n-gpu-layers` | stable | (Z-Image) GPU acceleration: -1 = auto (CUDA→Vulkan→CPU, default), 0 = CPU only |
| `--negative-prompt` | stable | Negative prompt — what to avoid in the generated image |
| `--output` | stable | Output PNG file path (default: output.png) |
| `--prompt` | stable | Text prompt describing the image to generate |
| `--qwen-encoder` | stable | (Z-Image) Path to Qwen3-4B GGUF text encoder (from Qwen/Qwen3-4B-GGUF) |
| `--qwen-eye <PATH>` |  | (Qwen-Image 2.1 with --init-image) Path to the mmproj GGUF of the Qwen3-VL text encoder; default: the mmproj file beside --qwen-encoder |
| `--qwen-tokenizer` | stable | (Z-Image) Path to Qwen3 tokenizer.json |
| `--redraw-with <MODEL>` |  | With --check, which it switches on: when a number is wrong, this picture model draws the prompt again, with its own defaults. The first picture is kept beside the new one as <name>-first-try |
| `--sampler` |  | Diffusion scheduler algorithm: euler (default), euler-a (default for Turbo), ddim, dpm2m, dpm2m-karras, dpm-sde and dpm-sde-karras (two passes a step), lcm |
| `--sd-cli` | expert | Path to sd-cli executable used when --use-sdcpp is set (overrides STINGRAY_SDCPP env var) |
| `--second-pass <FACTOR>` |  | Draw the finished picture again, lightly, this many times larger on each side (above 1, up to 4; 1 = off): repairs small faces. SDXL and Stable Diffusion 1.5. Default: 2 for SDXL pictures from words up to 512x512, which come out at 1024x1024; otherwise off |
| `--second-pass-strength` |  | How much the second pass draws anew (above 0, up to 1; default: 0.25, SDXL Lightning models 0.2). From about 0.5 the scene changes too |
| `--seed` | stable | RNG seed (-1 = random, default: -1) |
| `--steps` | stable | Denoising steps (default: 4 for Z-Image-Turbo, 4 for FLUX schnell, 20 for dev) |
| `--strength` |  | Strength for img2img generation (0.0 to 1.0, default: 0.75). Higher values add more variation from the initial image. |
| `--t5-tokenizer` | stable | (FLUX, SD3/3.5, Chroma) Path to T5 tokenizer.json |
| `--t5xxl` | stable | (FLUX, SD3/3.5, Chroma) Path to T5-XXL encoder safetensors; optional for SD3/3.5 |
| `--text-encoder` | stable | Path to the LLM-style text encoder GGUF (FLUX.2: Mistral-Small; also used by sd-cli mode) |
| `--turbo` | expert | An add-on that draws in few steps without guidance: FLUX.3 Klein's slow model with Flux-3-Klein-turbo-pdd-4_8-steps-comfy.safetensors (8 or 4 steps), MOSS-Image (8 steps) and Ideogram 4.6 (2, 3 or 4 steps, as the file's name says) |
| `--umt5-encoder` | stable | (Wan) Path to the real UMT5-XXL text encoder safetensors (converted from Wan-AI/Wan2.1-T2V-1.3B's models_t5_umt5-xxl-enc-bf16.pth) |
| `--umt5-tokenizer` | stable | (Wan) Path to the real UMT5 tokenizer.json (Wan-AI/Wan2.1-T2V-1.3B's google/umt5-xxl/tokenizer.json) |
| `--upscale-blend` | expert | Blend factor for the upscaled result (0.0–1.0). 1.0 = full RRDB (sharpest), <1.0 softens by blending with bicubic. Default 1.0. |
| `--upscaler` | stable | Makes the finished picture larger, with the weights at this path (.safetensors): ESRGAN or Real-ESRGAN by their own ×2 or ×4, or SeedVR2 by --enlarge, with its converter beside it |
| `--use-sdcpp` | expert | Delegate to stable-diffusion.cpp sd-cli instead of native pipeline (for comparison) |
| `--vae` | stable | Path to VAE safetensors file or directory (ae.safetensors or vae/ dir) |
| `--verbose` | stable | Show per-step timing and progress |
| `--video-frames` |  | (Wan) Pictures in the clip: 4 n + 1, such as 49 or 121; Wan 2.2 5B shows 24 a second, the others 16. With more than one, -o clip.mp4 or .gif gives one file, .png a file for each (default: 1) |
| `--width` | stable | Output image width in pixels — must be divisible by 16 (default: 512) |

## InspectKvCommand

| Option | Class | Description |
|---|---|---|
| `--json` | stable | Write machine-readable JSON snapshot to stdout |
| `--page-size <TOKENS>` | diagnostic | Tokens per page (default: 32) |
| `--pages <PAGES>` | diagnostic | Simulate total page capacity (default: 65536) |

## ListEnvCommand

| Option | Class | Description |
|---|---|---|
| `--all` | stable | Also list known settings that are NOT set (the full surface) |
| `--json` | stable | Emit machine-readable JSON instead of text |

## ListMetadataCommand

| Option | Class | Description |
|---|---|---|
| `--model` | stable | Path to GGUF model file |

## ListModelsCommand

| Option | Class | Description |
|---|---|---|
| `--deep` | diagnostic | Open each GGUF index to report architecture and tensor count (slower) |
| `--dir <PATH>` | stable | Directory to scan (default: ./models, then the current directory) |

## ListTensorsCommand

| Option | Class | Description |
|---|---|---|
| `--filter` | stable | Case-insensitive substring filter on tensor name |
| `--layer` | stable | Show only tensors for this layer index (matches blk.<N>.*) |
| `--model` | stable | Path to GGUF model file |
| `--summary` | stable | Group tensors by name suffix; show count and total bytes per group |

## ModelsCommand

| Option | Class | Description |
|---|---|---|
| `--clear` | stable | With 'models use <task>': clear the configured favourite for this task. |
| `--local` | stable | Show catalogue state plus local GGUF models on disk. |
| `--task <TASK>` | stable | Show the catalog options for one task (chat, speak, transcribe). |
| `--verify` | stable | With --local: re-hash installed catalogue files to verify integrity against published SHA-256 (slower). |

## PerplexityCommand

| Option | Class | Description |
|---|---|---|
| `--backend` | stable | With -g -1, which GPU backend to score on: 'cuda' or 'vulkan'. Default: CUDA when present, else Vulkan. Needed on machines with both to gate the Vulkan path explicitly. |
| `--batch-chunk-size` | expert | Tokens per Prefill() call in --batched mode (default: 256, matching the engine's STINGRAY_PREFILL_CHUNK default). Smaller chunks exercise more chunk-boundary KV-cache transitions; larger chunks are closer to a single-shot prompt. |
| `--batched` | expert | Score every position through batched ForwardPass.Prefill (docs/cpu-prefill-plan.md §14) instead of token-by-token Forward. Default mode NEVER calls MatMulBatched, so it cannot see STINGRAY_CPU_PREFILL_Q8's effect at all -- this flag is required to actually measure that path's perplexity impact. Not supported with --tq or -g -1; per-layer-head-dim (gemma-4) and MoE models ARE supported (MoE routes through the batched per-expert FFN). Prompts are evaluated in --batch-chunk-size chunks so KV-cache truncation matches real multi-chunk prefill. |
| `--ctx-size` | stable | Number of tokens to evaluate (default: 2048). Clamped to the model context length and the corpus length. |
| `--dump-nll` | diagnostic | Write one line per scored position to this file: target position, target token id, NLL. For diffing per-token log-probs against a reference (e.g. llama-server) to find which tokens carry a PPL gap. |
| `--file` | stable | UTF-8 text file to evaluate (llama.cpp -f/--file). Tokenized raw (no chat template); the first -c tokens are scored. |
| `--model` | stable | Path to GGUF model file |
| `--n-gpu-layers` | stable | Layers on GPU: 0 (default, CPU forward pass) or -1 (full offload — CUDA via CudaForwardPass, else Vulkan via GpuForwardPass). Partial offload is not supported. |
| `--tq` | stable | Enable TurboQuant KV cache compression (same flag as the run command) |
| `--tq-mode` | stable | TurboQuant quantizer for --tq: auto (default: kvarn where supported, else lloydmax with a quality warning), kvarn (issue #180: 4-bit K / 2-bit V, 128-token tiles), or lloydmax (3-bit codebooks; severely degrades quality on QK-norm models such as Qwen3 — issue #432). |
| `--tq-window` | expert | FP32 recent-token window before compression kicks in (default: 256; min 128 for kvarn — one full tile). Also sets the first position-bucket edge of the report, so pass the same value to the fp32 baseline for bucket-comparable numbers. |

## PullCommand

| Option | Class | Description |
|---|---|---|
| `--list` |  | List available .gguf files in the repo and exit, without downloading |
| `--out <DIR>` |  | Destination directory (default: ./models) |
| `--quant <SUBSTRING>` |  | Case-insensitive substring to pick among multiple .gguf files (e.g. Q4_K_M). Default: prefer Q4_K_M, then Q4_K_S, Q5_K_M, Q8_0, else the first listed. |
| `--repo <REPO>` |  | Hugging Face repo id, e.g. bartowski/Qwen2.5-7B-Instruct-GGUF (a full https://huggingface.co/... URL also works) |
| `--revision <REV>` | stable | Commit, branch or tag to download from. Default: the repo's current head, resolved to its commit SHA first and then used for every file, so the files you get are the ones that were listed. Pass the commit `scout -r` printed to fetch exactly what it inspected. |

## RerankCommand

| Option | Class | Description |
|---|---|---|
| `--document <TEXT>` | stable | Candidate document string (can be specified multiple times). |
| `--file <PATH>` | stable | Optional file containing candidate documents (one per line). |
| `--model <MODEL>` | stable | HF cross-encoder checkpoint directory (*ForSequenceClassification), or a GGUF embedding model (bi-encoder cosine). |
| `--output <PATH>` | stable | Optional output file path to write reranked results as JSON. |
| `--query <TEXT>` | stable | Search query to rank candidate documents against. |
| `--top-n <N>` | stable | Number of top most relevant documents to return. |

## RunCommand

| Option | Class | Description |
|---|---|---|
| `--allow-unverified-arch` | expert | Attempt a GGUF whose architecture has no validated forward-pass profile. Output correctness is UNVERIFIED: GGUF tensor naming does not establish compatible attention, RoPE, normalization or FFN semantics, so the model may produce plausible but wrong tokens. Without this flag such a model is refused. |
| `--auto` | stable | Automatically resolve execution plan based on hardware and target goal |
| `--backend` | stable | GPU backend: auto, vulkan, cuda. Default: auto (prefers CUDA when -g is set and CUDA is available, otherwise Vulkan). |
| `--batch-size <N>` | stable | (llama.cpp compat) Not supported — OpenTail does not expose a configurable batch size. |
| `--cache-type-k` | expert | KV-cache element type for the CUDA backend: fp32 (default), bf16 (half the KV VRAM → ~2x context), or q8_0 (quarter → ~4x). OpenTail applies one dtype to both K and V, so -ctk and -ctv must agree. Mirrors llama.cpp --cache-type-k/-ctk. Env: STINGRAY_KV_DTYPE. |
| `--cache-type-v` | expert | KV-cache V-cache element type. Must match --kv-type/--cache-type-k/-ctk: OpenTail applies one dtype to both K and V. Mirrors llama.cpp --cache-type-v/-ctv. |
| `--chat-template <TEMPLATE>` | expert | Override the model's built-in chat template with a raw Jinja2 source string. Named shortcuts (chatml, llama3, …) are refused — hand-written approximations degrade output silently. Mirrors llama.cpp's --chat-template. |
| `--cpu-moe` | expert | MoE: keep ALL routed expert weights on the CPU (llama.cpp --cpu-moe). Sets STINGRAY_CPU_MOE=1, overriding the VRAM-fit auto-select; STINGRAY_CPU_MOE=0 in the env still forces on-GPU experts. Alias --cmoe (llama.cpp's single-dash -cmoe isn't representable: Spectre short options must be one character). |
| `--ctx-size` | stable | Context size / max sequence length (0 = model default) |
| `--device` | stable | GPU device to offload to: index (0,1,…), name (CUDA0, Vulkan1), or 'none' for CPU. Default: auto. Single-device only (no multi-GPU split). Mirrors llama.cpp's --device. |
| `--draft-lookup` | expert | Speculative decoding via prompt-lookup (n-gram) drafting — proposes tokens by matching the generated tail against prompt+history; no draft model needed (greedy only, requires --temp 0) |
| `--dspark-min-confidence <P>` | experimental | Floor on the DSpark confidence head's predicted acceptance probability; positions below it are trimmed from the verify batch. Unset resolves via STINGRAY_DSPARK_MIN_CONFIDENCE, then 0 = verify the whole block. |
| `--dspark-model <PATH>` | experimental | Path to a DSpark draft-head model.safetensors (deepseek-ai/DeepSpec, e.g. dspark_qwen3_4b_block7) with its config.json alongside. Enables DSpark block-speculative decoding (greedy only, CPU target for now — PR #413 spec). |
| `--dspark-place <MODE>` | experimental | Where the DSpark draft head runs: auto (default; planner decides from VRAM/RAM headroom), gpu, cpu, off. Unset resolves via STINGRAY_DSPARK_PLACE. An explicit value pins the mode outright, like -g pins the layer split. |
| `--dspark-verify-len <N>` | experimental | Cap on draft tokens verified per DSpark step. Unset resolves via STINGRAY_DSPARK_VERIFY_LEN, then 0 = the confidence scheduler decides (up to the head's block size). |
| `--escape` | stable | Process escape sequences (\\n, \\t, \\r, \\\\) in -p/--prompt. Mirrors llama.cpp's -e/--escape. |
| `--expert-stats` | diagnostic | MoE: write GPU expert-cache (SLRU) hit-rate stats to this file on exit. Env: STINGRAY_EXPERT_STATS. |
| `--explain` | stable | Print full decision trace for the resolved execution plan before starting generation |
| `--file` | stable | Read the prompt from a file (llama.cpp -f/--file). Overrides -p when both are given; useful for prompts longer than the shell's command-line limit. |
| `--flash-attn` | stable | (llama.cpp compat) No effect — attention is already fused in the OpenTail backends. Accepted with a warning. |
| `--frequency-penalty <P>` | stable | Subtract once per prior occurrence from a token's logit (0 = disabled). |
| `--goal <GOAL>` | stable | Optimization goal for execution planning: balanced (default), quality, throughput, long-context, low-memory |
| `--gpu-moe-prefill <BOOL>` | expert | CPU-MoE: run the routed-expert prefill matmuls on the GPU (transient weight upload, like llama.cpp's op-offload) instead of CPU dots. Default ON (#390); pass 'false' to force the CPU MoE prefill. Sets STINGRAY_MOE_GPU_PREFILL. ~+28-67% PREFILL on the CUDA GDN-hybrid CPU-MoE models, with DECODE within noise of the CPU path — the register-in-place pin mode (STINGRAY_MOE_PIN_MODE, default 'register') cudaHostRegisters the expert mmap pages instead of a ~14 GB copy, so no RAM duplicate and no page-cache eviction; a token gate (STINGRAY_MOE_GPU_PREFILL_MIN_TOKENS, default 64) keeps tiny prefills + decode on the CPU path. Argmax-stable (GPU runs the MoE in F32), not bit-identical to CPU. Auto-falls-back to the CPU path if the GPU scratch can't allocate. |
| `--hide-thinking` | stable | Hide reasoning output (the model still reasons; only the answer is shown) |
| `--ignore-preflight` |  | Load even if the memory check says the model will not fit this machine (CPU runs only). |
| `--image <PATH>` | stable | Path to a picture (PNG or JPEG) for multimodal input. Repeatable for multiple images; reference each with an <image> marker in -p (left-to-right), or omit markers to prepend them. Requires --mmproj and a text prompt (-p). Runs on CPU, CUDA (full + partial offload), and Vulkan (full offload). |
| `--json-schema <SCHEMA>` | stable | JSON schema to constrain the entire response to (https://json-schema.org/), e.g. '{"type":"object","properties":{...},"required":[[...]]}' (llama.cpp -j/--json-schema). Root must be an object schema declaring at least one property; unsupported keywords ($ref, oneOf/anyOf, pattern, minLength/maxLength, minimum/maximum) degrade to unconstrained. Mutually exclusive with --json-schema-file. |
| `--json-schema-file` | stable | File containing a JSON schema to constrain the entire response to (llama.cpp --json-schema-file/-jf; alias --jf since llama.cpp's single-dash -jf isn't representable: Spectre short options must be one character). Mutually exclusive with --json-schema. |
| `--json-schema-ordered` | stable | With --json-schema/--json-schema-file: require properties in declaration order (issue #425) -- optional properties may be skipped but never reordered. Lets a streaming consumer act on an early field before a later, larger one finishes. |
| `--logit-bias <BIAS>` | stable | Additive logit bias for a token. Format: TOKEN_ID+BIAS or TOKEN_ID-BIAS, e.g. '1234+1.5' or '5678-100'. Repeatable. Mirrors llama.cpp's --logit-bias. |
| `--main-gpu <N>` | stable | (llama.cpp compat) Not supported — use --device to select the target GPU. |
| `--max-thinking-tokens` | stable | Maximum reasoning tokens before forcing </think>. 0 = unlimited (default). Not honored on the speculative-decode path. |
| `--min-batch-blas` | expert | Minimum batch size to use OpenBLAS SGEMM in MatMulBatched (default: 16, crossover for Q4_K_M weights). Also settable via STINGRAY_MIN_BATCH_BLAS env var. |
| `--min-p` | stable | Min-p sampling (default: 0.05) |
| `--mlock` | stable | (llama.cpp compat) Not implemented in OpenTail.Stingray. |
| `--mmproj` | expert | Path to the multimodal projector GGUF (mmproj-*.gguf). Required with --image. Mirrors llama.cpp's --mmproj. |
| `--model` | stable | Path to GGUF model file |
| `--model-draft` | expert | Path to a smaller draft model for speculative decoding (greedy only, requires --temp 0). Mirrors llama.cpp's --model-draft. |
| `--moe-warmpin` | expert | MoE: also pin the top-N hottest experts per layer into the GPU cache after warmup (default 0 = off; frequency-aware eviction already retains hot experts). Env: STINGRAY_MOE_WARMPIN. |
| `--moe-warmpin-after` | expert | MoE: expert accesses to observe before warm-pinning selects the hot set (default 512). Only used with --moe-warmpin. Env: STINGRAY_MOE_WARMPIN_AFTER. |
| `--n-cpu-moe` | experimental | MoE: keep the routed experts of N layers on the CPU (llama.cpp --n-cpu-moe). DEFERRED / not yet supported — OpenTail.Stingray's expert placement is all-or-nothing (no per-layer split in the engine), so passing any value errors with that rationale. Use --cpu-moe (all on CPU) or omit (auto). |
| `--n-gpu-layers` | stable | Layers on GPU (0=CPU only, -1=all). Mirrors llama.cpp's --n-gpu-layers/--ngl. |
| `--n-predict` | stable | Number of tokens to predict (default: 512) |
| `--no-display-prompt` | stable | Don't echo the prompt |
| `--no-mmap` | stable | (llama.cpp compat) Not implemented in OpenTail.Stingray. |
| `--no-moe-predict-prefetch` | expert | MoE: disable next-layer predictive expert prefetch (Vulkan; on by default). Env: STINGRAY_MOE_PREDICT_PREFETCH=0. |
| `--no-thinking` | stable | Disable reasoning mode (sets enable_thinking=false in the chat template) |
| `--no-warmup` | stable | (llama.cpp compat) No effect — OpenTail has no separate warmup step. Accepted with a warning. |
| `--numa <MODE>` | stable | (llama.cpp compat) Not implemented in OpenTail.Stingray. |
| `--prefill-dequant-cache-mb` | expert | Legacy dequant-once BLAS weight-cache setting (issue #189). Currently dormant because the CPU prefill kernels do not use the OpenBLAS route; this option does not change inference math. CPU only. |
| `--presence-penalty <P>` | stable | Subtract once from logits of tokens already generated (0 = disabled). |
| `--prompt` | stable | Input prompt (default: interactive chat) |
| `--repeat-last-n` | stable | Number of recent tokens the repetition penalty considers (default: 64; 0 = disabled; -1 = full context). Mirrors llama.cpp's --repeat-last-n. |
| `--repeat-penalty` | stable | Repetition penalty (1.0 = disabled, >1.0 penalizes repeated tokens, default: 1.1). Mirrors llama.cpp's --repeat-penalty/--repeat_penalty. |
| `--seed` | stable | RNG seed (-1 = random, default: -1) |
| `--single-turn` | stable | Generate one response and exit |
| `--spec-draft-n-max` | expert | Max draft tokens per MTP step (issue #30 batched verify). Unset resolves via STINGRAY_MTP_DRAFT_N, then defaults to 3, or 1 (a 2-token verify batch, the measured optimum) on the CPU hybrid-GDN and qwen4exp passes. Values > 1 also need snapshot-ring slots: set STINGRAY_MTP_BATCH_MAX >= drafts+1 (default 2; each extra slot costs ~150 MiB VRAM on 27B). Mirrors llama.cpp. |
| `--spec-draft-n-min` | expert | Min draft tokens per MTP step (default: 0). Mirrors llama.cpp. Currently rejected at parse time when > 0 since N=1 is the only supported draft length; issue #37. |
| `--spec-draft-p-min` | expert | Min draft probability for MTP probabilistic accept (default: 1.0 = strict argmax-match, byte-identical to no-MTP baseline). 0.75 mirrors llama.cpp; values in (0, 1) accept drafts whose softmax probability under the verifier meets the threshold even when they aren't argmax (issue #38). |
| `--spec-lookahead` | expert | Number of draft tokens per speculative step with --draft-model (default: 4) |
| `--spec-type` | stable | Speculative decoding type: auto (default; enables MTP when supported), none, mtp (alias: draft-mtp), dspark (requires --dspark-model). Mirrors llama.cpp. |
| `--split-mode <MODE>` | stable | (llama.cpp compat) Not supported — use --auto or -g <N> for layer placement. |
| `--system-prompt` | stable | System prompt |
| `--temp` | stable | Temperature (0 = greedy, default: 0.7) |
| `--tensor-split <SPLIT>` | stable | (llama.cpp compat) Not supported — OpenTail places layers with --auto or an explicit -g <N>. |
| `--thinking` | stable | Enable reasoning mode (sets enable_thinking=true). Needed for Gemma 4 reasoning finetunes, which default off because stock Gemma 4 instruct models aren't reasoning-trained. |
| `--threads` | expert | Most threads for work on the processor (default: all logical processors, or STINGRAY_CPU_THREADS). Mirrors llama.cpp's -t/--threads. |
| `--tool-grammar` | expert | Constrain tool-call arguments to the --tools JSON Schemas (issue #374): required keys can't be dropped, only declared keys/enum values appear, value shapes match the declared type. Needs --tools and a model family with constraint support (Gemma 4, Qwen/Qwen3-Coder, Llama-3, DeepSeek). Default off → byte-identical to unconstrained decoding. |
| `--tools <PATH>` | stable | Path to a JSON file of OpenAI-format tool definitions ([[{type:"function", function:{name, description, parameters}}, ...]], or a {"tools":[[...]]} wrapper). Advertised to the model via its chat template; on a single-prompt (-p) run the parsed tool calls are printed after generation. |
| `--top-k` | stable | Top-k sampling (0 = disabled, default: 40) |
| `--top-p` | stable | Top-p nucleus sampling (default: 0.95) |
| `--tq` | expert | Enable TurboQuant KV cache compression (reduces KV memory ~4-8x; quantizer picked by --tq-mode) |
| `--tq-mode` | expert | TurboQuant quantizer for --tq: auto (default: kvarn where supported, else lloydmax with a quality warning), kvarn (issue #180: Sinkhorn-normalized asymmetric RTN, 4-bit K / 2-bit V, 128-token tiles; CPU (-g 0, any power-of-2 head dim ≤ 1024) or full-CUDA-offload dense (-g -1, head dim ≤ 256); no SnapKV), or lloydmax (3-bit Lloyd-Max codebooks; severely degrades quality on QK-norm models such as Qwen3 — issue #432). |
| `--ubatch-size <N>` | stable | (llama.cpp compat) Not supported — OpenTail does not expose a configurable micro-batch size. |
| `--verbose-prompt` | diagnostic | Print token IDs before generating |

## ScoutCommand

| Option | Class | Description |
|---|---|---|
| `--backlog` | diagnostic | Query Hugging Face for the most downloaded GGUF architectures and print the backlog of unregistered/unadmitted families. |
| `--budget <SIZE>` | diagnostic | Host RAM budget for execution feasibility, e.g. 64G. Without it, feasibility is not assessed. |
| `--ctx-size <N>` | diagnostic | Context length the memory estimate assumes (default 4096, capped at the model's own limit) |
| `--emit-signature <PATH>` | diagnostic | Write this file's structural signature as JSON. Admitted architectures only; hashes the file (cached beside it); adds an origin if the target already holds the same structure |
| `--file <NAME>` | diagnostic | With --repo: which GGUF in the repo (file name, path, or the base name of a split model). Needed when the repo has several. |
| `--format <FORMAT>` | diagnostic | Output format: text (default) or json |
| `--limit <N>` | diagnostic | With --backlog: number of repositories to inspect (default 50, maximum 200). |
| `--max-index-mb <N>` | diagnostic | With --repo: most MB of a file's header and tensor index to read (default 128 MB, ceiling 512 MB). Past it the report says the inspection is incomplete; nothing more is fetched. |
| `--max-quants <N>` | diagnostic | With --quants: most files to inspect (default 40, ceiling 160, largest first). |
| `--model <PATH>` | diagnostic | Path to a GGUF model file |
| `--no-builtin-signatures` | diagnostic | Rank only against --signatures <dir>, ignoring the signatures shipped in the binary (for leave-one-out checks and contributor sets) |
| `--origin-repo <REPO>` | diagnostic | With --emit-signature: Hugging Face repo id the file came from, recorded as provenance (never guessed) |
| `--origin-revision <REV>` | diagnostic | With --emit-signature: repo revision/commit the file came from |
| `--output <PATH>` | diagnostic | Write the JSON report to this file (in addition to the chosen stdout format) |
| `--quants` | diagnostic | With --repo: judge EVERY quantisation in the repo against this machine instead of one file: reads each file's index (a few MB each, no weights), applies the memory gate, and prints which fit with a pull command pinned to the inspected commit. Budget defaults to this machine's RAM. |
| `--repo <ID>` | diagnostic | Inspect a model on Hugging Face instead of a local file, e.g. bartowski/SmolLM2-135M-Instruct-GGUF. Reads only the index with Range requests; the weights are never downloaded. Subject to STINGRAY_ALLOW_EXTERNAL. |
| `--reserve <SIZE>` | diagnostic | Headroom kept free under the budget (default 8G) |
| `--revision <REV>` | diagnostic | With --repo: commit, branch or tag to inspect (default: the current head). The report records the exact commit. |
| `--signatures <DIR>` | diagnostic | Extra reference signatures (*.signature.json) to rank against, in addition to the built-in admitted set |
| `--triage <N>` |  | With --backlog: also remote-scout (index only) the most downloaded repo of each of the top N unregistered families and tabulate the nearest admitted relative. |

## SetupCommand

| Option | Class | Description |
|---|---|---|
| `--accept-licence` | stable | Accept a non-permissive licence without asking (needed with --yes for such bundles). |
| `--task <TARGET>` | stable | A task (chat, speak, transcribe) for its default model, or a catalog id from `stingray models`. |
| `--yes` | stable | Do not ask before downloading. |

## ShowTemplateCommand

| Option | Class | Description |
|---|---|---|
| `--model <PATH>` | stable | Path to a GGUF model file |
| `--no-thinking` | stable | Render with enable_thinking = false |
| `--prompt <TEXT>` | stable | Sample user message (default: a short placeholder) |
| `--raw` | stable | Print the raw Jinja template source instead of a rendered sample |
| `--request <FILE>` | diagnostic | Render a full request from a JSON file, the body llama-server's /apply-template takes: messages, optional tools and chat_template_kwargs (e.g. reasoning_effort). Prints only the rendered prompt |
| `--system <TEXT>` | stable | Optional system message to include |

## SpeakCommand

| Option | Class | Description |
|---|---|---|
| `--backend <BACKEND>` |  | Compute backend: auto (default), cpu, or vulkan. |
| `--model <ID>` |  | Model catalog id (default: kokoro-82m; piper-lessac is the smaller research-use-only alternative). |
| `--model-file <PATH>` |  | Direct path to a voice model file: a Kokoro .gguf, or a Piper .onnx (or its companion .json). |
| `--output <PATH>` |  | Output destination path (.wav). Default: speech.wav. |
| `--prompt <TEXT>` |  | Input text to synthesize into speech audio. |
| `--speed <SPEED>` |  | Speech generation speed multiplier. Default: 1.0. |
| `--voice <VOICE>` |  | Voice preset or style name (default: af_heart for Kokoro, lessac for Piper). |

## StaticPlanCommand

| Option | Class | Description |
|---|---|---|
| `--backend <NAME>` | stable | Backend preference: auto, cpu, cuda, or vulkan |
| `--ctx-size <N>` | stable | Context size (0 = planner/model default) |
| `--device <NAME>` | stable | Requested device (none forces CPU; a named/indexed GPU is reported but not selected by inspect) |
| `--explain` | stable | Include the full selected/rejected decision trace in text output |
| `--gpu-layers <N>` | stable | GPU layers: 0 = CPU, -1 = planner-selected, omitted = default 0 |
| `--json` | stable | Write machine-readable JSON to stdout |
| `--kv-type <NAME>` | stable | KV element type: fp32, bf16, or q8_0 |
| `--max-batch <N>` | stable | Requested maximum batch size |
| `--model <PATH>` | stable | Path to a GGUF model file |
| `--no-gpu-probe` | diagnostic | Do not initialize CUDA/Vulkan; report GPU availability as not probed |
| `--print-effective-config` | stable | Print the resolved planning configuration and exit; a model is not required |
| `--print-profile-schema` | stable | Write the strict JSON Schema for --profile and exit; a model is not required |
| `--profile <PATH>` | stable | Optional JSON planning profile; CLI values override profile, environment, then defaults |
| `--save-profile <PATH>` | stable | Write the resolved strict planning profile; may be used without a model |
| `--spec-type <NAME>` | stable | Speculation type: auto, none, or mtp |
| `--target <NAME>` | stable | Eligibility target: cli (default) or server |
| `--tool-grammar <BOOL>` | stable | Whether tool grammar is requested |
| `--tq <BOOL>` | stable | Whether TurboQuant KV compression is requested |
| `--tq-mode <NAME>` | stable | TurboQuant mode: auto, kvarn, or lloydmax |

## StatusCommand

| Option | Class | Description |
|---|---|---|
| `--json` | stable | Write machine-readable JSON snapshot to stdout |
| `--url <URL>` | stable | Server URL (default: http://127.0.0.1:8080) |
| `--watch` | stable | Continuously refresh status every second |

## SttCommand

| Option | Class | Description |
|---|---|---|
| `--input <PATH>` | stable | Input 16kHz WAV audio file path for Speech-to-Text transcription or translation. |
| `--language <LANG>` | stable | Spoken language code (e.g. en, es, fr, de, zh, ja). Default: auto/en. |
| `--model <VARIANT>` | stable | Whisper model architecture preset: tiny (default), base, small, medium, large-v3, or turbo; or voxtral; or sensevoice / paraformer (ONNX, pass the .onnx with --model-file; its tokens file is found next to it); or parakeet (GGUF via --model-file: TDT or CTC, default parakeet-tdt-0.6b-v3-q4_k.gguf); or phonon-2 (default phonon2-q8_0.gguf); or conformer-ctc (NVIDIA's own .nemo file, default stt_en_conformer_ctc_small.nemo); or citrinet (GGUF via --model-file: default citrinet-asr-q8_0.gguf); or vibevoice (says who speaks; default vibevoice-asr-streaming-1.5b-q8_0.gguf) or vibevoice-bitnet (default vibevoice-asr-bitnet-both-q5.gguf); or cohere (the folder of Cohere Transcribe 2 via --model-file). |
| `--model-file <PATH>` | stable | Path to a whisper.cpp GGML .bin checkpoint with real weights, a voxtral model directory, a SenseVoice / Paraformer .onnx file, or the folder of a Cohere Transcribe 2 model. If omitted, searched for under ./models. |
| `--no-timestamps` | stable | Disable timestamp-aligned subtitle segment generation. |
| `--output <PATH>` | stable | Optional output file path to write the transcribed text or subtitle segments. |
| `--speakers` | stable | Say who speaks each segment (A, B and so on), for up to eight people. Needs the Nemotron 3 Diarization model. |
| `--speakers-model <PATH>` | stable | The model for --speakers, a .gguf file. If omitted, nemotron-3-diarization-bf16.gguf is searched for under ./models. |
| `--task <TASK>` | stable | ASR task: 'transcribe' (default) or 'translate' (translate to English). |
| `--temperature <TEMP>` | stable | Decoding temperature (0.0 for greedy argmax). Default: 0.0. |
| `--vad` | stable | Enable Silero VAD neural speech boundary detection and silence filtering. |
| `--words <WORDS>` | stable | Names and terms to expect, separated by commas (up to 25), so that they are spelt as you write them. For parakeet TDT models, phonon-2 and vibevoice. |

## StudioWorkerCommand

| Option | Class | Description |
|---|---|---|
| `--backend <BACKEND>` | expert | Compute backend for the local worker: auto, vulkan or cpu. |
| `--family <FAMILY>` | expert | Image pipeline for the local Studio worker: sdxl or flux2. |
| `--model <PATH>` | expert | Checkpoint loaded by the worker. |
| `--text-encoder <PATH>` | expert | FLUX.2 Klein text encoder file or directory. |
| `--tokenizer <PATH>` | expert | Tokenizer file for SDXL or directory for FLUX.2 Klein. |
| `--vae <PATH>` | expert | FLUX.2 Klein VAE checkpoint. |

## TranscribeCommand

| Option | Class | Description |
|---|---|---|
| `--input <PATH>` |  | Input 16kHz WAV audio file path for Speech-to-Text transcription. |
| `--language <LANG>` |  | Spoken language code (e.g. en, es, fr, de, zh, ja). Default: auto/en. |
| `--model <ID>` |  | Model catalog id: whisper-base (default), parakeet-v3, phonon-2 or cohere-transcribe-2-nano. |
| `--model-file <PATH>` |  | Direct path to a Whisper checkpoint (.bin / GGML), a parakeet-*.gguf, or the model.safetensors of a Cohere Transcribe 2 folder. |
| `--no-timestamps` |  | Disable timestamp-aligned subtitle segment generation. |
| `--output <PATH>` |  | Optional output file path to write transcribed text. |
| `--speakers` |  | Say who speaks each segment (A, B and so on), for up to eight people. Needs the Nemotron 3 Diarization model. |
| `--speakers-model <PATH>` |  | The model for --speakers, a .gguf file. If omitted, nemotron-3-diarization-bf16.gguf is searched for under ./models. |
| `--temperature <TEMP>` |  | Decoding temperature (0.0 for greedy argmax). Default: 0.0. |
| `--vad` |  | Enable Silero VAD neural speech boundary detection. |
| `--words <WORDS>` |  | Names and terms to expect, separated by commas (up to 25), so that they are spelt as you write them. For parakeet TDT models and phonon-2. |

## TtsCommand

| Option | Class | Description |
|---|---|---|
| `--backend <BACKEND>` | stable | Compute backend: auto (default), vulkan, or cpu. |
| `--cosy-campplus <PATH>` | stable | CosyVoice 2 speaker encoder ONNX for reference audio. |
| `--cosy-flow <PATH>` | stable | CosyVoice 2 flow safetensors. |
| `--cosy-hift <PATH>` | stable | CosyVoice 2 HiFT safetensors. |
| `--cosy-speech-tokenizer <PATH>` | stable | CosyVoice 2 speech tokenizer ONNX for reference audio. |
| `--duration-delta <VALUE>` |  | Phonon speaking-rate conditioning. Negative is faster, positive slower. Try -0.3 or 0.3. |
| `--engine <ENGINE>` | stable | TTS engine: kokoro (default), piper, phonon, f5tts, chatterbox, melo, cosyvoice, parler, qwentts, fishspeech, orpheus, mms, xtts, omnivoice, bark, dia, kyutai, voxcpm2, neutts, moss, higgs, vibevoice, zonos, supertonic, maya1, kitten, neutts-mini, kale. |
| `--language <CODE>` | stable | The language of the text, for the original Chatterbox: ar, da, de, el, en (default), es, fi, fr, he, hi, it, ja, ko, ms, nl, no, pl, pt, ru, sv, sw, tr or zh. |
| `--model <PATH>` | stable | Custom model checkpoint path (.gguf, .onnx, or .safetensors). |
| `--nfe <NFE>` | stable | Steps of the f5tts engine: 5, 6, 7, 10, 12 or 16 use its short schedules, more steps take longer. Default: 16. Also the steps of voxcpm2, default 10, of vibevoice, default 10, and of supertonic, default 8. |
| `--output <PATH>` | stable | Output destination path (.wav). Default: speech.wav. |
| `--phonon-cfg <VALUE>` |  | Phonon classifier-free guidance coefficient. 1 disables guidance. |
| `--phonon-chunk-tokens <N>` |  | Maximum text tokens per Phonon synthesis chunk. |
| `--phonon-eos <VALUE>` |  | Phonon end-of-speech logit threshold. |
| `--phonon-flow-steps <N>` |  | Phonon flow decoding steps, 1 to 16. Default is the checkpoint setting. |
| `--phonon-inline-decode` |  | Decode Phonon audio on the synthesis thread. |
| `--phonon-max-frames <N>` |  | Maximum generated audio frames per chunk. |
| `--phonon-min-frames <N>` |  | Ignore end-of-speech until this many frames per chunk. |
| `--phonon-no-sampling` |  | Start the Phonon flow from zero noise. |
| `--phonon-normalize <MODE>` |  | Phonon text normalization: en (default) or none. |
| `--phonon-voice-file <PATH>` |  | Register a compatible Phonon voice safetensors file. Use --voice to name it. |
| `--prompt <TEXT>` | stable | Input text to synthesize into speech audio. |
| `--ref-audio <PATH>` | stable | A clip (.wav) of the voice to copy (f5tts, voxcpm2, moss, higgs, vibevoice, zonos, cosyvoice, xtts, and the original chatterbox). |
| `--ref-text <TEXT>` | stable | The words spoken in that clip. f5tts needs them; voxcpm2 copies more closely with them. |
| `--seed <N>` | stable | RNG seed for engines that sample (fishspeech, parler, qwentts, xtts, mms, cosyvoice, omnivoice, bark, dia, kyutai, voxcpm2, neutts, moss, higgs, vibevoice, zonos, supertonic, piper, melo, chatterbox, orpheus, f5tts, maya1) so two runs are comparable. Default: each engine's own default (fishspeech, xtts, mms, piper, melo and chatterbox are random). Other engines ignore it. |
| `--speed <SPEED>` | stable | Speech generation speed multiplier. Default: 1.0. |
| `--temperature <VALUE>` |  | Phonon flow noise variance. Zero disables noise; runtime default is 0.3. |
| `--tokenizer <PATH>` |  | Companion file for engines that need one: Parler-TTS (tokenizer.json), Fish Speech (a tokenizer folder), or Dia (the DAC codec .safetensors, such as parler-tts-mini-v1.safetensors). |
| `--vocab <PATH>` | stable | Custom vocabulary / token file path (F5-TTS vocab.txt). |
| `--voice <VOICE>` | stable | Voice preset (e.g. af_heart, af_bella, resemble_default, EN-US, EN-BR, ZH). Default: af_heart for kokoro and default for phonon. For parler, omnivoice, voxcpm2 and maya1 the text is a description of the voice instead. For neutts a speaker, a mood or both (paul happy). For higgs a manner (whispering, elation, speed_slow). For bark en_speaker_0 to en_speaker_9. For kitten Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki or Leo (default). For neutts-mini amelia (default) or oscar. For vibevoice the first speaker's built-in voice, or random. For supertonic F1 to F5 and M1 to M5. |
| `--voices-dir <PATH>` | stable | Kokoro voice directory containing .bin / .gguf voice vectors. |

## VerifyGoldensCommand

| Option | Class | Description |
|---|---|---|
| `--baseline <PATH>` |  | Write per-host execution and performance baseline JSON record |
| `--ctx-size <N>` |  | Context size for execution (default: 2048) |
| `--diff <PATH>` |  | Compare current verification run against a previously recorded baseline JSON |
| `--dir <PATH>` |  | Directory containing .golden.json files (defaults to repo tests/.../Goldens) |
| `--golden <NAME>` |  | Filter to run only matching golden file(s) or architecture(s) |
| `--strict` |  | Fail with non-zero exit code if any model is unpinned, skipped, divergent, near-tie, or if requested baseline diff fails |
| `--verbose` |  | Print detailed per-token and case breakdown |

