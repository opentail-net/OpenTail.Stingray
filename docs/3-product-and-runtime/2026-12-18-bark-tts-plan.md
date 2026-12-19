# Bark (suno/bark-small) port plan

Status: planned 2026-12-18. Not started in code. Owner asked for the models to be added one at a time (2026-12-18).
Licence (HF tag, read 2026-12-18): MIT. Downloads 14,481 (suno/bark-small), likes 265; suno/bark 12,024 downloads, 1,582 likes.

## What the checkpoint is (HF `suno/bark-small`, read 2026-12-18)

- Files: `pytorch_model.bin` (1.6 GB, a PyTorch pickle, not safetensors), `config.json`, `tokenizer.json` and `vocab.txt`
  (BERT WordPiece), `speaker_embeddings/` (voice presets), `speaker_embeddings_path.json`.
- Three transformer stages, each a GPT-style model (`bias: false`, `block_size: 1024`):
  - `semantic_config` (`BarkSemanticModel`): text tokens to semantic tokens. Input vocab 129600 (text and semantic
    tokens), output vocab 10048.
  - `coarse_acoustics_config` (`BarkCoarseModel`): semantic tokens to the first two EnCodec codebooks. Input vocab 12096,
    output vocab 1056.
  - `fine_acoustics_config` (`BarkFineModel`, non-causal): fills codebooks 2 to 8. `n_codes_total` 8, `n_codes_given` 1,
    input vocab 1056, output vocab 1056.
- Codec: `codec_config` is EnCodec at 24 kHz (`_name_or_path` `facebook/encodec_24khz`): codebook size 1024, codebook dim 128,
  audio channels 1. The codec weights are NOT in the Bark repo; they come from `facebook/encodec_24khz`.
- Text front end: the BERT WordPiece tokenizer (`vocab.txt`, `tokenizer.json`).

Reference code: `huggingface/transformers` `models/bark/modeling_bark.py` (66 KB, reachable on 2026-12-18, the same host as
the Dia reference).

## What the engine already has (checked 2026-12-18)

- A PyTorch pickle reader: `src/OpenTail.Stingray.Core/TorchCheckpointReader.cs` (used by other ports). Reading the
  1.6 GB `.bin` is not blocked.
- An EnCodec decoder: `Primitives/EncodecDecoderKernels.cs` and `AudioGen/AudioGenEncodecDecoderWeights.cs`. Written for the
  AudioGen (32 kHz) config. The 24 kHz config must be checked against it before reuse.
- The Llama and Qwen2 code paths are not used by Bark. Its GPTs are GPT-2-style (learned positions, GELU, LayerNorm with
  bias false).

## Stages

- [x] **B1. Reader and config.** (done 2026-12-18: `TorchCheckpointReader` now reads bool storage, which the causal masks need (1 byte per element, mapped to 0 or 1); `BarkCheckpointTests` 4/4 on the real file: 12 blocks of 7 tensors for semantic and coarse, 12 of 8 for fine, 32 EnCodec quantizer levels, shapes as the config, mask values 0/1. The codec IS in the checkpoint as `codec_model.*`, so B5 needs no separate download. Config: 12 layers, 12 heads, width 768, bias false in linears; semantic input 129600, output 10048; coarse input and output 12096; fine input 1056 (8 tables), output 1056 (7 heads); codec 24 kHz, codebook 1024 x 128, upsampling [8,5,4,2], 2 LSTM layers, 6 kbps = 8 codebooks, 75 Hz. The Embeddings suite (61 tests, 0 failed) passes after the reader change; 41 skip (checkpoints absent), so the float path is covered by reading the diff, not by those tests.) Read `pytorch_model.bin` with `TorchCheckpointReader` and list the tensor names and shapes
  for the three stages. Check the EnCodec 24 kHz config against `EncodecDecoderKernels`. Test: the names and shapes match the
  config.
- [x] **B2. Semantic GPT** (text to semantic) (done 2026-12-18: `Bark/BarkGpt.cs`, `BarkCausalGpt`; `BarkGptTests` 4/4 with the LayerNorm and GELU checked by hand and one real semantic step, deterministic. Golden 2026-12-18: teacher-forced logits on the reference's 232 sampled tokens, max abs diff 1.9e-5, 0 argmax mismatches (`BarkReferenceGoldenTests.SemanticStage_TeacherForced_MatchesReferenceLogits`)).
- [x] **B3. Coarse GPT** (semantic to coarse codebooks 1 and 2) (done 2026-12-18: the same `BarkCausalGpt` with prefix `coarse_acoustics.`, vocabulary 12096; one real coarse step in `BarkGptTests`. Golden 2026-12-18: teacher-forced logits for three sliding windows (windows 0, 1 and 11, the last with 630 history tokens), max abs diff 2.7e-5, 0 argmax mismatches (`CoarseStage_TeacherForced_MatchesReferenceLogitsForFirstWindowsIncludingHistory`)).
- [x] **B4. Fine model** (non-causal, codebooks 2 to 8) (done 2026-12-18: `Bark/BarkFine.cs`, `BarkFineModel`; 8 input tables summed up to the predicted codebook, 7 heads, biased LayerNorms; `BarkFineTests` 3/3 on the real checkpoint, deterministic, codebook 0 and out-of-range codes rejected. Golden 2026-12-18: teacher-forced logits for codebooks 2 to 7 over the 1024-frame window (pad frames included, as the reference), max abs diff 1.6e-3, 0 argmax mismatches (`FineStage_TeacherForced_MatchesReferenceLogits`). The gap is larger than the GPT stages and is not yet explained; the argmax matches everywhere.)
- [x] **B5. Codec decode**: 8 codebooks to 24 kHz waveform (done 2026-12-18 as structure: `Bark/BarkCodec.cs` loads `codec_model.*` from the checkpoint (no separate download). The shared EnCodec kernel gained three optional settings, all off by default: causal convolutions, reflect padding, and 1x1 shortcut convolutions (Bark has `use_conv_shortcut`). `BarkCodecTests` 2/2: 25 frames decode to exactly 8000 samples, finite and not silent. Golden 2026-12-18: the codec decodes the reference's own sampled fine codes (347 frames) to the reference waveform, max abs diff 3.2e-5 over 111040 samples (`Codec_ReferenceFineCodes_MatchReferenceWaveform`). The AudioGen EnCodec golden test SKIPs here (its checkpoint is absent), so the shared default path is not run.)
- [x] **B6. BERT WordPiece tokenizer** (done 2026-12-18: the engine's `Core/BertWordPieceTokenizer` with `vocab.txt`, `doLowerCase: false`, no special tokens (the Bark processor adds none). Golden: the 12 token ids for "Hello there, this is a short test of speech synthesis." match the reference's `input_ids`, zero-padded to 256 (`Tokenizer_MatchesReferenceInputIds`).)
- [~] **B7. Pipeline, registration, status** (partly done 2026-12-18). Done: `Bark/BarkPipeline.cs` runs text, semantic, coarse, fine and codec with the checkpoint's sampling settings; the engine `bark` is registered on the CLI (`-e bark -m <folder>`) and the server (`STINGRAY_TTS_BARK`, `_AUX`), with the inventories regenerated and a STATUS row (🟡). Evidence: CLI output for seed 0 is byte-identical to the pipeline test's WAV, and Whisper reads it as 'Other, this is a short test of speech synthesis.' Seeds 1 and 2 read 'sharp' and punctuation-only; see STATUS. Done 2026-12-19: (a) performance pass (about 9x real time, see the section below); (b) speaker presets (the voice history prompt is wired and golden-checked per stage, see B7b at the end). Open: (c) a long-text policy: text over 256 tokens is refused, not split.

## Verification standard

Python 3.14 with torch 2.11 (CPU) and transformers 5.7.0 is installed on this machine (2026-12-18). The reference is
Hugging Face `BarkModel` (suno/bark-small), run from the installed package and the `suno-ai/bark` repository cloned at
`C:\Git-Public\example\bark-ref\bark` (shallow clone). Reference scripts and outputs live in `C:\Git-Public\example\bark-ref\`
(the golden set is in `golden\`), not in the repo. Every stage is checked on the reference's own tokens (teacher forcing: raw
logits, not sampled output). The reference's greedy decoding collapses on Bark (repeated semantic token 87, constant fine
codes, near silence), so the reference run uses the checkpoint's own sampling settings with seed 0. Its audio transcribes
exactly with Whisper ("Hello there, this is a short test of speech synthesis.").

## Decisions (AFK)

- Checkpoint folder: `F:\_models\bark-small\`.
- No separate EnCodec download: the codec is inside `pytorch_model.bin` (`codec_model.*`), so nothing extra is fetched.
- Owner instruction (2026-12-18, standing): install Python, clone the reference repos to `C:\Git-Public\example\`, use them for the best results, download one model at a time.
- Sampling for the reference and the port follows the checkpoint's generation config (semantic and coarse temperature 0.7, top-k 50; fine temperature 0.5). Greedy is not used (it collapses).
- Superseded 2026-12-18: each stage is checked against the reference's logits (teacher forcing) and the whole pipeline is checked by Whisper, not only a shape check.

## Open

- Resolved in B1: the `.bin` holds the codec (`codec_model.*`) as well as the three GPTs.
- Licence of the `facebook/encodec_24khz` weights (B5 checks it; the tag and card are read then).

## Performance pass (2026-12-19)

Benchmark: `BarkPerfBenchmarkTests` (gated by `STINGRAY_RUN_BARK_PERF=1`), the two-sentence text in that file, 12.49 s of audio, seed 0.
Machine: 8 physical cores, shared with the owner's use, so timings carry about ±20% noise on single runs.

| Version | Semantic | Coarse | Fine | Codec | Total | Runs |
|---|---|---|---|---|---|---|
| Before (commit 1171ebf8) | 23.7 s | 682.9 s | 116.4 s | 4.6 s | 827.7 s | 1 (PC in use) |
| Batched prefill, shared block attention, decode attention, parallel mat-vec | 10.4 s | 65.6 s | 12.9 s | 4.2 s | 93.2 s | 1 (3 later runs: 94.2, 96.0, 95.1 s) |
| **Final: managed decode projections (deterministic)** | 11.2 s | 70.5 s | 11.6 s | 4.0 s | **97.1 s** | 3 (96.6, 98.2, 98.4 s) |

Token counts are unchanged across versions (625 semantic, 1874 coarse, 937 fine frames), and the WAV from the CLI is byte-identical
to the pre-pass output (5 runs), so the speed changes did not change the audio.

Per-operation timings (`MicroTimings_RealCheckpoint`, 3 repeats, noisy): prefill of 887 tokens about 1.3 s; one decode step 19 ms
(memory-bound: about 340 MB of weights read per token); one 1024-frame fine window about 2.1 s; GELU over 887x3072 about 22 ms.

CLI, the one-sentence check: 3.75 s of audio in about 35 s (real-time factor 9.3), down from 259 s (69x).

### What changed

1. Prompts go through one batched prefill (`BarkCausalGpt.Prefill`): the semantic prompt (257 positions) and each coarse window
   (up to 887 positions). Each projection is one GEMM over the rows, so each weight is read once per prompt. A test checks that
   prefill and the step loop agree on logits and caches (`SemanticStage_Prefill_MatchesTheStepLoopOnTheRealCheckpoint`).
2. Block attention (`BarkAttention`) is shared by the causal prefill and the non-causal fine model. Each head's two products are
   GEMMs; the packed copies of the temporary key and value matrices are disposed explicitly (`PackedLinearF32` is disposable),
   so their native memory is freed when the block ends, not by the finalizer.
   Checked against a naive reference (`BarkAttentionTests`, 4 cases).
3. Decode attention uses SIMD dot products and multiply-adds (`TensorPrimitives`).
4. Decode projections are managed row dot products, split across threads for outputs of 2048 or more. Every output is computed
   the same way at any thread count.
5. `DenseKernels.LinearBatchedNoBias` keeps the weight and the packed object alive until the GEMM returns (`GC.KeepAlive`). This
   is a lifetime precaution in the shared kernel; it changes no numbers.

### Correctness and stability

- Golden set (`BarkReferenceGoldenTests`): 5/5, three identical runs. Codec 3.2e-5, semantic 2.2e-5, coarse windows 2.3e-5 to 3.0e-5,
  fine 1.7e-3, with zero argmax mismatches throughout.
- Unit: GPT 5/5, attention 4/4, fine 3/3, codec 2/2, checkpoint 4/4.
- Stability: 5 CLI runs and 3 benchmark runs of the final code, no access violation.

### Open findings

- **Shared kernel race: resolved by a workaround (2026-12-19).** The mechanism was found by an Opus subagent and reproduced here. Under tiered PGO and on-stack replacement, the JIT inlined `DenseKernels.LinearBatchedNoBias`, with its pinned `fixed` regions, into the caller `BarkCausalGpt.StepVector`. A garbage collection during the parallel mat-vec then gave wrong or NaN results.
  Evidence: the failing configuration (plain single-row call in `Project`) failed 2 of 2 here, and 6 of 6 earlier. With `[MethodImpl(NoInlining)]` on `LinearBatchedNoBias`, six of six golden runs passed at 2.09808e-5. The subagent also found that `DOTNET_TieredCompilation=0`, `DOTNET_TieredPGO=0`, `DOTNET_TC_OnStackReplacement=0`, and a large `DOTNET_GCgen0size` each pass 3 of 3, and that `AggressiveOptimization` on the kernel alone still fails. The Audio suite (592 tests, 0 failed) and `MatVecF32Multi` (4 of 4) pass with the fix.
  Not done: the exact faulty instruction or GC-info entry is not identified; the release runtime cannot dump GC info, so a checked runtime and a dotnet/runtime report would be needed (not filed: owner decision). Not audited: other pinned-plus-parallel callers (`PackedLinearF32.Forward`, `PackedSgemmF32`). The earlier access violations in `PackedSgemmF32.RunTile` may be the same class. Bark itself uses managed projections, which are deterministic and about 4% slower than the direct call.


- Three access violations in `PackedSgemmF32.RunTile` were seen while the temporary packed matrices were freed by the finalizer
  (before item 2's explicit disposal). None has been seen since (8 runs). Not proven to be the same cause.
  Audit 2026-12-19 (pinned-plus-parallel paths): `PackedLinearF32.Forward` read the native panels and then nothing kept
  the object alive, so its finalizer could free the panels during the parallel GEMM whenever a caller held no other
  reference. That matches these access violations (temporary packed matrices, before explicit disposal). Fixed with
  `GC.KeepAlive(this)` after the GEMM (3cd64d65); the other native-memory finalizers (`CpuSgemm` thread buffers,
  `QuantizedWeightCache`) are held by long-lived owners. The NoInlining hole in `LinearBatchedNoBias` is a separate case:
  its failing path was the single-row mat-vec on pinned managed arrays, with no finalizer involved.

### Not done

- Decode is memory-bound at about 19 ms per step; the coarse stage is about 70% of the total, half of it prompt prefill. Going lower
  needs lower-precision weights or a change to the window algorithm, and either changes the numbers.
- Semantic top-k still sorts the 10001 candidates each step (about 0.5 s per sentence). GELU uses the shared approximation (small).
- Speaker presets: wired 2026-12-19 (see B7b at the end).

## DRY pass (2026-12-19)

- [x] The causal GPT and the fine model each had their own LayerNorm (double mean and variance, eps 1e-5), the fine one
  with a bias. Now one `BarkCausalGpt.LayerNorm(x, weight, bias)` and `LayerNormRows` (an empty bias adds nothing, so
  the causal path's arithmetic is unchanged). Already shared before this pass: the block attention (`BarkAttention`),
  the batched projections (`DenseKernels.LinearBatchedNoBias`), the exact GELU (`MimiCodecDecoder.GeluErfInPlace`)
  and the codec decoder (`EncodecDecoderKernels`). Left apart on purpose: the decode-step `Attend` (one query over the
  cache) and the block `Multihead` have different shapes and kernels.
- Evidence: Bark test classes after the change: BarkReferenceGoldenTests 5/5 (29.8 s), BarkGptTests 5/5, BarkFineTests
  3/3, BarkAttentionTests 4/4, BarkPipelineTests 1/1 (35.5 s).
- Decision (AFK, 2026-12-19): the decode projections stay managed (`Project`) rather than going back to the direct
  `LinearBatchedNoBias` call. The direct call is about 4% faster and is now protected by NoInlining, but the managed
  form is deterministic by construction and the root cause of the race is not identified. Revisit if the JIT hole is
  pinned down.

## B7b. Speaker presets (voice history prompts), 2026-12-19

- [x] Done. `Bark/BarkVoicePreset.cs` reads suno's `.npz` presets (int64 or int32 members; `coarse_prompt` is stored
  Fortran-ordered in suno's files and is reordered to C order; ranges as suno asserts: semantic 0..9999, codes 0..1023,
  two coarse rows, eight fine rows). `BarkPipeline` conditions every stage on the preset as HF `BarkModel` does:
  semantic history (last 256, pad 10000), coarse history (`BarkCoarseModel.preprocess_histories`, including the two-token
  trim), fine history (last 512 frames, then HF's window loop, now also for clips over 1024 frames, which the old code
  could not hold). Without a preset every stage runs as before (same code path; the existing Bark classes pass unchanged).
- Evidence (real weights, reference `golden\voice_en6`, made by `golden\dump_voice_teacher_forced.py` with the HF
  `BarkModel` and `v2/en_speaker_6`, seed 0):
  - `BarkVoicePresetTests` 7/7, 0 skipped, about 73 s: the reader on the real preset (lengths 309 / 464 / 464), synthetic
    presets (int64, int32, Fortran order, every rejection), name resolution, the three teacher-forced goldens, and a
    stage glue test (`Stages_WithVoice_ProduceTheReferenceShapesAndCodeRanges`).
  - Semantic: 201 steps, max abs logit diff 2.48e-5, 0 argmax mismatches. The unprompted control gives a first-step
    difference of 16.4, so the golden does test the history.
  - Coarse: windows 0, 1 and 9 (last), prompts equal to the reference exactly (`Assert.Equal` on the ints), logits
    max abs diff 2.67e-5, 2.67e-5, 2.86e-5, 0 argmax mismatches.
  - Fine: 300 frames, 464 history rows, codebooks 2..7, max abs logit diff 1.48e-3, 0 argmax mismatches (the same
    gap as the unprompted golden, 1.7e-3, not explained).
  - Regression (same build): `BarkReferenceGoldenTests` 5/5 (30 s), `BarkPipelineTests` 1/1 (35 s), `BarkGptTests` 5/5,
    `BarkFineTests` 3/3, `BarkAttentionTests` 4/4, `BarkCheckpointTests` 4/4, `BarkCodecTests` 2/2; env-var registry
    (`KnownEnvironmentVariablesTests`, which holds the inventory and class-map checks) 14/14.
- How to pick a voice: set `STINGRAY_TTS_BARK_VOICES` to a folder that holds `v2\en_speaker_6.npz` (the suno assets
  folder `example\bark-ref\bark\bark\assets\prompts` works). Then `POST /v1/audio/speech` with `model` = `bark` and
  `voice` = `v2/en_speaker_6`, or the CLI `stingray tts -e bark -m <folder> -v v2/en_speaker_6`. Only files inside that
  folder are read: a rooted path, a drive, `..` segments or a name resolving outside it is refused (orchestrator review,
  2026-12-19: voices arrive over HTTP; `BarkVoicePresetTests.Resolve_OnlyReadsInsideThePresetsFolder`). A voice that is not a preset (the default `af_heart` of the OpenAI route) is unprompted.
- Decisions (AFK, recorded here): an unknown name is unprompted, not an error, because the OpenAI route sends `af_heart`
  on every request. The server capability row for `bark` now has `NamedVoices = true`, so the route accepts the voice
  (before it refused any voice). The env var is classed `expert`.
- Not done: no Whisper or listening check of a preset output; the sampled tokens are not compared with torch's sampler
  (not reproducible); the fine golden uses the reference's convention (pad rows past the clip are 1024, as in
  `dump_teacher_forced.py`); multi-window fine clips (over about 512 new frames) are not golden-checked, only the single
  window of this reference run.
- Resolved in review (2026-12-19): the explicit `.npz` path form the coder added was removed, so a request cannot reach
  files outside the presets folder.
