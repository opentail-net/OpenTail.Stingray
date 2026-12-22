# Completed items split from 2026-12-18-bark-tts-plan.md (2026-12-22)

Finished items moved word for word out of [../3-product-and-runtime/2026-12-18-bark-tts-plan.md](../3-product-and-runtime/2026-12-18-bark-tts-plan.md). Open items stay there. Each block notes the section it came from.

> from: ## Stages

- [x] **B1. Reader and config.** (done 2026-12-18: `TorchCheckpointReader` now reads bool storage, which the causal masks need (1 byte per element, mapped to 0 or 1); `BarkCheckpointTests` 4/4 on the real file: 12 blocks of 7 tensors for semantic and coarse, 12 of 8 for fine, 32 EnCodec quantizer levels, shapes as the config, mask values 0/1. The codec IS in the checkpoint as `codec_model.*`, so B5 needs no separate download. Config: 12 layers, 12 heads, width 768, bias false in linears; semantic input 129600, output 10048; coarse input and output 12096; fine input 1056 (8 tables), output 1056 (7 heads); codec 24 kHz, codebook 1024 x 128, upsampling [8,5,4,2], 2 LSTM layers, 6 kbps = 8 codebooks, 75 Hz. The Embeddings suite (61 tests, 0 failed) passes after the reader change; 41 skip (checkpoints absent), so the float path is covered by reading the diff, not by those tests.) Read `pytorch_model.bin` with `TorchCheckpointReader` and list the tensor names and shapes
  for the three stages. Check the EnCodec 24 kHz config against `EncodecDecoderKernels`. Test: the names and shapes match the
  config.

- [x] **B2. Semantic GPT** (text to semantic) (done 2026-12-18: `Bark/BarkGpt.cs`, `BarkCausalGpt`; `BarkGptTests` 4/4 with the LayerNorm and GELU checked by hand and one real semantic step, deterministic. Golden 2026-12-18: teacher-forced logits on the reference's 232 sampled tokens, max abs diff 1.9e-5, 0 argmax mismatches (`BarkReferenceGoldenTests.SemanticStage_TeacherForced_MatchesReferenceLogits`)).

- [x] **B3. Coarse GPT** (semantic to coarse codebooks 1 and 2) (done 2026-12-18: the same `BarkCausalGpt` with prefix `coarse_acoustics.`, vocabulary 12096; one real coarse step in `BarkGptTests`. Golden 2026-12-18: teacher-forced logits for three sliding windows (windows 0, 1 and 11, the last with 630 history tokens), max abs diff 2.7e-5, 0 argmax mismatches (`CoarseStage_TeacherForced_MatchesReferenceLogitsForFirstWindowsIncludingHistory`)).

- [x] **B4. Fine model** (non-causal, codebooks 2 to 8) (done 2026-12-18: `Bark/BarkFine.cs`, `BarkFineModel`; 8 input tables summed up to the predicted codebook, 7 heads, biased LayerNorms; `BarkFineTests` 3/3 on the real checkpoint, deterministic, codebook 0 and out-of-range codes rejected. Golden 2026-12-18: teacher-forced logits for codebooks 2 to 7 over the 1024-frame window (pad frames included, as the reference), max abs diff 1.6e-3, 0 argmax mismatches (`FineStage_TeacherForced_MatchesReferenceLogits`). The gap is larger than the GPT stages and is not yet explained; the argmax matches everywhere.)

- [x] **B5. Codec decode**: 8 codebooks to 24 kHz waveform (done 2026-12-18 as structure: `Bark/BarkCodec.cs` loads `codec_model.*` from the checkpoint (no separate download). The shared EnCodec kernel gained three optional settings, all off by default: causal convolutions, reflect padding, and 1x1 shortcut convolutions (Bark has `use_conv_shortcut`). `BarkCodecTests` 2/2: 25 frames decode to exactly 8000 samples, finite and not silent. Golden 2026-12-18: the codec decodes the reference's own sampled fine codes (347 frames) to the reference waveform, max abs diff 3.2e-5 over 111040 samples (`Codec_ReferenceFineCodes_MatchReferenceWaveform`). The AudioGen EnCodec golden test SKIPs here (its checkpoint is absent), so the shared default path is not run.)

- [x] **B6. BERT WordPiece tokenizer** (done 2026-12-18: the engine's `Core/BertWordPieceTokenizer` with `vocab.txt`, `doLowerCase: false`, no special tokens (the Bark processor adds none). Golden: the 12 token ids for "Hello there, this is a short test of speech synthesis." match the reference's `input_ids`, zero-padded to 256 (`Tokenizer_MatchesReferenceInputIds`).)

> from: ## Performance pass (2026-12-19)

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

> from: ### Not done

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

> from: ## B7b. Speaker presets (voice history prompts), 2026-12-19

- [x] Done. `Bark/BarkVoicePreset.cs` reads suno's `.npz` presets (int64 or int32 members; `coarse_prompt` is stored
  Fortran-ordered in suno's files and is reordered to C order; ranges as suno asserts: semantic 0..9999, codes 0..1023,
  two coarse rows, eight fine rows). `BarkPipeline` conditions every stage on the preset as HF `BarkModel` does:
  semantic history (last 256, pad 10000), coarse history (`BarkCoarseModel.preprocess_histories`, including the two-token
  trim), fine history (last 512 frames, then HF's window loop, now also for clips over 1024 frames, which the old code
  could not hold). Without a preset every stage runs as before (same code path; the existing Bark classes pass unchanged).
