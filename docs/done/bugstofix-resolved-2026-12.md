# Correctness items resolved — December 2026

## 35. Qwen3-TTS seeded streaming and offline generation diverge

Streaming restarted its random generator after drawing the first
semantic code. Offline continued with the same generator for the
acoustic codebooks. Both paths now use the same frame generation loop
and draw semantic and acoustic codes from one seeded sequence.

On 2026-12-28, a temporary trace compared seven frames with all
16 codebooks per frame, seed 42, and the prompt used by the public
variant smoke test. On 73ddfb19, the first differing frame was frame
one in 0.6B Base and frame two in 1.7B CustomVoice Serena (both Q8_0).
With the shared loop, all seven frames matched for both checkpoints
and their offline frames matched 73ddfb19. Both streams emitted 3,
3 and 1 frames, with 1,920 samples per frame. The trace was removed.

Five public API smoke cases passed. The two seeded parity cases
matched the offline waveform bit for bit when streamed as one chunk,
which gives both decoders the same codec history. Multi-chunk decoding
uses bounded history. The existing 0.6B Base and 1.7B CustomVoice
offline WAV hashes also matched. VoiceDesign was outside this run.

## 32. Streaming ASR window overlap

Citrinet, Parakeet, QwenASR and Whisper used to transcribe the entire
buffer when it crossed one window, then remove only the first window.
Their shared streaming reader now transcribes consecutive windows of
two seconds (30 for Whisper) and flushes the final partial window
once. Window sizes and offsets use the incoming sample rate. Each
recognizer still handles resampling in its existing transcription path.

Verified on 2026-12-28 with nine focused tests covering oversized and
irregular chunks, exact sample order, 16 and 24 kHz inputs, empty and
partial windows, a silent window and cancellation. Each public streaming
entry point also matched independent offline transcriptions of the same
windows on one oversized 24 kHz speech chunk. Text and segment timestamps
matched exactly, including the tail in each case.

| Checkpoint | Audio fed in one chunk | Segments by window |
| --- | --- | --- |
| Citrinet Q8_0 | Two 2-second windows and a 1.75-second tail | 1, 1, 1 |
| Parakeet TDT v3 Q4_K | Two 2-second windows and a 1.75-second tail | 4, 4, 4 |
| Qwen3-ASR 0.6B Q4_K | Two 2-second windows and a 1.75-second tail | 1, 1, 1 |
| Whisper Tiny | One 30-second window and an 8.56-second tail | 2, 2 |

## 31. External-cache sequential prefill mishandles leading dense layers in MoE models

Commit `93a3e7e0` moved `ForwardCore` onto the shared `ForwardWithCache`
decoder. The generic trunk calls `FfnBlock(layer)`, whose dispatch uses
`IsMoeLayer(layer)` and leaves the leading dense layers on the dense FFN.
`BailingMoe2LeadingDenseSyntheticTests` covers a leading dense layer and
compares the sequential external-cache path with token-by-token decode.
The focused synthetic test passed on 2026-12-28. A real DeepSeek model
comparison was outside this verification.

## 30. IQ4_XS AVX2 kernel vs scalar: CI mismatch on the Linux runner

**Resolution (2026-12-01):** the cause was in the scalar path, not the AVX2 path. `DotIq4Xs_Q8K_Scalar` rounded a float product for every 32-value group, and `DotIq4Xs_Q8K_Avx2` keeps the integer sums exact and rounds once per 256-value superblock. Against an exact double-precision reference, the scalar path was the less accurate one.

**Evidence (2026-12-01):**
- Seed scan at the failing shape (3 rows, 4096 columns, 2000 seeds, `IqAvx2SeedScanProbeTests`, opt-in `STINGRAY_IQ_SCAN=1`). Before the fix: worst |scalar − exact| 4.105e-3, worst |AVX2 − exact| 1.120e-3; the scalar was further from exact on 3667 of 5230 rows. After the fix: worst |scalar − exact| 1.292e-3; the scalar was further from exact on 1900 rows; worst |AVX2 − scalar| fell from 4.395e-3 to 1.465e-3.
- Regression test `IqScalarAccuracyTests.DotIq4Xs_Q8K_Scalar_IsNoLessAccurateThanAvx2_AgainstExact` (200 seeds, default run): passes with the fix (worst scalar 1.5× worst AVX2 bound). Mutation check: restoring the per-group rounding fails it (worst scalar 2.640e-3 against AVX2 1.120e-3). Restored; passes.
- `SimdKernelsIqQ8KTests` (the AVX2-versus-scalar comparisons) 13 total, 0 failed, 1 skipped (the opt-in scan). `ForwardPass.Fast` full default run after the fix: 1311 total, 0 failed, 17 skipped.

**Limits recorded:** the CI criterion (absolute and relative difference both above 1e-3) was not reproduced in 6000 rows, before or after the fix. The CI failure (rel 1.4e-3 on a small output) needs cancellation between large terms, which is rare. The fix removes the extra error that made the scalar path most likely to fail that criterion; the cross-path test is unchanged, and the new regression test compares each path with the exact value. The earlier nondeterministic seed (`string.GetHashCode()`) was already fixed.

**Files:** `src/OpenTail.Stingray.Cpu/SimdKernels.cs` (`DotIq4Xs_Q8K_Scalar`); `tests/OpenTail.Stingray.Tests.ForwardPass.Fast/IqExactReference.cs`, `IqScalarAccuracyTests.cs`, `IqAvx2SeedScanProbeTests.cs`.

## 33. FunASR streaming timestamps restart at zero

Streaming windows were transcribed in buffer-relative time, so each
window's segment started at 0 and the next window's segment also started
at 0. Only the segment ID advanced. `FunAsrPipeline.StreamWindowsAsync` now
places each window's first segment on the stream's timeline: the samples
transcribed before the window, including windows that had no speech, are
added to its times. The window is two seconds of the stream's own rate
(it was 16000 x 2 samples whatever the rate).

Five tests in `FunAsrStreamWindowTimingTests` (no model weights, fake
transcriber): two full windows and a trailing partial window at 16 kHz; a
silent window that does not move the later segment back to zero; a 48 kHz
stream; a stream ending on a window boundary; invalid rate or window refused.
Full `OpenTail.Stingray.Tests.Audio` default run: 875 total, 0 failed, 482
skipped (model-gated).

Audit, 2026-12-31: the other streaming iterators do not share the defect. Paraformer, SenseVoice, Voxtral and Wav2Vec2 CTC buffer the whole stream and transcribe it once, so their single segment is already on the stream's timeline. Citrinet, Parakeet, Qwen ASR and Whisper use `SpeechStreamWindows.TranscribeAsync`, which adds each window's start to its times (its tests cover that). So none of the ten streaming iterators can restart times at zero, and none repeats words through windowing. A repeated-word report (handover of 2026-12-23) would then come from a model decoding a short window, and it is not reproduced.

## 34. Legacy `QwenTtsDacDecoder` presents synthetic output as codec decoding

The class builds its waveform from code-derived harmonic formulas and never
reads checkpoint weights. Its documentation now says so, the class is marked
`[Obsolete]` as a warning (not an error), and the message points to
`QwenTtsPipeline`, which runs the real codec. Existing code still compiles.
The one fast test that calls it is marked as checking synthetic output on
purpose. `OpenTail.Stingray.Tests.Audio.Fast` QwenTTS class: 4 passed.

