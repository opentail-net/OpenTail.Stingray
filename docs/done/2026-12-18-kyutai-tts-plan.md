# Kyutai TTS (kyutai/tts-1.6b-en_fr) port plan

> **Completed; moved from `docs/3-product-and-runtime/2026-12-18-kyutai-tts-plan.md` on 2026-12-22.** The engine is ported, registered, timed and checked live.

Status: started 2026-12-18. Owner asked for the models to be added one at a time (2026-12-18). AFK: decisions below are
mine and are recorded here and in the commit messages.

Checkpoint (HF `kyutai/tts-1.6b-en_fr`, CC-BY-4.0, not gated, read 2026-12-18):
- `dsm_tts_1e68beda@240.safetensors` (3.5 GB, 418 tensors): LM (`transformer.layers` x160, 16 layers), depformer
  (`depformer.layers` x104, 4 layers, one set of weights per codebook step), `depformer_emb.*`, `condition_provider.conditioners.*` (8).
- `tokenizer-e351c8d8-checkpoint125.safetensors` (367 MB, 318 tensors): Mimi codec, 32 codebooks (`quantizer.rvq_first` x1,
  `quantizer.rvq_rest` x31).
- `tokenizer_spm_8k_en_fr_audio.model`: SentencePiece text tokenizer (8k, English and French).
- `config.json`: card 2048, n_q 32, dim 2048, 16 heads, 16 layers, text_card 8000, depformer dim 1024 (4 layers, 16 heads),
  `positional_embedding: rope` (INTERLEAVED RoPE, max_period 10000), `gating: silu`, `norm: rms_norm_f32`, `delays` (2 for audio
  codebooks, 0 for the first two), `tts_config.audio_delay` 1.28 s, `second_stream_ahead` 2.
- Voices: `kyutai/tts-voices` (speaker embeddings, not yet fetched).

Reference: `kyutai-labs/moshi` `moshi/moshi/models/tts.py`, `lm.py`, `loaders.py`, `compression.py`; `modules/transformer.py`,
`modules/rope.py` (read 2026-12-18).

## Stages

- [x] **S1. Mimi decoder with 32 codebooks.** (done 2026-12-18; evidence: `KyutaiMimiDecodeTests` 2/2 on the real Kyutai Mimi file, 12 frames of 32 codebooks give 23040 finite samples, not silent; 8-codebook path on the same file also passes. PersonaPlex real-weight tests SKIP on this machine (checkpoint absent), so the PersonaPlex default path is not run here; commit is local, not pushed, until they run.) Make the checkpoint prefix (default `mimi/`) and the codebook count
  (default 8) parameters of `PersonaPlex/MimiCodecDecoderWeights.Load`; the decode reads the count from the loaded weights.
  Test: real Mimi file (gated by env var, visible skip); 32-codebook decode gives 1920 samples per frame, finite, non-silent.
  Decision (AFK): the existing 8-codebook PersonaPlex path must not change; its tests must still pass.
- [x] **S2. SentencePiece encoder.** (done 2026-12-18. The `.model` is UNIGRAM (model_type 1), 8000 pieces, normaliser `identity`
  with no charmap, pad id 3. `Audio/Kyutai/SentencePieceUnigram.cs`. Evidence: `SentencePieceUnigramTests` 6/6: hand-made model segmentations
  worked out by hand, unknown fusion, control symbols, refusal of unsupported files, and on the real file the round trip of five
  English and French sentences with no unknown ids. OPEN: no golden comparison against the Python `sentencepiece` package (no Python here).)
- [x] **S3. LM transformer (16 layers, dim 2048).** (done 2026-12-18 as shape, finiteness and cache-invariant evidence only: `KyutaiLm.cs`; `KyutaiLmTests` 6/6 including one real-checkpoint run of four steps; NO reference values, so the numbers are unverified until the end-to-end Whisper check. Decisions: rms_norm_f32 eps 1e-8; norm_cross is a LayerNorm with bias (eps 1e-5); cross-attention keys and values come from one projection of the speaker tensor plus sinusoidal positions; cfg is applied by the conditioner, so no uncond branch when cfg_coef is 1.0 (CFG distilled).) Interleaved RoPE (NOT Dia's half-split), RMSNorm (f32), SiLU gating,
  cross-attention to the speaker embedding (dim 512) with positional embedding, conditioners: `control` LUT (dim 2048, value
  `ok`) and `cfg` LUT (dim 16, values 1.0 to 4.0 in steps of 0.5). Test: tensor shapes; one forward step runs.
- [x] **S4. Depformer (4 layers, dim 1024, weights per codebook step, low-rank embeddings 128).** (done 2026-12-18: `KyutaiDepformer.cs`; `KyutaiDepformerTests` 4/4 including one real-checkpoint frame sampled twice to the same tokens. Decisions: temp 0.6 and top-k 250 for audio; the 11-set schedule is the config list; no RoPE in the depformer; the demuxed depformer text embedding is used as the checkpoint has it. Same unverified status as S3. Test: shapes; step runs.
- [x] **S5. Text state machine and generation loop** (done 2026-12-19, see "Solved" at the end. `TTSModel.generate`, `prepare_script`, delays, `second_stream_ahead`).
- [x] **S6. Voices.** Fetch one voice from `kyutai/tts-voices`, load its speaker tensor. Decision (AFK): default to the first
  voice in the repo whose name is in the English set, and record the name.
- [x] **S7. Register** as engine `kyutai` (server, CLI, env vars, inventory rows). STATUS and README rows only after a
  Whisper round trip gives an intelligible sentence (rule 10). Until then the engine stays unregistered, as Dia is.

## Verification standard

Written before Python was found on this machine (see "Solved" for the goldens since made). The end-to-end check is a Whisper round trip of a known sentence. Stage tests
compare shapes, lengths, invariants and round trips, not reference values.

## Decisions (AFK)

- Checkpoint folder: `F:\_models\kyutai-tts-1.6b-en_fr\` (same place as the other checkpoints).
- The Mimi file is downloaded first (S1 needs it); the LM file (3.5 GB) only at S3.
- Disk: F: had about 43 GB free after the Dia shards (6.4 GB).

## Open

- Whether the reference's cross-attention to speaker embeddings needs the voice file at stage S3 (decision: yes, load it
  at S3 and test with the default voice).

## Status after S5 (2026-12-18, evening)

- [x] S5 structure: `KyutaiTts.cs` (script to entries, state machine, generation loop with the audio hook and frame
  read-back), `KyutaiTtsPipeline.cs` (voice loading, Mimi decode and the reference's frame cropping).
  Tests: `KyutaiStateMachineTests` 2/2 (a hand-traced sequence: 3, 3, 8011, 11, 8013, 3, 8004; end at step 6);
  `KyutaiEndToEndTests` script split against the real tokenizer passes; the full synthesis runs with
  `STINGRAY_RUN_KYUTAI_E2E=1` (73 s, 103 frames, end_step 85, 6.8 s of audio).
- [x] **S5 verification: failed on 2026-12-18, passes since 2026-12-19 (see "Solved").** On 2026-12-18 Whisper-base transcribes the output as `(chewing)`.
- [x] **S6 voice:** `ex01-ex02_default_001_channel1_168s.wav` fetched (`speaker_wavs` shape [1, 512, 125]); loader in
  `KyutaiTtsPipeline.LoadVoiceFrames`.
- [x] **S7 register:** done 2026-12-19 (see "Registered").

### Blocker (depformer output too flat)

- The text channel is sharp (LM first-step entropy 0.47 against uniform 8.99), so the LM is doing something. The model
  never samples a new-word token itself, so the state machine forces it every time the padding runs out.
- The first-codebook depformer logits are flat: std 0.063, entropy 7.62 against uniform 7.63, so at temperature 0.6 the
  audio codes are close to random. That matches `(chewing)`.
- Scaling the LM hidden state by 100 makes the same depformer confident (entropy 0.21, p(argmax) 0.97). At x25 it is in
  between (entropy 7.37). So the depformer's response depends strongly on the input scale.
- Scale facts: the normalised LM hidden state has RMS 0.095 (out_norm alpha RMS 0.010). The depformer input projection has
  RMS 0.019. The final depformer state has RMS 0.14, and the head weights have RMS 0.017.
- Ruled out or not confirmed as the fix: feeding the pre-norm residual (RMS 2.96) to the depformer gives entropy 7.08, not
  peaked. The per-layer trace shows the attention and gating updates are non-zero (o RMS 0.05 to 0.5).
- Not yet checked: the reference's depformer residual and norm order (`norm_first`, the layer scale), and the depformer's
  causal context. Verification needs a reference run, and there is no Python on this machine.

### Speaker cross-attention fix (2026-12-19)

- Found by reading `moshi/models/tts.py` (`make_condition_attributes`) and `conditioners/base.py` (cloned to
  `C:\Git-Public\example\moshi-ref`, read only; running it was refused by the session's safety classifier): the reference
  builds the cross-attention source from `max_speakers` = 5 slots of the voice's frame count. Slot 0 holds the voice; the
  other four are masked, and the conditioner replaces masked positions by its `learnt_padding` vector
  (`condition_provider.conditioners.speaker_wavs.learnt_padding`, [1, 1, 2048]). The cross-attention has no mask, so all
  5 x 125 positions are attended, and the sine positional embedding runs over all of them. The port used only the 125
  voice positions.
- Fix: `KyutaiLm.PrepareCrossSource` adds the four padding slots when the checkpoint has the padding tensor.
- Result (`KyutaiEndToEndTests` with `STINGRAY_RUN_KYUTAI_E2E=1`, seed 1, "Hello there, this is a short test of speech
  synthesis."): 56 frames, end_step 38, 3.04 s. Whisper base now hears speech: "a little bit earlier, this is a bit easier
  to test with these things." (before: `(chewing)`). Rhythm and some words match; the start and several words do not, so S5
  is closer but not done.

### Solved (2026-12-19): the fault was in the Mimi decoder, not the depformer

The depformer, LM, conditioners, state machine, delays and audio hook were compared line by line with the reference source
and agree. The two parts that had never been checked against an independent implementation were then given goldens:

- **Tokenizer** against the Python `sentencepiece` package 0.2.2: 39 of 40 words matched. The miss was byte fallback
  (a character outside the vocabulary becomes its UTF-8 byte pieces; ours gave the unknown id). Fixed;
  `KyutaiTokenizerGoldenTests` 40 of 40.
- **Mimi decode** against transformers 5.7 `MimiModel` with the same checkpoint: relative RMS error 1.43, so unrelated.
  Two faults, both also in the PersonaPlex path: the codec transformer had no RoPE, and the frame-rate upsample kernel was
  reversed at load. With RoPE alone the error stayed at 1.44; with both fixed it is below 1e-3.
- **Mimi encode** against the same model: 188 of 192 codes equal; the final downsample pads with the first frame, not with
  zeros. Fixed: 192 of 192.

Goldens: `C:\Git-Public\example\kyutai-ref` (`spm_ids.py`, `mimi_ref.py`, `mimi_enc_ref.py`), outside the repo. Tests:
`KyutaiMimiDecodeTests` 4 of 4.

Result (`KyutaiEndToEndTests`, seed 1, the same 56 frames as before, 3.04 s): Whisper large-v3 and medium both transcribe
"Hello there, this is a short test of speech synthesis.", word for word. One sentence, one voice, one seed so far.

The flat first-codebook logits recorded as a blocker above were not a fault.

### Registered (2026-12-19)

- Engine `kyutai` in the CLI and the server. Voices by their `kyutai/tts-voices` path from `voices/` in the checkpoint
  folder (matched against the installed files, never used to build a path); a name that is not installed is a 400.
- The self-attention cache is a ring of 500 rows (the model's context). It was allocated for the 30,000-frame limit, about
  7.8 GB; now about 130 MB. `KyutaiEngineTests.Attend_OverAWrappedRing_EqualsTheFullCache`.
- Wider check, CLI, Whisper large-v3, all word for word: "The quick brown fox jumps over the lazy dog, and then it runs back
  home before the rain starts." (casual, seed 1); "Good morning. Your meeting with the design team has moved to three
  o'clock, so you have time for lunch." (casual, seed 2); "I didn't expect it to work on the first try, but it did!" (ex01,
  seed 3); "Bonjour, je m'appelle Claire et j'habite à Paris depuis cinq ans." (cml-tts/fr, seed 1).
- [x] Performance pass (2026-12-19). One clip (5.44 s of audio, casual, seed 1), generation time without the model load:
  63.2 s at the start, 13.6 to 14.0 s now (3 runs; RTF 11.6 -> 2.5). Per part, now: voice 0.44 s, LM 6.7 s, depformer 6.2 s,
  Mimi 0.3 s. The other baselines were 5.20 s in 60.0, 4.56 in 55.6, 4.72 in 55.4.
  - Weights kept in the checkpoint's own bfloat16 (`Primitives/DenseMatrix.cs`) and read by all threads: teacher-forced
    against float32, 0 of 58 text and 0 of 1,344 audio predictions change, largest logit difference 3e-5. The clip was
    byte-identical to the first port's at this stage. 30 s.
  - Q8_0 weights (`STINGRAY_TTS_KYUTAI_Q8=1`) are opt-in: 23.4 to 24.0 s against 28.0 to 30.4 at that stage, and Whisper still
    reads the sentence, but 189 of 1,344 audio predictions change, some at a margin of 0.73 (bound 0.05). Q8 for the LM
    only: 20 changes, worst margin 0.08. Depformer only: 181, 0.47.
  - Mimi convolutions vectorised in cache-sized blocks over all threads: about 15 s -> 0.3 s (PersonaPlex uses the same code).
  - Voice preparation batched, and kept for the next request with the same voice.
  - The LM and depformer now read about 4.8 GB of weights per audio frame, which is what limits them on this machine.
- [x] DRY pass (2026-12-19): Bark and Dia had their own copies of the float32/Q8_0 matrix type; all three now use `Primitives/DenseMatrix.cs`. Bark and Dia reference goldens pass unchanged.
- [x] Live server request (2026-12-19, Server.Host): a named voice and the default voice with a one-second `<break>`, both transcribed word for word by Whisper large-v3 (11.5 s and 13.8 s per request); an unknown voice is a 400 that lists the installed ones.

## Second performance pass (2027-01-01)

The same changes as in MOSS Nano: the keys and values of each head lie next to each other (`HeadKvCache`, which can now keep a window of the last positions), the heads are shared between the threads, and the
threads stay awake between the steps. The rotary angles are worked out once a frame instead of once a layer and head. The small network (depformer) uses the same cache.

Command line, `kyutai-tts-1.6b-en_fr`, 8 threads, old and new in turn, processor in light use by other programs:

| Sentence, seed | Weights | Before | After |
|---|---|---|---|
| "The meeting starts at nine…", 42 | as in the checkpoint (bfloat16, the default) | 2.66 | **2.16** |
| "Wow, that was…", 1 | the same | 2.68 | **2.33** |
| "The meeting starts at nine…", 42 | 8 bits (`STINGRAY_TTS_KYUTAI_Q8=1`) | 1.90 | 1.40 |
| "Wow, that was…", 1 | 8 bits | 1.94 | 2.07, every stage slower than in the run before: to repeat on a quiet computer |

Seconds of work per second of speech, without loading. The sound files of the default are the same byte for byte; highest memory 6.1 to 6.2 GB in both. By stage: the large network 5.4 to 5.5 s, now 3.9 to
4.2 s; the small one 5.0 to 5.2 s, now 4.4 to 4.9 s. The small one reads about 2.7 GB of weights a frame, so the speed of the memory limits it. Whisper base reads the four new clips back word for word.

`KyutaiPrecisionTests` (runs on request only): the default weights change none of 58 text and 1,344 sound choices. 8 bits stay opt-in: they change 189 of the 1,344, and whether that can be heard has not been measured.

**Later that day: the large network in 8 bits by default.** An 8-bit matrix does not round its inputs any more ([why](../4-performance/audio/2027-01-01-voices-ours-and-cpp.md#exact-inputs)). Of 1,344 sound choices the large network then changes 17, all near ties (float32 preferred its own by at most 0.024
logits), and none of the 58 of the text; the small one changes 69 and some are no near ties (0.24), so it keeps the weights of the file. In turn on a quiet computer, "The meeting starts at nine…", seed 42: 2.10 and 2.10 to **1.75 and 1.77** s of work per second of speech, highest memory 6.0 to 5.0 GB.
32 clips in each form (two sentences, seeds 1 to 16): Whisper base reads all 32 back word for word in both, and the predicted naturalness is 4.39 before and 4.40 after. `STINGRAY_TTS_KYUTAI_Q8`: `0` the weights of the file for both networks, `1` 8 bits for both, unset the large one only.
