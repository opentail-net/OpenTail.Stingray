# Kyutai TTS (kyutai/tts-1.6b-en_fr) port plan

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
- [ ] **S5. Text state machine and generation loop** (`TTSModel.generate`, `prepare_script`, delays, `second_stream_ahead`).
- [ ] **S6. Voices.** Fetch one voice from `kyutai/tts-voices`, load its speaker tensor. Decision (AFK): default to the first
  voice in the repo whose name is in the English set, and record the name.
- [ ] **S7. Register** as engine `kyutai` (server, CLI, env vars, inventory rows). STATUS and README rows only after a
  Whisper round trip gives an intelligible sentence (rule 10). Until then the engine stays unregistered, as Dia is.

## Verification standard

No Python on this machine, so the only end-to-end check is a Whisper-base round trip of a known sentence. Stage tests
compare shapes, lengths, invariants and round trips, not reference values.

## Decisions (AFK)

- Checkpoint folder: `F:\_models\kyutai-tts-1.6b-en_fr\` (same place as the other checkpoints).
- The Mimi file is downloaded first (S1 needs it); the LM file (3.5 GB) only at S3.
- Disk: F: had about 43 GB free after the Dia shards (6.4 GB).

## Open

- Whether the reference's cross-attention to speaker embeddings needs the voice file at stage S3 (decision: yes, load it
  at S3 and test with the default voice).
