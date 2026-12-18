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
- [x] **B2. Semantic GPT** (text to semantic) (done 2026-12-18: `Bark/BarkGpt.cs`, `BarkCausalGpt`; `BarkGptTests` 4/4 with the LayerNorm and GELU checked by hand and one real semantic step, deterministic. No reference values, so unverified).
- [x] **B3. Coarse GPT** (semantic to coarse codebooks 1 and 2) (done 2026-12-18: the same `BarkCausalGpt` with prefix `coarse_acoustics.`, vocabulary 12096; one real coarse step in `BarkGptTests`. Unverified).
- [x] **B4. Fine model** (non-causal, codebooks 2 to 8) (done 2026-12-18: `Bark/BarkFine.cs`, `BarkFineModel`; 8 input tables summed up to the predicted codebook, 7 heads, biased LayerNorms; `BarkFineTests` 3/3 on the real checkpoint, deterministic, codebook 0 and out-of-range codes rejected. Unverified).
- [x] **B5. Codec decode**: 8 codebooks to 24 kHz waveform (done 2026-12-18 as structure: `Bark/BarkCodec.cs` loads `codec_model.*` from the checkpoint (no separate download). The shared EnCodec kernel gained three optional settings, all off by default: causal convolutions, reflect padding, and 1x1 shortcut convolutions (Bark has `use_conv_shortcut`). `BarkCodecTests` 2/2: 25 frames decode to exactly 8000 samples, finite and not silent. Not checked for audio quality until B7. The AudioGen EnCodec golden test SKIPs here, so the shared default path is not run; the commit stays local.).
- [ ] **B6. BERT WordPiece tokenizer** for the text front end (`vocab.txt`). Check whether the engine's WordPiece path covers it.
- [ ] **B7. Voices and registration** (engine `bark`, a speaker preset from `speaker_embeddings/`). STATUS and README rows only
  after an intelligible Whisper round trip (rule 10).

## Verification standard

No Python on this machine, so the only end-to-end check is a Whisper-base round trip. Stage tests check shapes, lengths and
invariants.

## Decisions (AFK)

- Checkpoint folder: `F:\_models\bark-small\`.
- The EnCodec 24 kHz weights are downloaded only at B5, after the GPTs are in place.
- The first Bark check uses the semantic stage alone: one forward pass, shape and finiteness only.

## Open

- Resolved in B1: the `.bin` holds the codec (`codec_model.*`) as well as the three GPTs.
- Licence of the `facebook/encodec_24khz` weights (B5 checks it; the tag and card are read then).
