# Popular TTS models we do not cover yet (research, 2026-12-18)

Eleven popular text-to-speech models that the engine did not serve on 2026-12-18 (Dia 1.6B was registered on 2026-12-19; see its section). Every number below comes from the Hugging Face API
(`https://huggingface.co/api/models/<id>?blobs=true`), the model card (`.../raw/main/README.md`), or the repo's `config.json`,
read on 2026-12-18. `downloads` and `likes` are the Hugging Face API fields, so they move over time. Licence tags are as
Hugging Face lists them; licence terms were not reviewed beyond the tag.

**Reuse column:** what already exists in `src/` that the model could use. Verified by reading the source files named.

| # | Model (repo) | Downloads / likes | Licence tag | Weights | Components | Reuse in `src/` | Effort | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Zonos (`Zyphra/ZONOS3-Mini`, `Zyphra/ZONOS2-GGUF`, `Zyphra/Zonos-v0.1-transformer`) | 370,920 / 501 (Zonos3-Mini); 98,740 / 9 (ZONOS2-GGUF); 45,783 / 434 (v0.1) | apache-2.0 | ZONOS2 GGUF: 4.9 GB (Q4_K) to 15.3 GB (F16), per its card; Zonos3-Mini repo 30.4 GB; v0.1 3.1 GB | ZONOS3-Mini is a distinct route: a Zonos3 language-model GGUF plus speaker-encoder and audio-generator projector weights; generation includes multi-codebook sampling and a streaming iSTFT audio head. The local upstream implementation is llama.cpp's `src/models/zonos3.cpp` and `tools/mtmd/models/zonos3-{spkenc,gen}.cpp`, not `zonos2.cpp`. | DAC decoder (`Parler/DacDecoder.cs`) is not the ZONOS3 audio head | Large | **Not integrated in Stingray.** Blocked on either a supported in-process Windows CPU host ABI for ZONOS3 generation or a C# port of the language model, speaker encoder, sampler, and codec/audio head. Do not add a CLI/catalog route until one of those paths is integrated and verified. |
| 2 | Kyutai TTS (`kyutai/tts-1.6b-en_fr`) | 97,383 / 382 | cc-by-4.0 | 3.8 GB (3.5 GB model + 367 MB Mimi tokenizer) | Mimi codec (decoder), Moshi-style backbone (1B) and depth transformer (600M), voice embeddings from `kyutai/tts-voices` | Mimi decoder (`PersonaPlex/MimiCodecDecoder.cs`) | Medium-large | **Registered as speech engine `kyutai` (2026-12-19; STATUS 🟡).** See the [plan](../done/2026-12-18-kyutai-tts-plan.md). Mimi is shared with CSM |
| 3 | Bark (`suno/bark-small`, `suno/bark`) | 14,481 / 265 (small); 12,024 / 1,582 (full) | mit | small 1.6 GB; full 20.7 GB | 3 GPT-style transformers (semantic, coarse, fine), EnCodec 24 kHz decoder, BERT tokenizer | EnCodec decoder (`EncodecDecoderWeights`) | Medium | **Queued.** Quality is known to be uneven |
| 4 | Dia 1.6B (`nari-labs/Dia-1.6B-0626`; original `nari-labs/Dia-1.6B` 4,065 / 2,881) | 29,072 / 135 (0626) | apache-2.0 | 6.1 GB safetensors (two shards) | Encoder-decoder transformer (12 + 18 layers), byte-level text, 9 audio codebooks with a delay pattern, DAC-44 kHz decoder | DAC decoder (`Parler/DacDecoder.cs`) | Medium | **Registered as speech engine `dia` (2026-12-19; STATUS 🟡).** Code in `src/OpenTail.Stingray.Audio/Dia/`. Network and DAC match transformers (`Dia/DiaReferenceGoldenTests`, `DacReferenceGoldenTests`). The model card's two-speaker dialogue is intelligible through the port; a one-line prompt is not (in the reference either). Not timed for quality. See section Dia below |
| 5 | IndexTTS-2 / 2.5 (`IndexTeam/IndexTTS-2`, `IndexTeam/IndexTTS-2.5`) | 23,670 / 789 (2); 32,378 / 295 (2.5) | none / other | 5.1 to 5.5 GB | GPT, s2mel flow model, BigVGAN vocoder, w2v-BERT 2.0 features, speaker encoder, Qwen emotion model | BigVGAN (1 file mentions it), Vocos | Large (6+ components) | **Deferred.** Licence tag `other` on 2.5 needs review first |
| 6 | Voxtral-4B-TTS (`mistralai/Voxtral-4B-TTS-2603`) | 2,452 / 958 | cc-by-nc-4.0 | 7.6 GB consolidated safetensors | Backbone and audio codec; named voice embeddings (`voice_embedding/*.pt`). `cstr/voxtral-4b-tts-GGUF` runs under the CrispASR `voxtral-tts` backend, not llama.cpp | none | Large, architecture not read | **Deferred.** Architecture unread (`params.json` not fetched) |
| 7 | CSM-1B (`sesame/csm-1b`) | 4,474 / 2,525 | apache-2.0 | 5.9 GB single file; 6.8 GB in two transformers shards | Llama-style backbone plus depth decoder, Mimi codec | Mimi decoder; Llama (`Engine/Architectures/LlamaArchitecture.cs`) | Medium | **Blocked: gated (`gated=auto`).** The owner must accept the access terms on Hugging Face. The ungated copy `unsloth/csm-1b` (6,148 downloads) exists; using it is an owner decision |
| 8 | OuteTTS 1.0 1B (`OuteAI/Llama-OuteTTS-1.0-1B`; GGUF `BricksDisplay/OuteTTS-1.0-0.6B-GGUF`) | 2,935 / 250 (official); 3,471 (0.6B GGUF) | cc-by-nc-sa-4.0 | 2.4 GB | Llama LLM that emits audio tokens, WavTokenizer decoder, speaker profiles | Llama (exists); WavTokenizer: none | Medium | **Queued.** Needs a WavTokenizer port |
| 9 | Spark-TTS 0.5B (`SparkAudio/Spark-TTS-0.5B`) | 2,757 / 751 | cc-by-nc-sa-4.0 | 3.7 GB (LLM 1.9 GB, BiCodec 0.6 GB, wav2vec2 1.2 GB) | Qwen2.5 LLM, BiCodec codec, wav2vec2 for cloning | Qwen2 (exists); wav2vec2 (`Wav2Vec2`); BiCodec: none | Medium-large | **Queued.** Gender, pitch and speed controls need no reference clip |
| 10 | Llasa-1B (`HKUSTAudio/Llasa-1B`) | 2,004 / 103 (Llasa-1B); 2,208 / 44 (Multilingual) | cc-by-nc-4.0 | 2.6 GB | Llama LLM (vocab 193,800), XCodec2 codec | Llama (exists); Vocos decoder (`VocosVocoder`) | Medium | **Queued.** XCodec2 port is the main work |
| 11 | MaskGCT (`Amphion/MaskGCT`) | 515 / 309 | cc-by-nc-4.0 | 6.1 GB, six files | Semantic codec, T2S and S2A models, acoustic codec, w2v-BERT | none | Large | **Deferred.** Lowest downloads of the eleven |

## ZONOS3-Mini: integration gate (2026-12-27)

**Status: not implemented or admitted in Stingray.** No ZONOS3 checkpoint was found in `F:\_models\tts` during this review, and Stingray has no ZONOS3 pipeline, engine alias, CLI route, server registration, or model-catalog entry. The model name must not appear as a runnable option until an engine can actually generate audio.

The local upstream reference checkout `example/llama.cpp` is at `5fb05ec11aa0f419d30ec9e6a15a9ef6f6fae912`. Its ZONOS3-specific path spans `conversion/zonos3.py`, `src/models/zonos3.cpp`, and `tools/mtmd/models/zonos3-gen.cpp` / `zonos3-spkenc.cpp`, with generation and streaming audio synthesis in `tools/mtmd/mtmd-helper-gen.cpp` and `mtmd-audio.cpp`. This is a multi-artifact TTS pipeline, not a single language-model call. The local build has `llama.dll` and `mtmd.dll`, but no dedicated ZONOS3 TTS C ABI was found. Those ignored example-build DLLs are not a Stingray deployment dependency or an in-process integration contract.

**Promotion gate:** (1) choose and pin a supported distributable host ABI or implement the necessary stages in C#; (2) identify and obtain the exact ZONOS3-Mini GGUF and companion projector files, recording licence and file layout; (3) add the `ITextToSpeechPipeline`, CLI/server/catalog routing only after the runtime boundary is real; (4) add synthetic tests for argument validation, missing companion files, native error propagation, and audio result shape; and (5) have the owner run focused Windows CPU parity and real-checkpoint smoke tests before updating `docs/STATUS.md`. The native llama.cpp sample is useful as an independent reference, not evidence that a Stingray port is correct or admitted.

## Sources

- Hugging Face API and model cards: the repo IDs in the table, read 2026-12-18.
- Reference code reachable and read: `huggingface/transformers` `models/dia/modeling_dia.py`, `models/csm/modeling_csm.py`,
  `models/bark/modeling_bark.py`; `nari-labs/dia` `dia/model.py`; `Zyphra/zonos2.cpp` (repo tree via the GitHub API);
  `kyutai-labs/delayed-streams-modeling` (README and repo tree).
- Codebase: `src/OpenTail.Stingray.Audio/Parler/DacDecoder.cs`, `src/OpenTail.Stingray.Audio/PersonaPlex/MimiCodecDecoder.cs`,
  `src/OpenTail.Stingray.Audio/Primitives`.

## Dia 1.6B: registered as speech engine `dia` (verified 2026-12-19)

**Status (2026-12-19):** registered as the speech engine `dia` (CLI `-e dia -m <folder> --tokenizer <DAC file>`; server
`STINGRAY_TTS_DIA` and `STINGRAY_TTS_DIA_AUX`), STATUS row 🟡. Input must be dialogue with `[S1]`/`[S2]` tags. The history
below is kept as the record of how it got here. The 2026-12-18 findings ("not intelligible", "never emits EOS") were the
one-line prompt and the cap, not the port; see "Prompt format is the cause".

**Checked and matching the reference (`nari-labs/dia` `dia/layers.py`, `dia/model.py`, `dia/state.py`, `dia/audio.py`; HF
`modeling_dia.py`):**
- Shapes of all 335 tensors (`model-0000{1,2}-of-00002.safetensors`, F32), and layer order (self-attention, cross-attention, MLP).
- RMSNorm (no `1 + w`), SwiGLU chunk order (first half is the gate), RoPE half-split with theta 10000, unscaled attention
  (scale 1.0, both implementations), grouped-query head mapping (query head h to KV head h / 4), no RoPE in cross-attention.
- The 9 channel embeddings (offset c * 1028) and the logits split (`c * 1028 + v`).
- The batched matmul kernel `DenseKernels.LinearBatchedNoBias` against a naive dot product at all Dia shapes
  (`DiaKernelTests`, 7 passing).
- The self-attention cache is used: a different step-0 frame changes the step-1 logits by about 8.0 (`DiaDiagnosticTests`).
- The text changes the conditional logits (max difference about 0.93 between two texts).
- The sampler masks and the CFG combination are unit-tested (`DiaLogicTests`, 9 passing).

**Evidence of the defect (`DiaDiagnosticTests`, real weights, run with `STINGRAY_RUN_DIA_REAL=1`):**
- The EOS logit sits about 12 below the best channel-0 audio logit on average over 200 sampled frames. EOS is never the argmax.
- Cross-attention in layer 17, head 0, locks onto text position 30 with weight 0.99 or more at every step (40 steps checked).
  Raw scores there reach about 12 against about 0 elsewhere. Layers 0 and 8 spread their weight. Other heads were not measured.
- Under argmax decoding, channel 0 repeats token 568 across the first four frames.

**Ruled out:** the batched kernel; the safetensors reader (64-bit offsets; tensors read at the right lengths); the weight-norm
fold in the DAC loader (`DacWeights` folds over the tensor's first dimension, as PyTorch does by default). Parler's output is
also `[Music]`, and it shares the DAC decoder with Dia. So the DAC decoder is not cleared yet, and it cannot be separated from
the network without a reference encoder or a reference run.

**Not yet checked:** other heads of cross-attention; the DAC decode on Dia codes against a reference; whether the reference
itself locks in layer 17 (this needs a reference run, and there is no Python on this machine); the attention between encoder
positions.

**Reference run, 2026-12-19 (transformers 5.7 `DiaForConditionalGeneration`, installed in `C:\Python314`; scripts in
`C:\Git-Public\example\dia-ref`, outside the repo):**
- The network matches the reference: `Dia/DiaReferenceGoldenTests` (encoder output max abs diff 1.9e-6; decoder logits
  for a BOS frame and 11 fixed random frames, conditional branch, max abs diff 6.8e-5, no argmax mismatches).
- The DAC decoder matches the reference: `DacReferenceGoldenTests` (transformers' `DacModel` with Parler's codec weights,
  max abs diff 7.6e-7). Parler's codec weights equal `descript/dac_44khz` (codebook 0 identical).
- The reference's own generation does the same thing as the port: `generate` with the processor's delayed BOS prefill,
  guidance 3.0, temperature 1.8, top-p 0.90, top-k 45, seed 0, text "[S1] Hello there, this is a short test of speech
  synthesis." ran to the 1,024-frame limit with no EOS, and its codes decode (through our DAC and through transformers'
  own `DacModel` from `descript/dac_44khz`) to audio that Whisper base hears as `[Music]` and Whisper medium as
  `(drill whirring)`.
- So the port is not the cause of what was seen. What is left: the prompt format (the model card's examples are
  multi-turn dialogue with both speaker tags) and the sampling settings; only one text and one seed were tried.

**Prompt format is the cause (2026-12-19, same day):** with the model card's two-speaker dialogue ("[S1] Dia is an open
weights text to dialogue model. [S2] You get full control over scripts and voices. [S1] Wow. Amazing. (laughs) [S2] Try it
now on Git hub or Hugging Face."), transformers' generation is intelligible (Whisper base: the four lines, with
"[LAUGHS]"), and so is the port: `DiaRealWeightsTests.Generate_ModelCardDialogue_WritesClip` (seed 1, 257 s, 12.6 s of
audio) transcribes as "DIA is an open weights text to dialogue model. / You get full control over scripts and voices. /
Wow. / Amazing. (laughs) / Try it now." A one-line `[S1]` prompt gives non-speech in both. The clip above stopped at 12.6 s because that test set a 1,100-frame
limit, which cut the last phrase ("on Git hub or Hugging Face" is missing). With the engine's own limit (3,072 frames) the CLI run
(`stingray tts -e dia`, seed 1) gives 14.26 s and Whisper base reads all four lines: "DIA is an open weights text to dialogue
model. / You get full control over scripts and voices. / Wow. Amazing. (laughs) / Try it now on GitHub or Hugging Face."
The test now uses the engine's limit: `DiaRealWeightsTests` 2 of 2 passed (`STINGRAY_RUN_DIA_REAL=1`, 393 s), and its clip is
byte-identical to the CLI's (14.26 s). Registration followed (server,
CLI, env vars, inventories, STATUS row), with the dialogue form documented as the expected input.

**Done (2026-12-19):** the comparison the 2026-12-18 note asked for (the network against the reference, on the same checkpoint)
is `Dia/DiaReferenceGoldenTests` and `DacReferenceGoldenTests`, in the reference run above.

**Performance pass (2026-12-19).** Decode was memory-bound on F32 decoder weights (about 6.4 GB read per frame for the
two CFG rows). The decoder's matrices (self-attention Q/K/V/O, cross-attention Q/O, gate-up, down, logits) are now
quantized to Q8_0 at load and run through `MultiTokenMatVec` (one weight pass for both rows); the encoder, the cross K/V
precompute and the embeddings stay F32. `STINGRAY_DIA_Q8=0` restores F32. `DiaDecodeTimingTests` (opt-in, 300 steps,
3 interleaved rounds per side): F32 144.6 / 150.2 / 155.5 ms per step, Q8 55.7 / 56.8 / 59.4 (about 2.6x). Load 2.7 s ->
5.8-6.9 s (quantization). End to end through the CLI, model card dialogue, seed 1: F32 14.26 s of audio in 300.3 s
(RTF 21.1), Q8 11.15 s in 138.9 s (RTF 12.5; the sampled path differs, so the lengths differ). Whisper base on the Q8
clip: "Dia is an open weights text to dialogue model. / You get full control over scripts and voices. / Wow. Amazing. /
Try it now on GitHub or Hugging Face." Golden: F32 unchanged (max abs 6.8e-5, no argmax mismatches); Q8 max abs logit
diff 0.42, relative RMS 2.1%, 6 argmax flips of 108, all near-ties (reference margin 0.009 to 0.025); the bound was no
flip at a margin of 0.05 or more (0.1 since 2026-12-26: a faster, equally exact activation gave 4 flips, one at 0.08). Not timed: the DAC decode and the sampler (the end-to-end gain is 1.7x against the
decoder's 2.6x).

### Short lines and droning (fixed 2026-12-26)

> The stored conversation and the temperature are others since 2026-12-27, for a steadier voice: [Dia, the repair by ear](../3-product-and-runtime/2026-12-27-voices-by-ear-repair-plan.md#4-dia-2026-12-27).

The owner's "Hello, how are you today?" came back as 29 s of a drone. Two causes, both fixed:

1. **Wrong sampling.** The port used the defaults of `Dia.generate` (temperature 1.2, top-p 0.95, top-k 45), which are for the first Dia. This checkpoint's own `generation_config.json`
   says 1.8, 0.90 and 50. With the old ones a proper two-speaker conversation of 9 s could drone for 30 s too (seed 1); with the new ones 8 of 8 seeds said it and ended by themselves
   (the six checked by Whisper medium are word for word).
2. **Too little text.** The makers advise 5 to 20 s of speech. A line of five words alone gave noise in 4 of 4 seeds even with the right sampling, and it did in the reference. Every request now
   goes on from `Dia/voice.bin`, 7 s of conversation that this port made itself (`DiaVoiceMakerDebugTest`, seed 5, the cleanest of the eight), as the makers' `voice_clone.py` goes on from a clip.

| Said after the stored conversation, two seeds each | Whisper medium |
|---|---|
| "Hello, how are you today?" | exact, exact (and again twice through the CLI) |
| "Yes, of course." | exact, exact |
| "The boats are home, and the harbour is quiet." | exact, exact |
| A story of 270 characters, in two pieces | exact; one word missing at the end of a sentence |

The two speakers are now the same people every time. Text without a tag is said by `[S1]`. A long text is said in pieces of up to 240 characters, so it no longer stops at 36 s. A piece that does not
end in a sensible time is drawn again, three times at most. The price is about 12 s for each piece, in which the model reads the stored conversation: 2 s of speech take about 22 s.

## Dia 1.6B: the design notes (kept)

- Config (`nari-labs/Dia-1.6B-0626/config.json`): encoder 12 layers, hidden 1024, 16 heads, head dim 128, MLP 4096, byte vocab 256.
  Decoder 18 layers, hidden 2048, 16 query heads with 4 KV heads (GQA), head dim 128, MLP 8192, 9 audio channels, vocab 1028,
  cross-attention over the encoder (hidden 1024). Delay pattern `[0, 8, 9, 10, 11, 12, 13, 14, 15]`. BOS 1026, EOS 1024, PAD 1025.
- The audio codec is DAC 44 kHz with 9 codebooks, as Parler uses. `Parler/DacDecoder.cs` already implements that decoder.
- Scope chosen for this port (my choice; the owner did not specify): text with dialogue tags (`[S1]`, `[S2]`), no reference
  audio, the reference's default sampling. Voice-prompt conditioning is left for later.
