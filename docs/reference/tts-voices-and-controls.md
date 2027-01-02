# Text to speech: voices, cloning and steering (checked 2026-12-18)

Where each speech engine stands, what it can be told to do, and what is still missing. Everything marked **verified** was
transcribed back by Whisper (`whisper-base`, the project's own speech recognition) from a file this build produced on
2026-12-18, against the sentence "Hello there, this is a short test of speech synthesis." Whisper-base is small, so a
word error may be its mistake and not the speech's. **Unverified** means the code exists but no run here produced usable speech.

## Using it

Server: `POST /v1/audio/speech` picks the engine with `model` (an engine name such as `f5tts`, or a catalog id). `GET
/v1/audio/engines` lists every engine with what it takes and whether its checkpoint is configured. An engine loads from
`STINGRAY_TTS_<ENGINE>` (the checkpoint path) and `STINGRAY_TTS_<ENGINE>_AUX` (an optional companion, such as a vocab or
tokenizer file). Kokoro loads its installed model from the model home instead. On the server, a control an engine does not
use is refused with a 400 that names it. The CLI passes its controls on, and an engine may ignore one it does not use.

CLI: `stingray tts -e <engine> -m <checkpoint> -t "text" -o out.wav`, with `-v` (voice), `-s` (speed), `--seed`, `--ref-audio`
and `--ref-text` (cloning), and `--tokenizer` (Parler, FishSpeech, and Dia's DAC codec file).

## Engines

| Engine | Checkpoint here | Status | Voices | Steering | Cloning |
|---|---|---|---|---|---|
| Kokoro-82M | yes (model home) | **verified**, exact, via CLI and server | `af_heart` (installed pack). Other packs need `kokoro-voice-<name>.gguf` beside the model | speed | no |
| Phonon 31M | `phonon-31m-en/model.q8.gguf` (65 MB) with `config.json`, `tokenizer.json` and `default-voice.safetensors` beside it | **verified** (2026-12-28): four texts and all 42 voices word for word (whisper medium). English | `default`, and every `voices/NAME.safetensors` beside the model, by NAME in any case. The makers publish 42 English ones in `gradium/phonon-voices` (15 American, 15 British, 12 characters; Apache 2.0), as files named by an ID: save each as `voices/Zoey.safetensors` and so on | speed, seed (not exact), temperature, duration delta, guidance, chunk size, EOS, flow steps, frame limits, sampling and normalization. [Controls](../guides/phonon-controls.md) | no |
| F5-TTS | `f5tts_base.safetensors` | **verified**, exact, cloned from a reference clip (server and CLI) | none: the reference clip is the voice | speed, seed, and in the CLI the number of steps (`--nfe`, 16 by default; 7 is over twice as fast and further from the 32-step sound) | **yes**: a reference clip and its exact transcript. A steady clip of 5 to 10 seconds is best: a voice copied from a short, wavering clip wavers too. More than 19 seconds of speech is refused |
| VoxCPM2 | `voxcpm2-q8_0.gguf` (3.0 GB, one file) | **verified** (2026-12-26): 12 of 12 sentences exact in English, German and French; the other 27 languages are not tried | none: describe it (`instructions`, the CLI's `-v`: "an old man, deep slow voice"), or the model picks one | the description, seed, and in the CLI the number of steps (`--nfe`, 10 by default) | **yes**: a reference clip; its transcript is optional and brings the copy closer, say its makers. Time about 3 times the length of the speech, 7 GB of memory. [Results](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md) |
| VoxCPM 1 | `voxcpm-0.5b-q8_0-audiovae-f16.gguf` (0.85 GB, one file), with the engine `voxcpm2` or `voxcpm` | **verified** (2027-01-01), English: 8 of 9 clips exact | none: the model picks one, the seed changes it | seed, and in the CLI the number of steps (`--nfe`, 10 by default); no description | **yes**, only with the clip's exact words (`--ref-text`) |
| NeuTTS 2E | `neutts-2e-orig.gguf` | **verified** (2026-12-26): a story of seven sentences exact, 8 of 9 speakers exact on one sentence. English | emily (default), paul, sophie, steven, dave, greta, jo, juliette, mateo | a mood: neutral, angry, disgusted, fearful, happy, sad, surprised (`-v "paul happy"`, or `instructions`); seed | no. About 0.8 times the length of the speech, 2.7 GB of memory. [Results](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md#neutts-2e-2026-12-26) |
| MOSS-TTS-Nano | `moss-tts-nano-100m-q8_0.gguf` (193 MB) | **verified** (2026-12-26): 5 of 5 seeds exact, a story with one word different; French exact, German one word wrong | none: the seed picks one | seed | **yes**: a reference clip, no transcript needed. About 0.2 times the length of the speech, 0.7 GB of memory; 0.25 and 0.8 GB when it copies a clip (2027-01-01). [Results](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md#moss-tts-nano-2026-12-26) |
| Higgs Audio v3 4B | `higgs-audio-v3-tts-4b-q8_0.gguf` (one file) | **verified** (2026-12-26): a story of 26 s, a text with whispering, joy, laughter, a pause and shouting, and a copied voice all word for word | none: the seed picks one | a manner (`-v whispering`, or `instructions`): 21 feelings, whispering, shouting, singing, speed and pitch; tags in the text for one sentence, pauses, laughter and other sounds ([list](../guides/speech.md#moods-whispering-and-laughter)); seed | **yes**: a reference clip, its transcript optional. About 3.3 times the length of the speech, 5.6 GB of memory. [Results](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md#higgs-audio-v3-tts-4b-2026-12-26) |
| Supertonic 3 | `supertonic-3-orig.gguf` (454 MB, audio.cpp's packed file, with the ten voices in it) | **verified** (2027-01-01): 21 of 24 clips exact, 3 of 1,146 words different. English | F1 (default) to F5, M1 to M5 | seed, speed (`--speed`), steps (`--nfe`, default 8), `language`: 31 languages, only English checked | no: the makers publish the ten voices, not the part that reads a clip. About 0.1 times the length of the speech, 0.5 GB of memory |
| Kitten TTS Mini 0.8 | `kitten-tts-mini-0.8-orig.gguf` (audio.cpp's packed file, with the eight voices in it) | **verified** (2027-01-01): 24 of 24 clips exact, every voice. English | Leo (default), Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki | speed (`--speed`). The sound is the same every time | no. About 0.2 times the length of the speech, 0.9 GB of memory |
| NeuTTS Mini 1 | `neutts-mini-1-q8_0.gguf` (audio.cpp's packed file, with the speakers and the encoder for copying in it) | **verified** (2027-01-01): 9 of 9 English clips exact, a story by both speakers exact, three copied voices exact. English; German, French, Spanish, Italian and Portuguese not checked | English: amelia (default), oscar. German: jonas, lena, felix. French: camille, chloe, louis. Spanish: lucia, carmen, diego. Italian: giulia, marco. Portuguese: rafael, beatriz | `--seed`, `--language`. No speed | yes, from up to 20 s and its exact text. About 0.2 times the length of the speech, 0.6 GB of memory |
| Kale TTS 1 Base | `kale-tts-1-base.pth`, with the makers' `voices` folder beside it | **verified** (2027-01-01): 29 of 30 clips exact, every voice. English; amy and jack are British voices, but our words are read the American way | kenzie (default), simone, amy, frankie, darlene, owen, toby, jack, earl, magnus | speed (`--speed`). The sound is the same every time | no. About 0.2 times the length of the speech, 0.8 GB of memory |
| Maya1 3B | `maya1-q4_k_m.gguf` with `snac-24khz.gguf` beside it | **verified** (2027-01-01): 4 of 4 clips exact. English | none: `-v` is a description of the voice, as in the makers' examples; without one their own example speaks | seed. Emotion tags such as `<laugh>` are the makers' claim, not checked here | no. About 7 times the length of the speech, 2.6 GB of memory |
| ZONOS3 Mini | folder `zonos3-mini/gguf` with `backbone-ptq.gguf`, `zac-keep2.gguf`, for copying a voice `spk-encoder.gguf`, and the folder `voices` (1.2 GB, from `Zyphra/ZONOS3-Mini`) | **verified** (2027-01-01): 7 of 9 clips exact; six texts of 605 letters with 11 of 708 words different, the two that copy a voice exact. English | Savannah (default), Cillian, Imogen, Jett, Morgana, Rupert, Sakura, Thaddeus, Willow, Wyatt, and those of other languages in the folder; `random` lets the model make one up | seed; `language` other than English leaves numbers as they are | **yes**: a reference clip, no transcript needed (a transcript is not read). About 0.2 times the length of the speech, 1.3 GB of memory |
| VibeVoice 1.5B and 7B | `vibevoice-1.5b-q8_0.gguf` (3.2 GB) or `vibevoice-7b-q8_0.gguf` (10.6 GB), one file | **verified** (2026-12-26): a talk of 28 s between two people, three short texts and a copied voice all word for word; the 7B says short lines word for word (2026-12-27). English and Chinese (Chinese not tried) | six built in (2026-12-27): heart, michael, bella, george, emma, puck. `voice` picks the first speaker's, the others take the next ones; `random` lets the model make them up, often with noise. Up to four in one recording: `Speaker 1: …` and `Speaker 2: …` on lines of their own | seed, and in the CLI the number of steps (`--nfe`, 10 by default) | **yes**: a clip for each speaker, separated by `;`, no transcript needed. About 2.6 times the length of the speech for the 1.5B and 7 times for the 7B (2026-12-27, ten steps). [Results](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md#vibevoice-15b-2026-12-26), [the 7B and the built-in voices](../3-product-and-runtime/2026-12-27-voices-by-ear-repair-plan.md#1-vibevoice-2026-12-27) |
| OmniVoice (k2-fsa) | folder `omnivoice/` (3.2 GB) | **verified**, exact: via the CLI (no instruction) and via the server (with an instruction) | none | `instructions` (the style caption; the CLI sends `-v` as it), seed. The length is estimated from the text, so speed scales it | not wired yet |
| Bark (suno/bark-small) | folder with `pytorch_model.bin` and `vocab.txt` (1.7 GB). For a voice without a metallic buzz also `vocos-encodec-24khz/pytorch_model.bin` in that folder, from [charactr/vocos-encodec-24khz](https://huggingface.co/charactr/vocos-encodec-24khz) (MIT, 40 MB; [what it changes](../3-product-and-runtime/2026-12-27-voices-by-ear-repair-plan.md#3-bark-small-2026-12-27)) | **verified** (2026-12-26): one line exact with nine of the ten English speakers, one word wrong with the tenth (`en_speaker_5`) | suno's speakers, `en_speaker_0` (default) to `en_speaker_9`: the `speaker_embeddings` folder of [suno/bark-small](https://huggingface.co/suno/bark-small/tree/main/speaker_embeddings) beside the checkpoint. `random` lets the model make one up, often a noisy one, and so does a missing folder; another name is refused | seed only | no. A text over 200 characters is said in pieces by the same speaker. About 4.8 times the length of the speech. [Results](../3-product-and-runtime/2026-12-18-bark-tts-plan.md#speakers-by-default-2026-12-26) |
| Dia 1.6B (nari-labs, 0626) | folder `dia-1.6b-0626` (two safetensors shards, 6.4 GB on disk) and the companion DAC codec `parler-tts-mini-v1.safetensors` (`--tokenizer`, `STINGRAY_TTS_DIA_AUX`) | **verified** (2026-12-26): 8 of 8 short lines exact, a story twice with one word missing. English | two built-in speakers, `[S1]` (a woman) and `[S2]` (a man) in the text, new and steadier on 2026-12-27 ([what changed](../3-product-and-runtime/2026-12-27-voices-by-ear-repair-plan.md#4-dia-2026-12-27)); text without tags is said by the first | seed; sounds such as `(laughs)` in the text; speed must be 1.0. Lines that it hurries are made up to 12% slower at the same pitch | no. About 5 times the length of the speech and 12 s more for each piece of up to 240 characters. [Results](tts-uncovered-candidates.md#short-lines-and-droning-fixed-2026-12-26) |
| Kyutai TTS 1.6B (en, fr) | folder `kyutai-tts-1.6b-en_fr` (3.9 GB) with voice files under `voices/` | **verified**, exact, on four clips (three English, one French), via the CLI | `voice` = the path of a voice in huggingface.co/kyutai/tts-voices, with or without `.wav` (for example `alba-mackenna/casual`); the file for this checkpoint ends in `.1e68beda@240.safetensors` and is kept at the same path under `voices/`. The first installed voice by default; a name that is not installed is refused | seed; `<break time="1s"/>` in the text makes a pause | no |
| Chatterbox, the original | folder `chatterbox-multilingual` (3.2 GB, the maker's files) | **verified** (2027-01-01): three English clips that copy a voice word for word; 23 languages with one sentence each, weak in Finnish, Danish, Hebrew and Arabic | `resemble_default` | `--language` (`language` on the server; English when left out), seed. A copied voice keeps the accent of its clip in other languages | **yes**: a clip of about ten seconds, no transcript needed |
| Chatterbox-Turbo | `chatterbox-turbo-t3-q4_k.gguf` | **verified**, exact (preset voice); 20 everyday sentences word for word (2027-01-01) | `resemble_default` | seed; sounds in the text: `[laugh]` `[chuckle]` `[cough]` `[sigh]` `[gasp]` `[groan]` `[sniff]` `[clear throat]` `[shush]` ([what was checked](#sounds-in-the-text)). No speed and no exaggeration control in the source | not wired in this port |
| Orpheus 3B (0.1 ft) | `orpheus-3b-0.1-ft.Q4_K_M.gguf` | **verified**, with word errors in two runs ("this is" came back as "Mrs.") | `tara` (default). Other names are in third-party docs only | sounds in the text: `<laugh>` `<chuckle>` `<sigh>` `<gasp>` `<yawn>` ([what was checked](#sounds-in-the-text)). Seed | no |
| MeloTTS | `melotts-zh_en.onnx` | **verified** with word errors (two runs) | `EN-US` (default); `EN-BR`, `ZH` per the CLI help; only `EN-US` tried | speed, seed | no |
| Piper | `en_US-lessac-medium.onnx` | verified by ear on 2026-09-03; route answers 503 when unconfigured | the model is the voice | speed, seed | no |
| Parler-TTS mini v1 | `parler-tts-mini-v1-Q8_0.gguf` + tokenizer + the full `parler-tts-mini-v1.safetensors` beside it | **intelligible** (2026-12-23): Whisper medium transcribes a 7 s and a 21 s text word for word. The GGUF holds no table for the words to speak, so that table is read from the full checkpoint; before this fix the sound had nothing to do with the text | the caption (`instructions`, which the CLI sends as `-v` when given) | caption, seed | no |
| CosyVoice 3 | not on this machine | unverified | none | seed | reference clip |
| CosyVoice 2 (`.safetensors`) | present, with its flow, HiFT, tokenizer and the two ONNX helpers | runs in the CLI since 2026-12-26 ([how](../cosyvoice2-cli.md)), about 3 times the length of the speech; checked with a reference clip in English only. The server still refuses it | none | seed | **yes**, in the CLI: a reference clip and its exact transcript |
| FishSpeech S2-Pro | `s2-pro-q8_0.gguf` and its tokenizer folder (`--tokenizer`) | runs (2026-12-27): the sample sentence exact, about 6 times the length of the speech | none | seed | not wired here |
| XTTS-v2 | folder with `model.pth`, `mel_stats.pth` and `vocab.json` (1.9 GB) | **verified** (2027-01-01): of 32 clips that copied the Kokoro sample, Whisper base read 31 back word for word; English only, the route and the CLI do not pass a language on | none | seed | reference clip (required) |
| Qwen3-TTS | not on this machine | unverified | named speakers and voice design not wired | seed | not wired here (the docs describe speaker cloning; not checked here) |
| MMS-TTS | not on this machine | unverified | one voice per language | speed, seed | no |

Present on disk and in the code but **not reachable from the CLI or the server** (no speech adapter yet): PersonaPlex.

## Cloning your own voice

Use F5-TTS, VoxCPM2, Higgs, VibeVoice, MOSS-TTS-Nano, ZONOS3 Mini or the original Chatterbox: record a short, clean clip of your own voice, write down the exact words you said, and send both (all but F5-TTS also take the clip alone; Chatterbox and ZONOS3 read only the clip). The length
limits for the clip are not checked here. Only clone a voice you own or have permission to use.

```bash
# CLI
stingray tts -e f5tts -m F:\_models\tts\f5tts_base.safetensors --ref-audio my-voice.wav --ref-text "the exact words I said" -t "Text to say" -o out.wav
```

```bash
# Server (STINGRAY_TTS_F5TTS set to the checkpoint; STINGRAY_TTS_F5TTS_AUX optional, the vocab file); reference_audio is base64 WAV
curl -s http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d "{\"model\":\"f5tts\",\"input\":\"Text to say\",\"reference_audio\":\"$(base64 -w0 my-voice.wav)\",\"reference_text\":\"the exact words I said\"}" -o out.wav
```

The reference clip is also not kept: the server writes it to a temporary file for the one request and deletes it afterwards.

## Popular models we do not cover

Popularity comes from secondary aggregator pages with mixed dates, so treat these figures as rough. Each row is checked against
this repository's source: "no code" means no mention in `src/`.

| Model | Why it matters | In the code? | Sources |
|---|---|---|---|
| Voxtral-4B-TTS (Mistral, March 2026) | a new open TTS from a major lab; the repo has Voxtral Realtime (speech recognition) only | no code | [mistralai/Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) (listed by an aggregator) |
| Sesame CSM-1B | among the most downloaded TTS repositories (about 249k in one snapshot); gated, so it needs a Hugging Face login | no code | [sesame/csm-1b](https://huggingface.co/sesame/csm-1b) |
| IndexTTS2 | emotion and speaker identity controlled separately; a 2025 release, AAAI 2026 | no code (old plans only) | [arXiv 2506.21619](https://arxiv.org/html/2506.21619v1) |
| Spark-TTS, OuteTTS, LLaSA, MaskGCT, Bark | named as open TTS families in the 2026-12-18 searches; their popularity is not checked | no code | searched 2026-12-18; no source fetched |

Covered in code but not on this machine: Qwen3-TTS CustomVoice (about 2.36M downloads in one snapshot). Its speakers and voice design are not wired.

## What was fixed on 2026-12-18

- The server's `/v1/audio/speech` returned placeholder audio, with a 200, for Piper, MeloTTS, Chatterbox and F5-TTS: those
  pipelines were built with no weights, and Whisper heard crickets or `[BLANK_AUDIO]`. Each engine now loads from its configured
  checkpoint, and returns a 503 naming the variable when none is set. Confirmed live before and after.
- An unknown `model` was matched by substring and sent to Kokoro. It is now a 400 that lists the served names.
- The CLI's default Kokoro looked for its voice in a relative folder, found none, and spoke garbled audio. It now uses the model
  folder. Confirmed by transcription.
- Parler's CLI voice was ignored: its non-streamed path always used its default caption. The caption now goes through
  `instructions`.
- The CLI's `-v` defaulted to `af_heart`, so Parler was captioned with that name whenever `-v` was left out. `-v` is now
  sent only when given, and it is the caption for Parler and OmniVoice.
- CosyVoice 2 returned fixed-length placeholder audio. It was refused with the reason; since 2026-12-26 the CLI runs it, the server does not.
- OmniVoice was in the code but reachable from no entry point. It is now a speech engine (CLI and server).
- The CLI's `--tokenizer` option supplies Parler's and FishSpeech's companion file.

## Sounds in the text

Checked on 2027-01-01 with "That is really funny. (sound) Well, let us go home now.": a recogniser's text shows whether the name of the sound was read aloud, and the length whether something
was added. SenseVoice, which names sounds, was asked too. Nobody has listened to the clips yet.

| Voice | Result |
|---|---|
| Chatterbox-Turbo | None of the nine is read aloud and each adds 0.2 to 1.7 s. SenseVoice hears the cleared throat as a cough and a breath at the laugh. Until that day eight of the nine were **read aloud** ("Well, sigh."): the file does not say that they are whole tokens. Its ten manners at the beginning of the text (`[whispering]`, `[angry]`, `[happy]`, `[sarcastic]`, `[dramatic]`, `[narration]`, `[fear]`, `[surprised]`, `[crying]`, `[advertisement]`) are not read aloud either; whether the voice changes was not judged |
| Orpheus | None of the five is read aloud; there are 1.0 to 1.9 s between the sentences, with sound in them. SenseVoice hears the sigh and the gasp as a breath |
| Supertonic 3 | **Not usable**, two voices and two seeds: `<breath>` is read aloud, `<sigh>` comes out as half a syllable, `<laugh>` adds 0.2 s. The makers name all three. Not looked into |

## Open

- Chatterbox: its exaggeration and cfg controls have no option yet; both run with the maker's defaults. Turbo cannot copy a voice here.
- OmniVoice: the length estimate is a text-length rule, not the reference's duration rule; voice cloning from a clip is not wired.
- PersonaPlex needs a speech adapter to reach the server.
