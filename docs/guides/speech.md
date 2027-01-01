# Guide: speech, both ways

**You get:** text to speech (a `.wav` file) and speech to text (a transcript, with timestamps or
subtitles).

## Text to speech

```bash
stingray tts -e piper -m models/en_US-lessac-medium.onnx -t "Hello world" -o speech.wav
stingray tts -e kokoro -m models/_models/kokoro-82m-q8_0.gguf -v af_heart --voices-dir models/_models -t "Hello world" -o speech.wav
```

`-e` picks the engine. The available ones are `kokoro` (default), `piper`, `f5tts`, `chatterbox`,
`melo`, `cosyvoice`, `parler`, `qwentts`, `fishspeech`, `orpheus`, `mms`, `xtts`, `omnivoice`, `bark`,
`dia`, `kyutai`, `voxcpm2`, `neutts`, `moss`, `higgs`, `vibevoice`, `zonos`, `supertonic`, `kitten`, `neutts-mini`,
`kale` and `maya1`.

| Pick | When | Speed on the reference CPU (shorter is faster) |
|---|---|---|
| **Piper** | You want it fast and light | Faster than real time (about 0.4x of the audio length) |
| **Kokoro** | Good quality, many voices | About 0.3x |
| **MOSS-TTS-Nano** | Small (193 MB) and fast, and it can **clone a voice** from a short sample | About 0.2x; more when it copies a sample |
| **Supertonic 3** | The quickest at 44.1 kHz: ten ready voices (`-v F1` to `F5`, `M1` to `M5`) from one file of 0.45 GB | About 0.1x |
| **ZONOS3 Mini** | Natural speech at 44.1 kHz with ten English voices (`-v willow`), a voice it makes up (`-v random`), or a **clone of a voice** from a clip, no transcript needed | About 0.2x |
| **Kitten TTS Mini** | Eight small English voices (`-v Luna`) from one file, no voice copying | About 0.2x |
| **NeuTTS Mini 1** | Small, and it can **clone a voice** from a clip and its text; two English speakers of its own (`-v oscar`) | About 0.2x |
| **Kale TTS 1 Base** | Ten English voices with character (`-v magnus`, a film-trailer narrator), on Kokoro's network | About 0.2x |
| **NeuTTS 2E** | Nine English speakers with moods (`-v "paul happy"`) | About 0.8x |
| **Chatterbox** (the original) | **Clone a voice** from about ten seconds, no transcript needed. English, and 22 other languages with `--language de` and the like | About 2x for a few sentences, 3x for a short one |
| **Chatterbox-Turbo** | More expressive, English, its own voice | About 1x |
| **VoxCPM2** | Describe the voice in words, or **clone a voice** from a short sample; 30 languages | About 1.9x, or 2 to 2.5x when it copies a sample |
| **VoxCPM 1** (`-e voxcpm` with its file) | A smaller and faster VoxCPM, 16 kHz; **clones a voice** from a short sample and its exact words | About 0.9x |
| **Higgs Audio v3** | **Moods, whispering, shouting, laughter and pauses** by tags, and it can clone a voice | About 3.3x |
| **VibeVoice** (1.5B or 7B) | A **conversation of up to four people** in one recording, with six built-in voices (`-v michael`), and it can clone each voice | About 2x (1.5B) or 6x (7B) |
| **Dia** | Two people talking, with `(laughs)` and the like | About 5x, and 12 s more for each piece |
| **Maya1** | **Describe the voice** (`-v "a calm old man with a British accent"`), English | About 7x |
| **Bark** | Ten English speakers with a natural, chatty manner | About 3x |
| **Parler-TTS** | Describe the voice in words | About 7x |
| **Fish Speech S2 Pro** | Highest quality here | About 11x |
| **F5-TTS** | **Clone a voice** from a short sample | About 4.5x, or 2x with `--nfe 7` |
| **XTTS-v2** | **Clone a voice** from a short sample | About 0.6x |

"About 2x" means generating 1 second of audio takes about 2 seconds. A GPU (`-g`/`--backend`)
changes this; measured rows are in [RUNNING.md](../RUNNING.md).

Useful options: `-v` voice, `-s` speed multiplier, `--seed` for repeatable output on the engines
that sample, and for F5-TTS voice cloning `--ref-audio clip.wav --ref-text "what the clip says"`. Copy a steady
clip of 5 to 10 seconds: the voice wavers when the clip does.
`stingray tts --help` has the full list.

### A conversation

VibeVoice takes up to four people, each on a line of their own:

```bash
stingray tts -e vibevoice -m models/_models/vibevoice-1.5b-q8_0.gguf -o talk.wav -t "Speaker 1: Did you see the boats go out?
Speaker 2: I did. I counted seven of them."
```

Dia takes two, marked in the text: `[S1] Did you see the boats go out? [S2] I did. (laughs)`.

### Moods, whispering and laughter

**Higgs Audio v3** (`-e higgs`) takes a manner with `-v`, for the whole text:

```bash
stingray tts -e higgs -m models/_models/higgs-audio-v3-tts-4b-q8_0.gguf -v whispering -t "Come closer, I have a secret." -o secret.wav
```

| What | Names |
|---|---|
| Feelings | `affection` `amusement` `anger` `arousal` `awe` `bitterness` `confusion` `contemplation` `contentment` `determination` `disgust` `elation` `enthusiasm` `fear` `helplessness` `longing` `pride` `relief` `sadness` `shame` `surprise` |
| Ways to speak | `whispering` `shouting` `singing` |
| Speed and pitch | `speed_very_slow` `speed_slow` `speed_fast` `speed_very_fast` `pitch_low` `pitch_high` `expressive_low` `expressive_high` |

Tags in the text do the same for one sentence, and put a pause or a sound where you want it:

```
<|emotion:elation|>Welcome aboard! <|style:whispering|>Come closer.
Hello there <|prosody:pause|> and welcome to the show.
<|sfx:laughter|>Haha, so glad you could make it!
```

A manner or a feeling goes at the start of its sentence; `<|prosody:pause|>` and `<|prosody:long_pause|>` go where the pause is. The sounds are `cough` `laughter` `crying` `screaming`
`burping` `humming` `sigh` `sniff` `sneeze`, each followed at once by how it is written: `<|sfx:cough|>Ahem`.

## Speech to text

```bash
stingray stt -m base --model-file models/ggml-base.bin -i speech.wav
stingray stt -m base --model-file models/ggml-base.bin -i speech.wav -t translate   # to English
stingray stt -m parakeet --model-file models/parakeet-ctc-0.6b-q4_k.gguf -i speech.wav
stingray setup cohere-transcribe-2-nano        # once, 0.9 GB
stingray transcribe speech.wav -m cohere-transcribe-2-nano -l en
stingray transcribe speech.wav -m phonon-2 --words "Zyphra, Siobhan"   # after: stingray setup phonon-2
```

Which one makes the fewest mistakes, and how long each takes: the [transcription leaderboard](../4-performance/audio/transcription-leaderboard.md).

`-m` picks the model: Whisper `tiny` (default), `base`, `small`, `medium`, `large-v3`, `turbo`;
or `parakeet`, `phonon-2`, `conformer-ctc`, `cohere`, `vibevoice`, `vibevoice-bitnet`, `voxtral`, `sensevoice`, `paraformer`, `citrinet`.

| Pick | When | Speed on the reference CPU |
|---|---|---|
| **Parakeet** | Fast transcription: English (v2), 25 European languages (v3) | About 11x faster than real time |
| **Phonon-2** | English, with **names and terms you expect** (`--words "Zyphra, Siobhan"`) | About 13x faster than real time |
| **SenseVoice / Paraformer** | Chinese and multilingual, very fast | About 18x and 60x faster than real time |
| **Cohere Transcribe 2 Nano** | Fewer wrong words than Parakeet v3 and Whisper base in our checks; 14 languages, a time for every word | About 20x faster than real time |
| **VibeVoice ASR Streaming** | The words with **who says them**, without a second model; capitals and names as in print | 1.6 to 1.8x faster than real time, 6.9 GB |
| **Whisper base / small** | General use, 100 languages | About 33x and 11x faster than real time |
| **Whisper medium / large-v3** | Best Whisper accuracy | About 4x and 1.5x faster than real time |

Options: `-l` language code, `-t translate` (to English), `--no-timestamps`, `--vad` (Silero voice
detection to skip silence), `-o file` to save the transcript or subtitles.

Parakeet reads a recording of up to 30 seconds whole. A longer one is cut at quiet places into pieces of at most 30 seconds, so
memory stays about the same however long it is; the word times are those of the whole recording.
Phonon-2, SenseVoice and Paraformer do the same, and Cohere Transcribe with pieces of at most 35 seconds.

**Names and terms:** `--words "Zyphra, Siobhan, merganser"` tells Phonon-2 and Parakeet TDT what to expect (on the server: `hotwords`), up to 25. It decides close
calls only: in our check of six misheard names it put two right, and nothing else got worse.

**Cohere Transcribe 2 Nano** writes 14 languages (Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean,
Polish, Portuguese, Spanish, Vietnamese), times every word, and does not translate. Without `-l` it finds the language itself but does
not say which; its makers advise naming the language for clips under 4 seconds. On the server: `model=cohere-transcribe-2-nano`.

**VibeVoice ASR** comes in three files, and the file decides what you get. The **streaming** model (`-m vibevoice`, 1.5B) writes while it listens, every 2.9 s, and marks each speaker with a
letter. The **7B** (`-m vibevoice --model-file vibevoice-asr-q8_0.gguf`) hears up to 20 minutes first and gives each sentence its start and end, slower than real time here. **BitNet**
(`-m vibevoice-bitnet`) is the smallest and gives the words alone. Names and terms to expect: `--words "Zyphra, Siobhan"`.

**Audio format:** the input is a 16 kHz WAV. Convert other formats first (for example with ffmpeg).

### Who said it

With Nemotron 3 Diarization (`nemotron-3-diarization-bf16.gguf`, 0.2 GB, from
[audio-cpp/Nemotron-3-Diarization-GGUF](https://huggingface.co/audio-cpp/Nemotron-3-Diarization-GGUF)) a transcript
names up to eight speakers, A for the one who spoke first. It works with every recogniser that gives
times; Parakeet, which times each word, is the best partner.

```powershell
stingray stt -m parakeet --model-file parakeet-tdt-0.6b-v3-q4_k.gguf -i meeting.wav --speakers --speakers-model nemotron-3-diarization-bf16.gguf
stingray diarize meeting.wav -m nemotron-3-diarization-bf16.gguf -o meeting.rttm   # only who speaks when
```

```
[00:00.31 --> 00:06.31] A: There was a flood in the spring, and the lower road was closed for a week.
[00:06.39 --> 00:10.71] B: The last time we asked for a rough figure, it took them four months.
```

On the server, set `STINGRAY_STT_SPEAKERS` to the file and send `speakers=true` with a request to
`/v1/audio/transcriptions`: each segment of the `json` and `verbose_json` answers then has a `speaker`.

## Close the loop

Generate with Piper, then transcribe with Whisper. They agree word for word on the test clip, which
is a quick way to check your setup works end to end.

## From C#

The [README](../../README.md) has both calls (`PiperPipeline`, `WhisperPipeline`) as short, tested snippets.
For a complete, runnable console application performing roundtrip speech synthesis and transcription, see the [Speech sample (`samples/OpenTail.Stingray.Sample.Speech`)](../../samples/OpenTail.Stingray.Sample.Speech).

## Not wired to a command yet

Some audio models are library-only: PersonaPlex (duplex speech), RVC (voice conversion) and the
music and sound models. [WHAT-YOU-CAN-DO.md](../WHAT-YOU-CAN-DO.md) lists which.
