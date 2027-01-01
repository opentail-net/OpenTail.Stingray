# Audio proof samples: speech, music and sound effects

Real, weight-driven audio from OpenTail Stingray's native C# engines (no Python, no cloud). Regenerated **2026-10-10**, unless a row has a date of its own, on a Ryzen 5700G with integrated graphics (no discrete GPU), one model at a time. Click a link to play the file. Times are wall-clock, with load scope stated where known. Hardware differences affect them.

## Music (text to music)

| Engine | Prompt | Length | Time | Sample |
|---|---|---|---|---|
| **ACE-Step 1.5 Turbo** (Vulkan DiT) | "An upbeat electronic synthwave track with retro bass and energetic drums" (seed 1234) | ~2.7s | 12.6s | [music-acestep15-turbo-synthwave.wav](music-acestep15-turbo-synthwave.wav) |
| **ACE-Step 1.5 Turbo** (CLI, CPU) | "soft acoustic folk, gentle nylon guitar, restrained percussion" (seed 42) | 2s | 27.5s including load | [music-acestep15-cli-cpu-instrumental.wav](music-acestep15-cli-cpu-instrumental.wav) |
| **ACE-Step 1.5 Turbo** (CLI, CPU, lyrics) | "gentle piano pop, soft lead vocal"; short verse and chorus (seed 43) | 2s | 31.8s including load | [music-acestep15-cli-cpu-lyrics.wav](music-acestep15-cli-cpu-lyrics.wav) |
| **Stable Audio 3 Small (music, base)** | "A smooth lo-fi jazz beat with soft electric piano and mellow vinyl crackle" (16 steps, seed 42) | 4s, 44.1kHz stereo | see note | [music-stableaudio3-small-lofi.wav](music-stableaudio3-small-lofi.wav) |
| **Stable Audio 3 Small (music, post-trained F16 GGUF)** | Same prompt (16 steps, CFG 6, seed 42; Stingray CLI) | 4s, 44.1kHz stereo | not recorded | [music-stableaudio3-small-posttrained-16step-cfg6-seed42.wav](music-stableaudio3-small-posttrained-16step-cfg6-seed42.wav) |
| **Stable Audio 3 Small (music, post-trained F16 GGUF)** | Same prompt (8 steps, CFG 1, seed 42; Stingray CLI, 2026-12-27) | 4s, 44.1kHz stereo | ~61s CPU including model load | [music-stableaudio3-small-posttrained-8step-cfg1-seed42.wav](music-stableaudio3-small-posttrained-8step-cfg1-seed42.wav) |
| **Stable Audio 3 Medium** | "A cinematic orchestral crescendo with sweeping strings and timpani" (12 steps, seed 42) | 4s, 44.1kHz stereo | see note | [music-stableaudio3-medium-orchestral.wav](music-stableaudio3-medium-orchestral.wav) |
| **MiniMax-Music3** (with vocals) | "Intimate acoustic folk, male vocal, fingerpicked guitar", lyrics "[Verse] Walking through the morning rain" (200 frames, seed 42) | 8s, 44.1kHz stereo | 564s (CPU) | [music-minimax-music3-folk-verse.wav](music-minimax-music3-folk-verse.wav) |
| **[YuE2 3B](../models/yue2.md)** (a song with singing; the first 45 s of 1:47) | "City Pop, upbeat, danceable, groovy bass, electric guitar, synth, energetic, joyful, bright female lead vocal", our own lyrics "The harbour wakes in silver light ..." (32 steps, seed 7, 2026-12-25) | 45s, 48kHz stereo | about 18 minutes for the whole song | [music-yue2-harbour-song.mp3](music-yue2-harbour-song.mp3) |
| **[ACE-Music V1 Flash](../models/ace-music.md)** (a song with singing) | The same style, lyrics and seed (15 steps, 2026-12-26) | 30s, 48kHz stereo | about 6 minutes, with other work on the PC | [music-ace-music-harbour-song.mp3](music-ace-music-harbour-song.mp3) |
| **MusicGen Small** | "upbeat acoustic guitar melody, happy" (seed 42) | 5s, 32kHz | see note | [music-musicgen-small.wav](music-musicgen-small.wav) |

Note: the original Stable Audio 3 Small sample above uses the pre-trained `-base` checkpoint. Both post-trained samples use `F:\_models\audio\sa3-posttrained\stable-audio-3-small-music-f16.gguf` with the T5Gemma encoder in `F:\_models\diffusion\stable-audio-3-t5gemma`, the same 4-second prompt, and seed 42. The 8-step run used CPU and CFG 1. Its ~61s wall time includes model loading. The 16-step run used CFG 6, the former CLI default. The current C# path uses its Euler schedule, so neither reproduces the `audiocpp_cli` pingpong sampler recipe exactly. These paired settings are available for listening and are not a subjective quality verdict.

## Sound effects (text to sound)

| Engine | Prompt | Length | Sample |
|---|---|---|---|
| **Stable Audio 3 Small (SFX)** | "a glass bottle shattering on a hard floor" (3s) | 3s, 44.1kHz stereo (47.7s run) | [sfx-stableaudio3-small-glass-shatter.wav](sfx-stableaudio3-small-glass-shatter.wav) |
| **AudioGen Medium** | "heavy rain falling on a metal roof" (seed 42) | 5s, 16kHz | [sfx-audiogen-medium-rain-on-metal-roof.wav](sfx-audiogen-medium-rain-on-metal-roof.wav) |
| **AudioGen Medium** | "a dog barking twice" (seed 7) | 5s, 16kHz | [sfx-audiogen-medium-dog-barking-twice.wav](sfx-audiogen-medium-dog-barking-twice.wav) |

(MusicGen and AudioGen were made anew on 2027-01-01 with their decoders in 8 bits: about 1.3 s and 2.9 s of work per second of sound on a quiet computer, [measured](../4-performance/audio/2027-01-01-voices-ours-and-cpp.md#musicgen).)

## Speech (text to speech)

Every clip but the last says **"Hello from {model} on OpenTail Stingray."**. Times are for this iGPU-only machine; RTF is generation time divided by audio length, so under 1x is faster than real time.

| Engine | Audio | Time (RTF) |
|---|---|---|
| Chatterbox, the original (2027-01-01, built-in voice, seed 1) | [chatterbox-original-sample.wav](chatterbox-original-sample.wav) | 2.60s in 8.7s (3.4x; about 2x for longer texts) |
| Supertonic 3 (2027-01-01, F1, seed 1) | [tts-supertonic-3.mp3](tts-supertonic-3.mp3) | 7.86s in 0.6s (0.08x) |
| Kitten TTS Mini 0.8 (2027-01-01, Leo) | [tts-kitten-mini.mp3](tts-kitten-mini.mp3) | 3.37s in 0.7s (0.20x) |
| NeuTTS Mini 1 (2027-01-01, amelia) | [tts-neutts-mini.mp3](tts-neutts-mini.mp3) | 3.64s in 0.7s (0.18x) |
| Kale TTS 1 Base (2027-01-01, simone) | [tts-kale-base.mp3](tts-kale-base.mp3) | 5.72s in 1.6s (0.27x) |
| Maya1 (2027-01-01, the makers' own example of a description, seed 1) | [tts-maya1.mp3](tts-maya1.mp3) | 2.39s in 17.2s (7.2x) |
| ZONOS3 Mini (2027-01-01, Savannah, seed 1) | [tts-zonos3-mini.mp3](tts-zonos3-mini.mp3) | 5.93s in 1.1s (0.18x) |
| Chatterbox-Turbo (2027-01-01, seed 1) | [chatterbox-sample.wav](chatterbox-sample.wav) | 3.12s in 3.3s (1.05x) |
| Piper VITS (Lessac) | [piper-lessac-sample.wav](piper-lessac-sample.wav) | 2.39s in 1.2s (0.49x) |
| MMS-TTS | [mms-eng-sample.wav](mms-eng-sample.wav), [tts-mms.wav](tts-mms.wav) | 3.65s in 2.1s (0.58x) |
| Kokoro 82M (`af_heart`) | [kokoro-af_heart-sample.wav](kokoro-af_heart-sample.wav) | 2.77s in 2.6s (0.95x, model load included) |
| MeloTTS (zh/en) | [melotts-zh_en-sample.wav](melotts-zh_en-sample.wav) | 2.91s in 4.9s (1.7x) |
| Qwen3-TTS 0.6B | [tts-qwen3-tts.wav](tts-qwen3-tts.wav) | 3.92s in 11.2s (2.9x) |
| Phonon 31M English (2026-12-30, default voice, seed 42) | [tts-phonon-31m-en.wav](tts-phonon-31m-en.wav) | 2.88s in 0.40s (0.14x) |
| CosyVoice 3 | [tts-cosyvoice3.wav](tts-cosyvoice3.wav) | 4.68s in 20.2s (4.3x) |
| Orpheus 3B + SNAC | [tts-orpheus.wav](tts-orpheus.wav) | 3.24s in 19.7s (6.1x) |
| Parler-TTS Mini (2026-12-27, the last sound is whole) | [tts-parler.wav](tts-parler.wav) | 2.73s in 6.3s (2.3x) |
| Fish Speech S2 Pro (Q8_0; 2026-12-27, as loud as the others) | [tts-fish-speech-s2-pro.wav](tts-fish-speech-s2-pro.wav) | 2.74s in 18.8s (6.9x, PC in use) |
| Bark Small, with the Vocos decoder (2026-12-27) | [tts-bark-small.wav](tts-bark-small.wav) | 2.63s in 22.2s (8.4x, PC in use) |
| Dia 1.6B (2026-12-27) | [tts-dia.wav](tts-dia.wav) | 2.56s in 23.9s (9.3x, PC in use) |
| VibeVoice 7B, voice heart (2026-12-27) | [tts-vibevoice-7b.wav](tts-vibevoice-7b.wav) | 3.35s in 32.5s (9.7x, PC in use) |
| [VoxCPM2](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md) (a story of its own; voice: "a calm middle-aged woman, warm storyteller voice"; 2026-12-26) | [voxcpm2-harbour-story.mp3](voxcpm2-harbour-story.mp3) | 33.28s in 99.3s (3.0x) |
| [VoxCPM 1](../2-coverage/2027-01-01-easiest-audio-cpp-ports-plan.md) (a voice of its own choice, seed 1; 2027-01-01) | [tts-voxcpm1.mp3](tts-voxcpm1.mp3) | 7.36s in 6.3s (0.86x) |
| [NeuTTS 2E](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md) (a story of seven sentences, speaker paul; 2026-12-26) | [neutts-harbour-story.mp3](neutts-harbour-story.mp3) | 28.60s in 19.4s (0.68x) |
| [MOSS-TTS-Nano](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md) (the same story, seed 1; 2026-12-26) | [moss-tts-nano-harbour-story.mp3](moss-tts-nano-harbour-story.mp3) | 34.88s in 21.0s (0.60x) |
| [Higgs Audio v3](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md#higgs-audio-v3-tts-4b-2026-12-26) (whispering, joy, laughter, a pause and shouting in one text, by tags; seed 3; 2026-12-26) | [higgs-whisper-laugh-shout.mp3](higgs-whisper-laugh-shout.mp3) | 13.04s in 40.3s (3.1x, PC in use) |
| [VibeVoice 1.5B](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md#vibevoice-15b-2026-12-26) (a talk between two people, five turns, seed 1; 2026-12-26) | [vibevoice-two-people.mp3](vibevoice-two-people.mp3) | 28.00s in 104.2s (3.7x, PC in use) |

**Speech-to-text check.** Whisper Base transcribes "Hello from" correctly in every clip, but "OpenTail Stingray" is a coined word that it often mis-hears (for example "Open Tail Stingray" or "OpenTale"). Fish Speech comes back as "Hello from Fish Speech on Open Tail Stingray." and Orpheus as "Hello from Orpheus on OpenTalestingRay.". An earlier run with the plain sentence "Hello world, this is a speech synthesis test." gave a word-exact Whisper transcript for Qwen3-TTS, CosyVoice 3, Orpheus, Parler and Fish Speech (MMS dropped one word), and Parakeet CTC 0.6B agreed on the Qwen3-TTS clip. Those earlier clips were replaced by these ones.

The newly added Phonon clip was not transcribed in this run. Regenerate it with
`stingray tts -e phonon -m <checkpoint-directory> -t "Hello from Phonon on OpenTail Stingray." --seed 42 -o tts-phonon-31m-en.wav`.
Phonon's native sampling is not bit-reproducible from the seed alone.

## How to regenerate

### Comparable Qwen3-TTS and Phonon checks

The following local CPU runs used `Hello there. The next train leaves at twelve thirty.`
and seed 42 on 2026-12-30. Generation times are reported by the CLI, not a
controlled benchmark. No listening or transcription verdict is implied.

| Checkpoint / conditioning | Clip | Audio / generation |
| --- | --- | --- |
| Qwen 0.6B Base, text only | [Base](tts-qwen-base-comparison.wav) | 4.00s / 5.35s |
| Qwen 1.7B CustomVoice, Serena | [CustomVoice](tts-qwen-custom-comparison.wav) | 3.92s / 8.63s |
| Qwen 1.7B VoiceDesign, “A calm, warm narrator.” | [VoiceDesign](tts-qwen-design-comparison.wav) | 3.36s / 8.25s |
| Phonon 31M English, default voice | [Phonon](tts-phonon-comparison.wav) | 3.76s / 0.58s |

Use the same text and seed for a short listening comparison; these commands are a
recipe, not a claim of identical audio across engines. Supply the paths to your
own checkpoints. Qwen needs the talker and its adjacent codec GGUF; Phonon needs
the checkpoint directory with its config, tokenizer and default voice. Run one
engine at a time:

```powershell
$text = 'Hello there. The next train leaves at twelve thirty.'
$base = 'C:\models\base-talker.gguf'
$custom = 'C:\models\customvoice-talker.gguf'
$design = 'C:\models\voicedesign-talker.gguf'
$phonon = 'C:\models\phonon-31m-en'
stingray tts -e qwentts -m $base -t $text --seed 42 -o qwen-base.wav
stingray tts -e qwentts -m $custom -v Serena -t $text --seed 42 -o qwen-custom.wav
stingray tts -e qwentts -m $design -v 'A calm, warm narrator.' -t $text --seed 42 -o qwen-design.wav
stingray tts -e phonon -m $phonon -v default -t $text --seed 42 -o phonon.wav
```

Replace the example paths before running. Base has no speaker or
style selection; CustomVoice uses a speaker from the loaded checkpoint;
VoiceDesign takes a style description, not a speaker name. Phonon uses a
checkpoint voice or a compatible voice file, not free-text instructions or
reference-audio cloning. Phonon's seed is not a guarantee of bit-identical audio.
See [Qwen variants](../models/qwen-audio.md) and [Phonon controls](../guides/phonon-controls.md).

Speech and ASR use the CLI (`-o` sets the output file):

```powershell
stingray tts -e qwentts -t "Hello from Qwen3 TTS on OpenTail Stingray." -o tts-qwen3-tts.wav
stingray tts -e cosyvoice -t "Hello from CosyVoice 3 on OpenTail Stingray." -o tts-cosyvoice3.wav
stingray tts -e orpheus -t "Hello from Orpheus on OpenTail Stingray." -o tts-orpheus.wav
stingray tts -e parler -t "Hello from Parler on OpenTail Stingray." --seed 1 -o tts-parler.wav
stingray tts -e mms -t "Hello from MMS on OpenTail Stingray." -o tts-mms.wav
stingray tts -e fish -m F:/_models/tts/s2-pro-q8_0.gguf -t "..." -o tts-fish-speech-s2-pro.wav
stingray stt -m base --model-file models/ggml-base.bin -i tts-qwen3-tts.wav
```

Songs, and Stable Audio 3 Small, run with `stingray audio`: the commands for songs are on the pages of [YuE2](../models/yue2.md#usage) and [ACE-Music](../models/ace-music.md#usage). The other samples come from the sample-writing tests, run with `STINGRAY_RUN_HEAVY_TESTS=1` against the built test executables:

The post-trained Stable Audio 3 sample above can be regenerated with:

```powershell
stingray audio --prompt "A smooth lo-fi jazz beat with soft electric piano and mellow vinyl crackle" --model "F:/_models/audio/sa3-posttrained/stable-audio-3-small-music-f16.gguf" --encoder-dir "F:/_models/diffusion/stable-audio-3-t5gemma" --duration 4 --steps 8 --cfg-scale 1 --seed 42 --backend cpu --output music-stableaudio3-small-posttrained-8step-cfg1-seed42.wav
stingray audio --prompt "A smooth lo-fi jazz beat with soft electric piano and mellow vinyl crackle" --model "F:/_models/audio/sa3-posttrained/stable-audio-3-small-music-f16.gguf" --encoder-dir "F:/_models/diffusion/stable-audio-3-t5gemma" --duration 4 --steps 16 --cfg-scale 6 --seed 42 --backend cpu --output music-stableaudio3-small-posttrained-16step-cfg6-seed42.wav
```

| Samples | Test class |
|---|---|
| ACE-Step, Stable Audio 3 Small/Medium | `OpenTail.Stingray.Tests.Diffusion.GenerateAudioDiffusionSamplesTests` |
| Stable Audio 3 SFX | `OpenTail.Stingray.Tests.Diffusion.ZZ_ScratchStableAudioScheduleFixRegenTests` (`Regen_SfxGlassShatter_OfficialRecommendedParams`) |
| MiniMax-Music3 | `OpenTail.Stingray.Tests.Diffusion.MiniMaxMusic3.ZZ_ScratchMiniMaxMusic3GenerateSampleTests` |
| MusicGen, AudioGen | `OpenTail.Stingray.Tests.Audio.MusicGen.MusicGenGenerationSmokeTests`, `...AudioGen.AudioGenGenerationSmokeTests` |

Image and video samples are in [diffusion-samples](../diffusion-samples/README.md). Verification status per engine is in [STATUS.md](../STATUS.md).
