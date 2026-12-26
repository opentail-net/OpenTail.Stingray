# ACE-Music V1 Flash

[← Back to Architecture Cards](README.md)

Related: [yue2](yue2.md), [audio samples](../audio-samples/README.md#music-text-to-music).

**On the approved list, for short pieces with singing** (owner, 2026-12-25). It makes a song from your lyrics and a line about the style. For whole songs take [YuE2](yue2.md).

| Property | Value |
|---|---|
| **Provider** | ACE-Music ([ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)) |
| **Model format** | One GGUF file of 6.8 GB with everything in it: [ace-music-v1-flash-q8_0.gguf](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF/resolve/main/ace-music-v1-flash-q8_0.gguf), saved as `models/ace-music-v1-flash/ace-music-v1-flash-q8_0.gguf` |
| **Engine implementation** | `OpenTail.Stingray.Diffusion.AceMusicFlash.AceMusicPipeline` |
| **Sound** | 48 kHz, stereo; tried up to 30 seconds |
| **Steps** | 15 |
| **Backends** | The language model and the sound model on the processor; the converter on a graphics device through Vulkan where there is one (`--backend cpu` turns that off) |
| **Time, with loading** | Ryzen 7 5700G with its integrated graphics, one run each (2026-12-25): 30 seconds of music 307.6 s without a score and 345.4 s with one |
| **Peak memory** | 10.2 GB; 12.3 GB with everything on the processor |

## Architecture

* A language model writes a plan (tempo, key, language, length), a score, and then 25 words of music a second. Its layers are Qwen3.5's: three with a running state to one with attention. The 8 middle layers run twice for every word.
* The sound model takes 15 steps over the picture of the sound, and every fourth layer reads it backwards. The converter makes a spectrum, and an inverse transform the samples.
* It has little in common with ACE-Step 1.5, which makes music without singing here.

## Usage

```bash
stingray audio -m models/ace-music-v1-flash/ace-music-v1-flash-q8_0.gguf -p "City Pop, upbeat, danceable, groovy bass, electric guitar, synth, energetic, joyful, bright female lead vocal" --lyrics-file words.txt --duration 30 --seed 7 -o song.wav
```

`words.txt` holds the lyrics, with `[verse]` and `[chorus]` on lines of their own. `--score none` leaves out the score, which takes a minute to write, and once took five. With the command line and as a C# library so far, not on the server.

## What it is good and bad at

* **Good:** the instruments, and short pieces: Whisper hears the verse and the first lines of the chorus in both songs of 30 seconds.
* **The style decides how clear the voice is,** as with YuE2: a full band (the command above) gave a crisp voice of which Whisper followed most words. An acoustic one with "crystal clear bright female lead vocal, close-up, crisp diction" was mellow, and Whisper understood nothing.
* **Bad:** it does not keep the tempo you ask for (120 beats a minute where 92 were asked), and some words are unclear.

## Checked against

The same weights in transformers 5.7's Qwen3.5 layers and a converter in plain torch 2.11 (`AceMusicRealWeightsTests`): 22 words equal; one step of sound, relative L2, below 0.00001; the converter 0.000006 on the processor and 0.000004 on the chip. [All tries](../2-coverage/2026-12-24-comfyui-models-plan.md).
