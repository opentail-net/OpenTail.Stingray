# YuE2

[← Back to Architecture Cards](README.md)

Related: [ace-music](ace-music.md), [audio samples](../audio-samples/README.md#music-text-to-music).

**On the approved list, for whole songs** (owner, 2026-12-25). It makes a song with singing from your lyrics and a line about the style: verses, choruses and an ending of its own.

| Property | Value |
|---|---|
| **Provider** | M-A-P ([m-a-p/YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B)) |
| **Model format** | One safetensors file of 7.8 GB with everything in it: [yue2_3b_bf16.safetensors](https://huggingface.co/Comfy-Org/YuE2/resolve/main/checkpoints/yue2_3b_bf16.safetensors), saved as `models/yue2/yue2_3b_bf16.safetensors` |
| **Engine implementation** | `OpenTail.Stingray.Diffusion.YuE2.YuE2Pipeline` |
| **Sound** | 48 kHz, stereo, up to 6 minutes (`--duration`, 120 seconds unless you say otherwise) |
| **Steps** | 32 |
| **Backends** | The language model and the converter on the processor; the sound model on a graphics device through Vulkan where there is one (`--backend cpu` turns that off) |
| **Time, with loading** | Integrated graphics of a Ryzen 7 5700G, one run each (2026-12-25): 20 seconds of music 183.9 s, a whole song of 119.6 seconds 1017.2 s (17 minutes) |
| **Peak memory** | 9.5 GB for 20 seconds, 13.9 GB for the whole song |

## Architecture

* A language model of Qwen3's kind writes a score as text (ABC notation), then the music as words. A second model turns the words into sound in 32 steps, and a converter into samples.
* The score is saved beside the song (`.abc`). `--score-file` gives a score of your own, `--score melody` leaves the chords out and `--score none` leaves it all out.
* Most of the time goes into the 32 steps: about 22 s each for a song of two minutes.

## Usage

```bash
stingray audio -m models/yue2/yue2_3b_bf16.safetensors -p "City Pop, upbeat, danceable, groovy bass, electric guitar, synth, energetic, joyful, bright female lead vocal" --lyrics-file words.txt --seed 7 -o song.wav
```

`words.txt` holds the lyrics, with `[verse]`, `[chorus]` and `[outro]` on lines of their own. With the command line and as a C# library so far, not on the server.

## What it is good and bad at

* **Good:** the instruments, and a song that is built like one and ends by itself. Whisper can write down most of the words.
* **The style decides how clear the voice is.** A full band (the prompt above) gave a crisp voice; a quiet acoustic song came out mellow, voice and guitar alike, and asking for a "crystal clear" voice did not help. Two full-band songs and three acoustic ones were compared, with the same lyrics.
* **Bad:** now and then a word is not clear: in the whole full-band song Whisper wrote "waves are crawling" for "gulls are calling". It is slow on this PC.

## Checked against

The same weights in transformers 5.7's Qwen3 and a converter in plain torch 2.11 (`YuE2RealWeightsTests`): 24 words of music equal; one step of sound, relative L2, below 0.00001 on the processor and 0.0016 at most on the chip; the converter 0.000002. With the makers' own style, lyrics and seed,
the song is as clear as their recording (2 to 5 kHz against the whole sound: -11.0 dB, theirs -10.4 dB). [All tries](../2-coverage/2026-12-24-comfyui-models-plan.md).
