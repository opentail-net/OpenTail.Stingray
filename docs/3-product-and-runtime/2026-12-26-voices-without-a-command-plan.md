# Voices that had no command

Five speech models were ported and checked on real weights, but only tests could run them. Each gets one `ITextToSpeechPipeline`, so that the CLI (`stingray tts`), the server
(`/v1/audio/speech`) and C# reach it. The models themselves are not new; whether one is recommended is decided by the owner's ear.

- [x] **VoxCPM2** (2026-12-26), engine `voxcpm2`. Results below.
- [x] **NeuTTS 2E** (2026-12-26), engine `neutts`: nine built-in speakers and moods, faster than real time. Results below.
- [x] **MOSS-TTS-Nano** (2026-12-26), engine `moss`: the smallest file (193 MB) and the fastest of the five; plain and copying a clip. Results below.
- [x] **Higgs Audio v3 TTS 4B** (2026-12-26), engine `higgs`: moods, whispering and laughter by tags, copying a clip. Results below.
- [x] **VibeVoice 1.5B** (2026-12-26), engine `vibevoice`: several speakers, copying clips. Results below.
- [x] VibeVoice 7B (10.6 GB): the same code runs it. It got built-in voices on 2026-12-27, and the 1.5B with it: [results](2026-12-27-voices-by-ear-repair-plan.md#1-vibevoice-2026-12-27).
- [x] **Numbers** were skipped by five voices, the default one among them; now they are read (below).
- [x] The voices beside Qwen4 in one server (2026-12-26): all work. Results below.
- [ ] The server keeps every voice it has used in memory until it stops. With Qwen4 and seven voices used one after another, 0.9 GB of 64 GB was left. Unload a voice that has not been used
  for a while, or when memory runs short.
- [x] VoxCPM2 needed 11.5 GB of memory for a 3 GB file: now 7.0 GB, with the same sound byte for byte (below).

## What each one needs

1. A pipeline class that does what the reference's session does: limits, retries, long texts, the seed.
2. The name in `TtsEngines`, `TtsCommand`, `TtsEngineRegistry`, `ServerEnvironmentOverrides`, `EnvironmentVariableClasses` and `KnownEnvironmentVariables`.
3. Tests: the parts without weights, and one real run (plain, by sentences, copying a clip where the model can).
4. Real tries: several seeds, the words by Whisper medium, a long text, a request through the server, time and peak memory.
5. The pages: STATUS, voices and controls, the speech guide, the two inventories, one sample.

## VoxCPM2 (2026-12-26)

The file is audio.cpp's `voxcpm2-q8_0.gguf` (3.0 GB). Ryzen 7 5700G, processor only, Whisper medium for the words. One run each.

| Try | Speech | Time | Words |
|---|---|---|---|
| One sentence in English, German and French, four seeds each, model already loaded | 3.0 to 4.6 s | 2.6 to 3.1 times the length | 12 of 12 exact |
| A story of eight sentences, voice described in words | 33.3 s | 99.3 s (3.0 times) | exact |
| Copying a clip of 11.5 s | 5.3 s | 25.4 s (4.8 times) | exact |
| The same with the clip's transcript, before the faster clip reader | 6.9 s | 59.6 s | exact |
| Copying a clip through the server, first request | 5.4 s | 26.4 s with loading | exact |
| Four sentences, one at a time | 17.8 s | first sound after 7.6 s, all after 59.4 s | exact |

**Faster since 2027-01-01:** 1.9 times the length of the speech, 2 to 2.5 when copying a clip, and 4.7 GB at its highest. The times here are older. [What changed](../4-performance/audio/2027-01-01-voices-ours-and-cpp.md#voxcpm2).

- **The voice is really copied:** a speaker recogniser (CAM++) finds copies and their clip 0.87 to 0.91 alike; a different voice scores 0.34.
- **Sentence by sentence** the speaker stays (0.79 on average, 0.69 at the lowest) and the joins have no step in the wave.
- **Reading a clip was slow** and is now eight times as fast: 5 seconds of clip in 0.57 s instead of 4.7 s, by giving the shared convolution kernel a stride. The result differs by
  one part in a million. Copying that clip went from 60.5 s to 25.4 s.
- One German sentence at the standard seed took 33 s for 2.9 s of speech, probably because the first try ran on and was made again, as the reference does. None of the twelve runs above did.
- A seed does not give the reference's voice, because the noise comes from .NET's own generator.
- **Memory: 11.5 to 7.0 GB** at its highest (four sentences, one at a time), the same speed or slightly better, and 13 of 13 recordings the same byte for byte:
  - 3.8 GB: the converter made a new array for every step, 3 GB of them for seven seconds of sound. Its residual units now share two.
  - 0.6 GB: the patch encoder keeps its Q8_0 weights as stored and unpacks them piece by piece; it is faster too (19 instead of 24 ms a patch).
  - The noise model stays unpacked: stored, a patch took 7% longer (290 instead of 271 ms). 8-bit inputs, as the reference uses, would gain nothing at its 22 rows
    (26.0 against 26.7 ms for one pass over its weights).
- **Where the time goes**, for each 0.16 s of speech: about 271 ms in the noise model (nine passes), 19 ms in the patch encoder, the rest in the two language models.
- Not tried: the other 27 languages, clips of real people, very long texts (over 2,048 characters it goes on in pieces).

## NeuTTS 2E (2026-12-26)

The file is `neutts-2e-orig.gguf`. English, 24 kHz. The voice is a speaker (emily, paul, sophie, steven, dave, greta, jo, juliette, mateo) and a mood (neutral, angry, disgusted,
fearful, happy, sad, surprised): `-v "paul happy"`. Ryzen 7 5700G, processor only, Whisper medium for the words.

| Try | Speech | Time | Words |
|---|---|---|---|
| One sentence, three seeds, a new process each | 4.6 to 6.8 s | 0.76 to 0.81 times the length, without loading | not checked |
| A story of seven sentences, paul | 28.6 s | 19.4 s (0.68 times); 21.9 s with loading | exact |
| All nine speakers, one sentence each | | | 8 of 9 exact (Juliette says "night housekeeper" for "lighthouse keeper") |
| Five moods, one sentence each | | | 5 of 5 exact |

- **Memory:** 2.7 GB at its highest for the story.
- **It took 1.6 to 3.5 times the length of its speech** before, measured beside other work. In one program on a quiet PC: a code took 15 to 16 ms and takes 10.5 ms, because only the
  speech codes are scored and not the whole vocabulary; a prompt went from 1.4 to 0.4 s with float inputs (`ForwardPass.PromptsInFloat`); 5 s of sound from about 3 to 0.5 s with
  the shared matrix and convolution kernels.
- **Same result:** scoring only the speech codes gives the same codes in 12 of 12 runs (3,466 steps), and the sound decoder still matches the reference program (cosine 1.000000).
  Float prompts gave the same codes in 10 of 12: a rounding difference, not a loss.
- In a spoken conversation (`/voice`) its speakers are listed as `neutts-emily` and so on, once `STINGRAY_TTS_NEUTTS` is set. The model stays loaded between sentences.
- Not there: copying a clip. The file holds no part that could read one.

## MOSS-TTS-Nano (2026-12-26)

The file is audio.cpp's `moss-tts-nano-100m-q8_0.gguf` (193 MB). 48 kHz. The seed picks the voice, or it copies a clip. Same PC and checks.

| Try | Speech | Time | Words |
|---|---|---|---|
| One sentence, three seeds, a new process each | 3.8 to 6.0 s | 0.50 to 0.51 times the length, without loading | not checked |
| One sentence, five seeds | 3.8 to 5.2 s | | 5 of 5 exact |
| The story | 34.9 s | 21.0 s (0.60 times); 21.7 s with loading | one word different ("a book" for "her book") |
| Copying a clip of 6 s | 5.6 s | 4.3 s (0.76 times); 5.0 s with loading | exact |
| French, German, one sentence each | 5.1 s, 5.9 s | | French exact, German one word wrong |

- **Memory:** 1.2 GB at its highest.
- **The voice is really copied:** the speaker recogniser finds two copies and their clips 0.80 and 0.83 alike; other voices score 0.57 at most.
- **A long text keeps its voice** (0.83 between the start and the end of the story). The reference lets the model pick a new voice every 256 characters; here the later pieces copy
  the first.
- **When to stop** is now drawn at temperature 1.5 as in the reference; before, the likelier of "go on" and "end" was taken.
- Not tried: the other languages, clips of real people.

## Higgs Audio v3 TTS 4B (2026-12-26)

The file is `higgs-audio-v3-tts-4b-q8_0.gguf`. 24 kHz. Ryzen 7 5700G, processor only, Whisper medium for the words. **The PC was in use during these runs** (other programs took 22 to 40% of the
processor), so the times are upper limits.

| Try | Speech | Time | Words |
|---|---|---|---|
| A story of six sentences | 26.5 s | 86.9 s (3.3 times); 98.7 s with loading | exact |
| Whispering, joy, laughter, a pause and shouting in one text, by tags | 13.0 s | 40.3 s (3.1 times) | exact |
| Copying a clip | 5.0 s | 26.1 s (5.3 times) | exact |
| One sentence plain and in 23 of the 32 manners (`-v`) | 2.9 to 5.3 s | | 24 of 24 exact |

- **Memory:** 5.6 GB at its highest for the story, 6.8 GB with a clip.
- **The manners are heard:** whispering has a voice in 64% of its length, plain speech in 94%. The speed tags change the length: 2.9 s very fast, 4.0 s plain, 4.7 s very slow. Whether a feeling
  sounds like its name is for the ear.
- **The voice is really copied:** the speaker recogniser finds a copy and its clip 0.87 alike; another voice scores 0.42.
- Every piece after the first goes on in the voice of the first.
- Not tried: nine feelings (enthusiasm, fear, helplessness, longing, pride, relief, sadness, shame, surprise), other languages, very long texts, clips of real people.

## VibeVoice 1.5B (2026-12-26)

The file is `vibevoice-1.5b-q8_0.gguf` (3.2 GB). 24 kHz, English and Chinese. Same PC and the same note about the times.

| Try | Speech | Time | Words |
|---|---|---|---|
| A talk between two people, five turns | 28.0 s | 104.2 s (3.7 times); 108.6 s with loading | exact |
| A short talk, two turns | 10.7 s | 41.5 s (3.9 times) | exact |
| Two sentences, two seeds | 5.2 s, 5.5 s | 28.5 s, 21.5 s | 2 of 2 exact |
| Copying a clip | 5.1 s | 22.5 s (4.4 times) | exact |

- **Memory:** 10.5 GB at its highest for the talk, 14.0 GB with a clip. That is a lot for a 3.2 GB file: the noise model is unpacked to 32 bits.
- **Where the time goes:** half in the noise model (20 steps for every 0.13 s of sound), the rest in the sound decoder, in listening to its own sound, and in the two passes of the language model. Keeping
  the noise model's weights as stored could save time and memory; not done.
- **Weak on very short talks** (found 2026-12-26 while making example clips): a talk of only two short lines came out with one line missing in 4 of 6 tries (the default and seeds 1, 2 and 5) and right with
  seeds 3 and 4. The same words by one person were wrong in 1 of 3 tries (seed 1). The longer talks above were exact. So listen to a two-line talk before using it, and try another seed. Not known whether this
  is the model itself or our port: the maker's program was not run on the same text.
- Not tried: Chinese, three or four people, clips of real people.

## Beside Qwen4 (2026-12-26)

One server with Qwen4-35B-A3B Q4_K_M. First three questions each to `/v1/audio/chat` with Kokoro and with NeuTTS, then "The boats are home now, and the harbour is quiet." to `/v1/audio/speech` by
each of the others, a new voice loaded every time while Qwen4 and the earlier ones stayed. One run; nobody at the PC, another program at work now and then.

| Voice | Speaking | Sound | Free memory after it |
|---|---|---|---|
| Kokoro, three answers | 5.0, 7.5, 5.6 s | 11.7, 21.6, 15.7 s (0.35 to 0.43 times) | 20.2 GB |
| NeuTTS, three answers | 12.7 (with loading), 15.0, 9.9 s | 11.3, 19.4, 14.1 s (0.70 to 0.78 times once loaded) | 21.6 GB |
| MOSS-TTS-Nano | 2.4 s with loading | 3.1 s | 21.3 GB |
| Higgs | 20.2 s with loading | 3.6 s | 16.5 GB |
| Bark | 25.6 s with loading | 5.9 s | 11.9 GB |
| VibeVoice 1.5B | 25.0 s with loading | 4.5 s | 6.0 GB |
| Dia | 46.2 s with loading | 4.0 s | 0.9 GB |

Qwen4 needed 4.3 to 7.5 s for an answer after the first one (12.2 s), and 4.1 s at the very end, so a full memory did not slow it here. The words of the five single sentences are right by Whisper
medium, but for one of VibeVoice's ("bolts" for "boats"). For a conversation take Kokoro or NeuTTS; the large voices suit single recordings.

## Numbers (2026-12-26)

"The ticket costs 45 dollars, and the train leaves at 7:30 in 1987." Kokoro, the default voice, said "The ticket costs dollars and the train leaves at in". It, Piper and MeloTTS look
words up in a dictionary that has no digits; NeuTTS and Parler never learned them. `EnglishNumbers` now writes them out first: amounts, prices, times, years, dates, order (1st),
percent, versions and telephone numbers. A text without digits stays as it is.

| Voice | The sentence now, by Whisper medium |
|---|---|
| Kokoro, Piper, NeuTTS, Parler | right |
| MeloTTS | the price is right; it garbles other words and the time, as it did other words before |
| Bark, Chatterbox, F5-TTS, Fish Speech, Kyutai, MOSS-TTS-Nano, OmniVoice, Orpheus | right by themselves, not changed |
| VoxCPM2 | nearly right by itself, not changed |
| Dia, CosyVoice, XTTS-v2, MMS-TTS, Qwen3-TTS | not tried |

Kokoro and Piper also spell abbreviations (GPU), and say words in quotation marks, with hyphens or with an added 's, which the dictionary missed.
