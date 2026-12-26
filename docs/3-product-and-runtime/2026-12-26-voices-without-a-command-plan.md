# Voices that had no command

Five speech models were ported and checked on real weights, but only tests could run them. Each gets one `ITextToSpeechPipeline`, so that the CLI (`stingray tts`), the server
(`/v1/audio/speech`) and C# reach it. The models themselves are not new; whether one is recommended is decided by the owner's ear.

- [x] **VoxCPM2** (2026-12-26), engine `voxcpm2`. Results below.
- [x] **NeuTTS 2E** (2026-12-26), engine `neutts`: nine built-in speakers and moods, faster than real time. Results below.
- [x] **MOSS-TTS-Nano** (2026-12-26), engine `moss`: the smallest file (193 MB) and the fastest of the five; plain and copying a clip. Results below.
- [ ] **Higgs Audio v3 TTS 4B**: plain and copying a clip.
- [ ] **VibeVoice 1.5B**: several speakers, copying clips.
- [x] **Numbers** were skipped by five voices, the default one among them; now they are read (below).
- [ ] NeuTTS beside Qwen4 in one server: time and memory of a spoken answer, with the real models.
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
