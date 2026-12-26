# Voices that had no command

Five speech models were ported and checked on real weights, but only tests could run them. Each gets one `ITextToSpeechPipeline`, so that the CLI (`stingray tts`), the server
(`/v1/audio/speech`) and C# reach it. The models themselves are not new; whether one is recommended is decided by the owner's ear.

- [x] **VoxCPM2** (2026-12-26), engine `voxcpm2`. Results below.
- [ ] **NeuTTS 2E**: nine built-in speakers and moods.
- [ ] **MOSS-TTS-Nano**: the smallest file (193 MB); plain and copying a clip.
- [ ] **Higgs Audio v3 TTS 4B**: plain and copying a clip.
- [ ] **VibeVoice 1.5B**: several speakers, copying clips.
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
