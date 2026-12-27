# Voices to repair, by the owner's ear

The owner listened to the example clips in Bullshark on 2026-12-27 and named five voices that need work. This plan keeps their words, in the order they came, and what was found for each.

## What the owner asked, word for word

1. "vibevoice 7b quality is a bit below par. could you see if you can improve? You can download checkpoints,research, download wexample code, etc. Anything you need."
2. "later - [picture: the Narration example, "The meeting starts at nine tomorrow morning. Please bring your notes."] - fishsspeech narration is too loud, and booms over the max sound threshhold. Others are good though"
3. "barksmall sounds like the darklicks from doctor who a bit... not a pleasant sound, needs work after too"
4. "dia is a bit "wobbly" on every clip", "also needs work"
5. "parler tts is good, but cuts off the clip just a touch before it should, the last sound gets cut off a bit."
6. "Can you make a plan to correct stuff, and add all my prompts from here to that plan? In the order I gave plz"
7. "Another AI model is working through adding changes too. Don't panic, it has new work. Don;t stop what you are doing."
8. "This round is more about correctness that timings, we djsut don't want timings to drop really."
9. "add to the end of the plan - once all this done - do a performance pass. look for opportunities first, where performance is slower than it should be. make it comparative - the work of the other AI may slow the speeds down, but you should be able to tell the increase / decrease relative to vanilla run vs performance-tuned run - the actual time when quiet may be faster than recorded, that's ok to keep in mind."
10. "the performance pass is on diffusion, video, audio models"

(Two requests for a status report in between are left out.) The work goes in the same order: VibeVoice 7B, Fish Speech, Bark Small, Dia, Parler, then the performance pass. Point 6 is this file.

## Contracts this must satisfy

- `ITextToSpeechPipeline.Generate` returns the whole text's sound at `DefaultSampleRate`; `GenerateStreamAsync` gives the same speech in parts. A repair to the end or the loudness of a clip must hold in both.
- `AudioGenerationRequest.Seed`: the same seed gives the same clip. `Steps`: null is the engine's own default. `ReferenceAudioPath`: a caller's own clip always wins over a built-in voice.
- `WavWriter` turns a whole clip down to a peak of 0.95 when it goes above full scale, so a file is not cut flat. That limits the peak, not how loud the clip is as a whole, and it does not hold for streamed parts, which are each written or played alone.
- The golden tests of each model compare with its makers' reference. A repair may change what happens around the model, not make the model differ from its reference.

## How each repair is judged

- The same two short examples that Bullshark plays (narration and expression), and one longer text; several seeds, not one lucky clip.
- Whisper for the words, UTMOS for a predicted naturalness (the score on Bullshark's cards), and the level, the peak, the noise between words and the last 60 ms.
- The scores only sort out what is worth hearing. **The owner's ear decides**, so each voice ends with before and after clips to listen to.

## What the clips show (measured 2026-12-27)

Bullshark's own MP3 examples. "After the last sound" is the time between the last loud 20 ms and the end of the clip.

| Voice | Narration, average level | Narration, peak | After the last sound: narration, expression, intro | Card score: narration, expression |
|---|---|---|---|---|
| Kokoro (a good one, to compare) | -26.9 dB | 0.48 | 440, 480, 480 ms | 4.51, 4.52 |
| VibeVoice 7B | -26.5 dB | 0.47 | **0**, 240, 120 ms | 4.00, **1.74** |
| Fish Speech | **-10.0 dB** | **0.98** | 160, 160, 140 ms | 4.44, 4.55 |
| Bark Small | -19.2 dB | 0.91 | 1260, **0**, **0** ms | 3.59, 3.35 |
| Dia | -16.8 dB | 0.92 | **0**, 100, 60 ms | 3.40, **1.54** |
| Parler | -21.6 dB | 0.93 | 40, 60, 20 ms | 3.94, 4.38 |

Fish Speech's narration is 17 dB louder than Kokoro's. ffmpeg counts 2,708 of its samples within 1 dB of the loudest possible value; Kokoro's has none.

## 1. VibeVoice 7B

**Known:**
- Our loop and prompt were read line by line against the makers' code and do the same (2026-12-27).
- The packed file holds the noise model, the connectors and most of the sound decoder in 8 bits. The makers published them in 16.
- Without a clip the model makes up a voice. The makers' own demos always give it one.
- We take 20 noise steps. The makers' demo and Transformers take 10.
- The 2.8 GB `vibevoice-7b-q8_0.gguf` directly under `F:\_models\tts\vibevoice-tts` is an unfinished download. The whole one (10.6 GB) is in `VibeVoice-7B-GGUF`.

**Steps:**
- [ ] Baseline: the 8-bit file, with and without a clip, two texts, four seeds. *Why: to know whether the voice or the file is at fault.*
- [ ] The makers' original weights, checked by SHA-256, and a packed file with the sound parts in 16 bits. The same tries. *Why: 8 bits hurt sound sooner than words.*
- [ ] The steps (10 or 20) and the guidance (1.3 or more), on the better of the two. *Why: 10 steps would also save much of the time, if they sound as good.*
- [ ] The language model's own rounding at every step, if the two above do not explain it.
- [ ] Build what wins. If it is the voice: built-in speakers for requests without a clip, stored small, made by a model whose licence allows it. The caller's clip still wins.
- [ ] The end of the narration (0 ms after the last sound).
- [ ] Tests, the 1.5B model again (it shares the code), new clips for the owner.

## 2. Fish Speech: too loud

**Known:** `FishSpeechFullPipeline` makes a quiet clip louder (peak below 0.8) but never a loud one softer. `WavWriter` only keeps the peak below full scale. So a clip that is loud from start to end stays 17 dB above the others.

**Steps:**
- [ ] See how far above full scale the raw sound goes for the narration text, and whether its copied or default voice makes it loud. *Why: sound that the model itself distorted cannot be repaired by turning it down.*
- [ ] Turn a loud clip down to the level of the other voices, by its average loudness and not only its peak. The same for a streamed clip, where the peak is not known in advance.
- [ ] Check whether other engines have the same one-sided code (Parler does) and share one helper. The owner finds the other clips good, so their sound must not change much.
- [ ] Tests: a loud, a quiet and a silent input; new narration clip.

## 3. Bark Small: sounds like a Dalek

**Known:** every stage matches the reference on the reference's own tokens, so the network is right. Two of the three examples stop in the middle of a loud sound.

**To find out (not known yet):**
- [ ] Whether the reference sounds the same with the same speaker. *Why: if it does, this is the small model itself, and the cure is a better speaker, other settings or the large Bark, not a bug hunt.*
- [ ] The ten English speakers side by side; the best one becomes the default.
- [ ] The settings of each stage against the makers' (the fine stage makes the metallic part of the sound).
- [ ] The sudden end: whether the speech is cut or the model runs on into noise.
- [ ] New clips for the owner, with the honest answer if the small model cannot do better.

## 4. Dia: wobbly on every clip

**Known:** the network and the decoder match the reference. Every clip goes on from one stored conversation (`Dia/voice.bin`) that this port made itself with the same settings. So a wobble in that recording could reach every clip.

**To find out (not known yet):**
- [ ] Listen to and measure the stored conversation itself: does the pitch or the speed waver?
- [ ] A clean conversation in its place, the same texts and seeds.
- [ ] The temperature (1.8 now, from the checkpoint's own settings) and the guidance, lower. *Why: a high temperature can make a voice unsteady.*
- [ ] The narration's end (0 ms after the last sound).
- [ ] New clips for the owner.

## 5. Parler: the last sound is cut

**Known:** `ParlerFullPipeline` fades the last 50 ms of every clip to silence, and the clips have only 20 to 60 ms after the last sound. So the fade falls on speech. The nine code tracks are also cut at their first end mark, which may drop some frames more.

**Steps:**
- [ ] Count the frames that are lost when the tracks are put together, against the reference.
- [ ] Keep them, and put the fade after the speech: a short silence is added, and the fade does not touch the last word. The same in the streamed way.
- [ ] Tests: a sound that ends loud keeps its last 50 ms; new clips for the owner.

## When a voice is done

- [ ] Its results here, its row in [STATUS](../STATUS.md) and in the [voice table](../reference/tts-voices-and-controls.md).
- [ ] New example clips in Bullshark, and its card scores measured again with that repository's own script. That is a change in Bullshark, by its rules (own branch and pull request).

## Performance pass: pictures, clips and sound (after the voices)

Points 9 and 10 above. It starts when the voices are done, and covers the diffusion, video and audio models, not the chat models.

**How it is measured, with another AI at work on the same PC:**
- Every claim is a comparison, never a time on its own: "vanilla" (the revision at the start of the pass, built in a folder of its own) against "tuned", in turns (A B A B A B), three pairs or more, the same model, prompt, seed and settings. The ratio within each pair counts, and all pairs must agree on the direction.
- The processor time that each run used is written down beside the clock time: it suffers less from what others do.
- The times on the clock may be better on a quiet PC. They are recorded as "measured while busy", and nothing is called faster because of them alone.
- The output must be the same, or as near to the reference as before. The peak memory is written down too: a real saving at the same speed is worth keeping.

**Steps:**
- [ ] Look first: one short run of every picture, clip and sound model that is on this PC, with the time per stage. *Why: the slow ones are found by measuring, not by guessing.*
- [ ] Mark what is slower than it should be: a stage that takes much longer per calculation than the same kind of stage in another model here, a stage on one thread, work that is done twice, weights that are unpacked for every use, a slow transform. *Why: "slow" alone may just be a large model.*
- [ ] Put the finds in order here: expected gain, how many models gain, risk. Existing open items are in [the diffusion performance plan](../4-performance/diffusion/diffusion-performance.md) and [the sound checklist](../4-performance/audio/080-tts-asr-gpu-residency-checklist.md); they are linked, not copied.
- [ ] Do them one at a time, shared code before one model's own. Each gets its pairs, its output check and its tests; what does not gain is taken out again and written down as tried.
- [ ] A table at the end: model, vanilla, tuned, ratio, memory, and whether the output is identical.

## Results

None yet.
