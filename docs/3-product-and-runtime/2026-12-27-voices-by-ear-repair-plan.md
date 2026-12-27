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
- [x] Baseline: the 8-bit file, with and without a clip, two texts, four seeds. *Why: to know whether the voice or the file is at fault.*
- [x] The makers' original weights, checked by SHA-256, and a packed file with the sound parts in 16 bits. The same tries. *Why: 8 bits hurt sound sooner than words.*
- [x] The steps (10 or 20) and the guidance (1.3 or more), on the better of the two. Ten steps; no other guidance was tried. *Why: 10 steps would also save much of the time, if they sound as good.*
- [x] The language model's own rounding at every step, if the two above do not explain it. Not needed: the missing voice explains it.
- [x] Build what wins. If it is the voice: built-in speakers for requests without a clip, stored small, made by a model whose licence allows it. The caller's clip still wins.
- [x] The end of the narration (0 ms after the last sound).
- [x] Tests, the 1.5B model again (it shares the code), new clips for the owner.

## 2. Fish Speech: too loud

**Known:** `FishSpeechFullPipeline` makes a quiet clip louder (peak below 0.8) but never a loud one softer. `WavWriter` only keeps the peak below full scale. So a clip that is loud from start to end stays 17 dB above the others.

**Steps:**
- [x] See how far above full scale the raw sound goes for the narration text, and whether its copied or default voice makes it loud. *Why: sound that the model itself distorted cannot be repaired by turning it down.*
- [x] Turn a loud clip down to the level of the other voices, by its average loudness and not only its peak. The same for a streamed clip, where the peak is not known in advance.
- [x] Check whether other engines have the same one-sided code (Parler does) and share one helper. The owner finds the other clips good, so their sound must not change much.
- [x] Tests: a loud, a quiet and a silent input; new narration clip.

## 3. Bark Small: sounds like a Dalek

**Known:** every stage matches the reference on the reference's own tokens, so the network is right. Two of the three examples stop in the middle of a loud sound.

**To find out (not known yet):**
- [x] Whether the reference sounds the same with the same speaker. *Why: if it does, this is the small model itself, and the cure is a better speaker, other settings or the large Bark, not a bug hunt.*
- [x] The ten English speakers side by side; the best one becomes the default.
- [x] The settings of each stage against the makers' (the fine stage makes the metallic part of the sound).
- [x] The sudden end: whether the speech is cut or the model runs on into noise.
- [x] New clips for the owner, with the honest answer if the small model cannot do better.

## 4. Dia: wobbly on every clip

**Known:** the network and the decoder match the reference. Every clip goes on from one stored conversation (`Dia/voice.bin`) that this port made itself with the same settings. So a wobble in that recording could reach every clip.

**To find out (not known yet):**
- [x] Listen to and measure the stored conversation itself: does the pitch or the speed waver?
- [x] A clean conversation in its place, the same texts and seeds.
- [x] The temperature (1.8 now, from the checkpoint's own settings) and the guidance, lower. *Why: a high temperature can make a voice unsteady.*
- [x] The narration's end (0 ms after the last sound).
- [ ] New clips for the owner.

## 5. Parler: the last sound is cut

**Known:** `ParlerFullPipeline` fades the last 50 ms of every clip to silence, and the clips have only 20 to 60 ms after the last sound. So the fade falls on speech. The nine code tracks are also cut at their first end mark, which may drop some frames more.

**Steps:**
- [x] Count the frames that are lost when the tracks are put together, against the reference.
- [x] Keep them, and put the fade after the speech: a short silence is added, and the fade does not touch the last word. The same in the streamed way.
- [x] Tests: a sound that ends loud keeps its last 50 ms; new clips for the owner.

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

The score is UTMOS, a prediction of how natural people find a clip (1 to 5). It sorts clips; it does not replace the owner's ear. Whisper small.en heard the right words unless it says so.

### 1. VibeVoice (2026-12-27)

**The cause was the missing voice.** Without a clip the model makes up a speaker, too often with music or noise around it. The packing is not to blame: with the sound parts in 16 bits instead of 8, the same texts and seeds scored the same (with a clip 4.14 and 4.22 against 4.22 and 4.27; without 3.81 and 2.75 against 3.56 and 2.81).

| 7B, two seeds each | Narration | Expression |
|---|---|---|
| Bullshark's clips (one each) | 4.00 | 1.74 |
| Now, through the pipeline | 4.55, 4.54 | 4.50, 4.53 |
| 1.5B now | 4.54, 4.49 | 4.55, 4.54 |

What was built:
- Six built-in voices for speakers without a clip: heart, michael, bella, george, emma and puck, in that order. They are clips of 11 to 13 s made here with Kokoro-82M (Apache-2.0) and stored as what the model's own encoder makes of them: 70 KB for all six, the same for 1.5B and 7B. A caller's clip still wins, and `random` is the old way.
- The random blur that the makers put on a voice clip is left out. Over six voices and two texts the average is about the same (4.3, with it 4.2), the worst clip is far better (3.97, with it 3.11).
- 10 noise steps, as in the makers' demo; it was 20.
- With `random`, a start that is noise and not speech is drawn again, six times at most.
- The last sound is kept whole and followed by a short silence.

### 2. Fish Speech (2026-12-27)

A clip that is louder than -18 dB while somebody speaks is turned down to that, all of it alike. The level counts, not the peak. Streamed clips follow the same rule with what was heard so far.

| | Level while speaking | Score |
|---|---|---|
| Bullshark's narration | **-9.2 dB** | 4.44 |
| Six new clips, three seeds | -17.7 to -17.9 dB | 4.00 to 4.53 |

**Streaming was rough, and is not any more.** It made sound of one frame at a time with 8 earlier frames as context, and drifted from the whole clip after half a second: 3.46 for naturalness, where the whole clip of the same seed has 4.45. Four frames at a time with 32 of context give 4.46. The first four still come one by one. (Qwen3-TTS streams with 8 frames of context too; its checkpoint is not on this PC, so that is not checked.)

Parler and CosyVoice 3 share the helper that raises a quiet clip; it does what their own copies did.

### 3. Bark Small (2026-12-27)

**The port is right; the metal comes from Bark's own sound decoder (EnCodec).** The reference with the same speakers sounds the same (3.80, ours 3.63). [Vocos](https://huggingface.co/charactr/vocos-encodec-24khz) (MIT, 40 MB) turns the same codes into sound with less buzz: 4.28 against 3.80 on the reference's own codes, and a steadier pitch in 4 clips of 4. The engine uses it when its folder `vocos-encodec-24khz` lies in the checkpoint's folder, and EnCodec when it does not.

| Speaker, with Vocos | Clips | Average | Worst |
|---|---|---|---|
| 0 (stays the default) | 8 | 4.31 | 3.86 |
| 1 | 8 | 4.25 | 3.56, and two clips with one wrong word |

- All ten English speakers were compared with the old decoder; 0, 1 and 6 were the best.
- Bark runs on after its last word: silence, and at times the start of a new sound. A sound of at most 0.2 s after half a second of silence is dropped, and the silence before and after the words is cut to 0.2 s.
- **Bark Small stays behind the best voices here.** It is steadier now, not perfect.

### 4. Dia (2026-12-27)

Three causes. The wobble is measured: how far the pitch strays from one hundredth of a second to the next, and how often it jumps by more than two semitones.

| Two texts, two seeds each | Narration | Expression | Pitch strays | Jumps |
|---|---|---|---|---|
| Before: stored conversation, temperature 1.8 | 2.96 | 2.63 | 15.6 cents | 4.3% |
| Temperature 1.3 | 3.73 | 3.31 | 10.8 | 2.8% |
| A clean conversation instead, temperature 1.8 | 3.35 | 1.77 | 20.5 | 8.0% |
| Both | 4.44 | 2.07 | 13.8 | 3.5% |
| Both, in full precision instead of 8 bits | 4.49 | 3.02 (one clip) | | |
| Both, and an excited line in the conversation | 4.44 | 3.59 | 10.1 | 1.5% |
| **Now**: that, with the two rules below | **4.27** | **3.97** | **10.8** | **1.7%** |

Fifteen clips of five texts were made with the final rules, from five words to 11 s, one of them a talk of two people. All have every word right, and none was drawn twice: narration 4.36 and expression 3.79 over four seeds each, a story 4.39, a short line 4.20, the talk 3.28 (this score is made for one speaker).

- **The temperature** makes most of the wobble. 1.8 is the checkpoint's own setting.
- **The conversation** that every request goes on from sets the quality. The old one was Dia's own and rough (3.35 itself). The new one was made with Kokoro-82M; the first of that kind scored 4.19, but had no excited line in it, and excited speech came out shrill.
- **It missed its own ending.** The makers' loop ends when the end is the likeliest sound without guidance. Dia often passes that moment and babbles on: a sentence of 3 s became a clip of 10 s. With guidance the end comes first from 0.1 s after the last word, and never earlier in the clips that were traced. Now that counts.
- **At 1.3 it could not leave a pause.** One short line in three was drawn again (190 s instead of 38), and a talk of two people got stuck after its fourth sentence (547 s). So the makers' 1.8 is kept for the frames of a pause. A pause is known by the 112 of 1024 codes that are nearly silent. A draw that stays quiet for 2 s is given up at once. The same talk now takes 171 s and is complete.
- Tried and dropped: 1.8 for the first of the nine tracks and 1.3 for the others. The wobble came back, so the pitch is in the first track.
- Silence before and after the words is cut to 0.2 s, and the last sound is whole.
- 8 bits are not to blame.

### 5. Parler (2026-12-27)

No frames were lost: it was the 50 ms fade over the last sound. That is gone; the clip gets 5 ms against a click and a short silence. 18 clips, six seeds and three texts (one full of hard last consonants), now end 120 to 280 ms after the last sound, and three streamed ones 140 to 180 ms. One word of 18 clips was heard wrong ("nose" for "notes").
