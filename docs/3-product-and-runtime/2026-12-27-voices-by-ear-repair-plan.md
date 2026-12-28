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
- [x] New clips for the owner.

## 5. Parler: the last sound is cut

**Known:** `ParlerFullPipeline` fades the last 50 ms of every clip to silence, and the clips have only 20 to 60 ms after the last sound. So the fade falls on speech. The nine code tracks are also cut at their first end mark, which may drop some frames more.

**Steps:**
- [x] Count the frames that are lost when the tracks are put together, against the reference.
- [x] Keep them, and put the fade after the speech: a short silence is added, and the fade does not touch the last word. The same in the streamed way.
- [x] Tests: a sound that ends loud keeps its last 50 ms; new clips for the owner.

## When a voice is done

- [x] Its results here, its row in [STATUS](../STATUS.md) and in the [voice table](../reference/tts-voices-and-controls.md).
- [x] (OpenTail.Bullshark PR 64, 2026-12-27, open: merging is the owner's) New example clips in Bullshark, and its card scores measured again with that repository's own script. That is a change in Bullshark, by its rules (own branch and pull request).

### Times before and after (2026-12-27)

"The meeting starts at nine tomorrow morning. Please bring your notes.", seed 1, old and new in turn, three pairs each, on the processor of a Ryzen 5700G with another program at work now and then. Average time without loading, the lowest and highest in brackets. Old is `d0267e7e`, the revision before the repairs.

| Voice | Before | After | |
|---|---|---|---|
| VibeVoice 7B | 78.8 s (78.1 to 79.8) for 5.3 s of sound | **32.7 s** (32.5 to 32.8) for 4.6 s | half as long for each second: 10 noise steps, not 20 |
| Fish Speech | 32.8 s (31.9 to 33.6) | 32.6 s (25.7 to 36.1) | the same work and the same length; the spread is the other program |
| Bark Small | 17.9 s (17.8 to 17.9) | 16.9 s (16.7 to 17.2) | Vocos is quicker than the makers' decoder |
| Dia | 30.2 s (29.8 to 30.5) for 4.2 s | 25.3 s (25.2 to 25.5) for 3.3 s | the clip ends with the text; a second of sound costs the same |
| Parler | 10.6 s (10.4 to 11.1) | 10.7 s (10.4 to 11.1) | |

## Performance pass: pictures, clips and sound (after the voices)

Points 9 and 10 above. It starts when the voices are done, and covers the diffusion, video and audio models, not the chat models.

**How it is measured, with another AI at work on the same PC:**
- Every claim is a comparison, never a time on its own: "vanilla" (the revision at the start of the pass, built in a folder of its own) against "tuned", in turns (A B A B A B), three pairs or more, the same model, prompt, seed and settings. The ratio within each pair counts, and all pairs must agree on the direction.
- The processor time that each run used is written down beside the clock time: it suffers less from what others do.
- The times on the clock may be better on a quiet PC. They are recorded as "measured while busy", and nothing is called faster because of them alone.
- The output must be the same, or as near to the reference as before. The peak memory is written down too: a real saving at the same speed is worth keeping.

**Steps:**
- [x] Look first (sound models; the pictures and clips are below): one short run of every picture, clip and sound model that is on this PC, with the time per stage. *Why: the slow ones are found by measuring, not by guessing.*
- [x] Mark what is slower than it should be: a stage that takes much longer per calculation than the same kind of stage in another model here, a stage on one thread, work that is done twice, weights that are unpacked for every use, a slow transform. *Why: "slow" alone may just be a large model.*
- [x] Put the finds in order here: expected gain, how many models gain, risk. Existing open items are in [the diffusion performance plan](../4-performance/diffusion/diffusion-performance.md) and [the sound checklist](../4-performance/audio/080-tts-asr-gpu-residency-checklist.md); they are linked, not copied.
- [x] Do them one at a time, shared code before one model's own. Each gets its pairs, its output check and its tests; what does not gain is taken out again and written down as tried.
- [x] A table at the end: model, vanilla, tuned, ratio, memory, and whether the output is identical.

### What the look found (sound, 2026-12-27)

One run of each of 25 sound models with the number of busy threads over time, then a sampling profiler on those with long stretches on one thread. The PC has 8 cores and 16 threads.

| Find | Models | State |
|---|---|---|
| Weights are read by one thread under a lock, copied, and converted on the same thread | every safetensors model (sound, picture, clip); the same for unpacking GGUF tensors to FP32 | done |
| Whisper unpacks all of its half-precision weights to FP32 and then multiplies the stored ones | Whisper | done |
| The LSTM works through its numbers one by one, on one thread, one direction after the other | Kokoro, EnCodec (MusicGen, AudioGen, Bark) | done |
| The engine writes words on a pool of its own (8 threads that stay awake); the decoders of the sound models started a plain parallel loop hundreds of times per step | Whisper, Voxtral, Bark, Dia, Parler, Kyutai, Fish and others | done where it gains |
| Voxtral reads 3.6 GB of weights for every word, as fast as the memory allows, and most words are pauses | Voxtral | done: it guesses pauses |
| Nearly the whole first half on one thread: a table of 545 MB copied, two networks loaded one after the other; later the layer norms of its sound model, number by number | CosyVoice 2 | done |
| 4 of 16 threads busy in 581 s for 15 s of music (other programs were at work; 267 s without them) | ACE-Music | writing done; the sound model and the converter are not changed |
| Waits for the graphics chip nearly all the time | Orpheus | nothing to gain, see below |

Voxtral also stopped after 448 words, which is 36 s of sound, and dropped the rest without a word. The end of the sound ends it now.

### Measured (medians of alternating pairs, the same seed; "in all" has loading in it)

Vanilla is `cb5b16fd`, the revision with the five repaired voices and before this pass; tuned is `8967e8a1`. Three pairs each.

| Model | Vanilla, in all | Tuned, in all | | Peak memory | Same output? |
|---|---|---|---|---|---|
| Whisper large-v3 | 21.9 s | **12.4 s** | -44% | 9.7 to 4.0 GB | yes |
| Whisper base | 1.78 s | 1.55 s | -13% | 0.63 to 0.43 GB | yes |
| Kokoro | 3.18 s | **2.21 s** | -30% | 1.0 GB | no: rounding, 60 dB below the sound |
| Voxtral, 19 s of speech | 47.3 s | **35.5 s** | -25% | 9.5 to 7.8 GB | yes |
| Fish Speech | 28.8 s | 27.9 s | -3%, and 14% less processor time | 11.5 GB | yes |
| Parler | 12.2 s | **10.9 s** | -10% | 4.2 to 4.1 GB | yes |
| Kyutai | 14.9 s | 13.9 s | -7%, all of it loading | 6.3 to 6.2 GB | yes |
| Dia | 28.9 s | 27.1 s | -6%, and 12% less processor time | 6.4 to 6.3 GB | yes |
| VibeVoice 1.5B | 13.7 s | 13.3 s | -3% | 6.8 GB | yes |
| Bark | 17.8 s | 17.7 s | -1%, no real change | 4.2 GB | yes |
| VoxCPM2 | 13.5 s | 13.6 s | +1%, no real change | 5.3 GB | yes |

From Parler on, a run that another program overlapped was done again (`pair2.ps1`).

The second round (attention for a few queries, exact products of 8-bit weights, CosyVoice 2) against the same vanilla, three pairs each:

| Model | Vanilla, in all | Tuned, in all | | Peak memory | Same output? |
|---|---|---|---|---|---|
| CosyVoice 2, with a reference clip | 15.2 s | **13.9 s** | -9% | 3.8 to 3.4 GB | yes |
| Qwen3-TTS 0.6B | 5.1 s | 4.6 s | -10%, most of it loading | 4.3 GB | yes |
| Chatterbox Turbo | 11.4 s | 11.0 s | -3% | 2.2 GB | cannot be told, see below |
| MOSS-TTS Nano | 2.9 s | 2.9 s | no real change | 1.0 GB | yes |

ACE-Music, a song of 15 s with its score, one pair, against `8967e8a1` and not against vanilla:

| | Before | After | |
|---|---|---|---|
| Plan, score and music (the language model) | 162.8 s | **135.4 s** | -17% |
| Sound model, 15 steps on the processor | 56.0 s | 56.5 s | |
| Converter, on the integrated graphics | 44.5 s | 44.2 s | |
| In all | 266.5 s | **239.6 s** | -10%, the same output |

A song of 8 s without a score did not gain (109.8 and 112.2 s, one pair, measured before the exact products were changed).

What was changed for it:
- **Attention with one to four queries** no longer packs all the keys and values first: with one query the packing cost more than the product (0.18 to 0.49 of the time without it, 512 and 2048 keys). From about eight queries on, packing wins.
- **Exact products of 8-bit weights for one to four rows** unpack and multiply in one go: 12.1 to 8.0 ms for one row over 0.32 GB, about 40 GB/s, which is what the memory gives.
- **CosyVoice 2:** the table is read from the file on all threads, the two networks that read the reference clip run side by side, and the layer norms work on 32 frames at a time with the same sums in the same order (a test holds them to the old loops, bit for bit). Three pairs without the second of these gave -9% too (17.6 to 16.0 s, on a busier PC), so nearly all of the gain is the table and the layer norms.

**Orpheus is limited by the memory, not by waiting.** It reads 2.2 GB for every word. The processor writes 17.7 words a second, which is 39 GB/s. For a second of sound the integrated graphics take 5.5 s and the processor 4.8 s, two runs each; the two do not write the same words. The processor would be 13% quicker and keep every core busy for it, so the default stays.

### What the look found (pictures and clips, 2026-12-27)

One 512×512 picture with each of nine models (SD 1.5, SDXL Turbo, FLUX.2 Klein 4B, FLUX.3 Klein, Krea-2 Turbo, Mage-Flow, Chroma1 HD Flash, MOSS-Image, Ideogram 4.6), then the profiler on three. While they draw, all of them wait for the graphics chip, and that work has its own plans. What this pass changed for them is the reading of the files.

| Model | Vanilla, in all | Tuned, in all | | Same output? |
|---|---|---|---|---|
| Stable Diffusion 1.5, 4 steps | 12.1 s | 11.3 s | -7% | yes |
| Stable Audio 3 Small, 6 s of music | 13.2 s | 12.2 s | -8% | yes |
| Mage-Flow Turbo | 15.7 s | 15.7 s | no change | yes |
| FLUX.2 Klein 4B | 37.6 s | 37.6 s | no change | yes |
| SDXL Turbo, with its second pass | 36.9 s | 37.1 to 37.6 s | no change | yes |
| FastWan 2.2 5B, 9 pictures of 320×192 (two pairs) | 47.5 s | 44.9 s | no clear change: pairs 0.89 and 1.01 | **no: rounding, see below** |

Three pairs each where nothing else is said, memory the same. In its three pairs SDXL Turbo looked 1 to 3% slower; five builds in turn on a quiet PC showed no order (36.9 to 37.6 s in the second round, the first round falling from 39.8 to 37.3 s whatever the build).

**The clip is not the same, and why that is not a fault.** With the same seed FastWan now draws another clip. Putting builds and single changes back one by one led to one line: the product of one row with 8-bit weights adds up in four sums instead of one, and Wan's time steps go through it. Against the sum in double precision the new way is the closer one (worst error 1.1 to 1.9e-7, before 3.4 to 4.1e-7, values of about 0.3). As a check the old code got every value of that row moved by the smallest step a float has, up or down at random: the clip then differs from its own by 37 and 38 levels of 255 on average (two draws), and the new sum by 49. One value moved gives 2. So this model at this tiny size (far below what it was made for, and rough in every one of these clips) turns any rounding into another picture. Not checked: how much of that is left at its normal size.

That line is used by every picture model with 8-bit weights in a GGUF file; the ones in the table gave the same picture to the last bit. The pair script said "the same" for a single pair whatever came out; all saved pairs were compared again, and the clip was the only wrong one. ACE-Music's single pair is the same, song and score.

**Considered and not built: a larger pool of graphics buffers.** SDXL Turbo makes 14 GB of new buffers for one picture, which takes 3.8 s of 43, because the pool keeps 2 GB and the converter has buffers of up to 1 GB. The log of one run, replayed with other rules: at best (4 GB kept, a buffer of up to twice the size accepted) 7 GB less to make, about 3 s, for 2.4 GB more memory at the peak. That is a poor trade on a PC with little memory.

### Finds in order

| | Gain | Models | Risk |
|---|---|---|---|
| Files read and unpacked on all threads | up to 44% of a run, mostly less than 10% | all that read safetensors, and GGUF tensors that are unpacked | low: the same numbers |
| Whisper multiplies the stored weights only | in the row above | Whisper | low |
| One fast LSTM | Kokoro -30% | Kokoro, EnCodec | low: rounding |
| The pool for writing | -6 to -10% | Whisper, Voxtral, Dia, Parler, Fish, ACE-Music | low; taken out where it did not gain |
| Voxtral guesses pauses | -25% | Voxtral | medium: held to single steps by a test |
| Attention with few queries, exact 8-bit products | ACE-Music's words -17% | those that write word by word this way | low: rounding, which FastWan shows |
| CosyVoice 2's table and layer norms | -9% | CosyVoice 2, Chatterbox without ONNX | low: bit for bit |

Open, for another time: ACE-Music's sound model (56 s of 240) and its converter (44 s, limited by the graphics chip); Chatterbox's seed.

**Chatterbox ignores its seed for the sound.** Its ONNX decoder draws its own noise, so every run differs, in vanilla too. Open; not a matter of speed.

Voxtral on 56 s of speech (the same clip three times): vanilla stops after 448 words and loses the end, tuned writes all of it. In the part that both wrote, one comma differs. Reading four words at once is not the cause: a test with the real weights shows the digits of single steps. The rewritten decoder rounds differently from the old one (a table for the turning, the shared attention), which is the likely cause; it was not traced further.

Tried and taken out again, because it did not gain: the pool for writing in VibeVoice (3 and 23% slower), VoxCPM2 (1 and 6% slower), Kyutai (13 and 24% slower, then 5% faster), Bark (pairs from 2% faster to 27% slower), Qwen3-TTS, MOSS and Chatterbox (within the noise, and more processor time). MusicGen, AudioGen, XTTS and PersonaPlex have no checkpoint on this PC, so they were left alone.

## Results

The score is UTMOS, a prediction of how natural people find a clip (1 to 5). It sorts clips; it does not replace the owner's ear. Whisper small.en heard the right words unless it says so.

**The owner's verdict (2026-12-27):** "I'd say that all the models now sound much better!"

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

**Streaming was rough, and is not any more.** It made sound of one frame at a time with 8 earlier frames as context, and drifted from the whole clip after half a second: 3.46 for naturalness, where the whole clip of the same seed has 4.45. Four frames at a time with 32 of context give 4.46. The first four still come one by one. (Qwen3-TTS streams with 8 frames of context too; that is not checked yet.)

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

## Second round (2026-12-28): NeuTTS, F5-TTS and Dia's pace

The owner listened to every voice in Bullshark: "NeuTTS feels like it has an error", "F5 TTS has a slight wobble in her voice", "Dia is now great. It just rushes a smallest of touches".

### NeuTTS

- **It could run away.** One take of 68 ("Hello, how are you today?", nine speakers) was 25 s of "ooooo". The loop is the reference's, which has no guard either. Speech that has not ended after 4 s and a quarter of a second for each character is now stopped and drawn again, three times at most. That take (Greta, seed 7) is now 2.3 s long and right.
- **It waited up to 1.7 s before the first word, and often stopped on the last sound.** Silence is cut to 0.2 s, and the last sound is whole with a short silence after it, as for Dia and Bark.
- Checked: all nine speakers, seed 7, right by Whisper medium.
- Still there: now and then it adds a word of its own after the text (one of three introductions). Another seed helps.

### F5-TTS

- **The wobble came from the clip it copied**, 2.2 s of MOSS-TTS-Nano. With 7 s of Kokoro the pitch swings half as much (51 cents against 107, one sentence) and the predicted naturalness goes from 3.34 to 4.43; twice the steps with the old clip gave 3.78. The owner: "worked super well!!!"
- **A quiet clip is raised to the makers' level** (`target_rms` 0.1 in `utils_infer.py`) before it is copied, and the speech is turned down again, by half at most: the voice of a very quiet clip could hardly be heard before (-45 dB on average, now -24). It is raised before the silence around the words is trimmed. The other way round, the trim cut into quiet speech and the voice came out shrill (3.96).
- **A long text was squeezed.** Clip and speech together were cut to 2,048 frames (21.8 s), whatever the text. It is now said in pieces that fit, as the makers do. A clip of more than 19 s is refused.
- Not taken over from the makers: a full stop after a transcript without one, and the slower pace for texts under 10 characters.

| "Wow, that was a wonderful surprise! I can't believe we made it.", 16 steps | Before | Now |
|---|---|---|
| Kokoro's clip, seed 42 | 4.43 | 4.50 |
| The same clip 20 dB quieter, seed 42 | 4.37 | 4.49 |
| The same, seed 7 | 3.79 | 4.52 |
| A text of 275 characters: length | 15.3 s | 20.6 s, every word right in both |


### Dia

- **Most lines are hurried**, long ones too: 19 to 24 characters a second, where Kokoro takes 17 to 19. They are made slower at the same pitch (`SpeechPace.Stretch`), towards 17 characters a second and by 12% at most. The owner chose 12% by ear out of three.
- It costs nothing that the score can see: five clips average 4.19 with it and 4.22 without (ffmpeg's `atempo`: 4.22).
