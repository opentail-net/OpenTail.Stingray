# Models to take over from ComfyUI's list

Owner's request of 2026-12-24: look through what ComfyUI covers for pictures, video and music, leave out old and disused models, download the good ones and adopt them.
**Order (owner):** Mage-Flow Turbo, MiniMax-H3-Image, MOSS-Image, then the rest. Files go to `F:\_models\diffusion\<model>\`.

Nothing below is built yet unless its box is ticked.

## The owner's decision (2026-12-25)

- **Admitted:** SeedVR2 ("good", the recommended enlarger), MOSS-Image ("impressive", for photos) and Ideogram 4.6 with the 2-step add-on ("great for" the examples shown: signs, menus, posters).
- **Admitted the same evening:** YuE2 (for whole songs) and ACE-Music (for short pieces): "both awesome really now", "yes, put YuE2 and ACE-Music on the approved list". At first the voice was "not crystal clear"; that turned out to be the style asked for and not our engine (V1 below).
- [x] V1. **Why is the singing not crystal clear?** (2026-12-25; YuE2, 30 seconds each unless noted, 32 steps.) "Clarity" is the level of 2 to 5 kHz against the whole sound.

  | Song | Clarity | Words, by Whisper medium |
  |---|---|---|
  | The makers' example "tonight-awake", their own recording, first 50 s | -10.4 dB | not tried (Mandarin) |
  | The same style, lyrics and seed on our engine, 50 s | -11.0 dB | not tried |
  | Harbour song, "warm acoustic folk song, female voice, fingerpicked guitar, gentle" (Y6, 2 minutes) | -23.5 dB | nearly all right |
  | Harbour, "acoustic pop, crystal clear bright female lead vocal, close-up, crisp diction ...", seed 7 | -20.0 dB | "girls" for "gulls" |
  | The same, seed 12300 | about -20 dB | "girls" for "gulls", "roll", "type", "time" |
  | **Harbour, "City Pop, upbeat, danceable, groovy bass, electric guitar, synth, energetic, joyful, bright female lead vocal"**, seed 7 | **-11.4 dB** | every word it wrote right |
  | The same with the whole lyrics, 1:47 | -14.4 dB | most lines right; "waves are crawling" for "gulls are calling", "mountain sings" for "lantern swings", once "grow" for "row" |
  | ACE-Music, the "crystal clear" prompt, seed 7 | -24.4 dB | nothing understood |
  | **ACE-Music, the City Pop prompt**, the same lyrics and seed (2026-12-26) | **-12.4 dB** | most lines right; "girls" for "gulls", "roll" for "row", "over the foam" misheard |

  - So it is not our engine: with the makers' prompt we are as clear as they are, our sampling values and steps are the ones in their `yue2_generation_config.json`, and the converter in our file has the numbers of the one they recommend (`YuE2-Vae`; compared on eight tensors, the older `YuE2-Vae-legacy` differs).
  - It is the style: a quiet acoustic song stays mellow, guitar and voice alike, whatever the prompt says about the voice; a full band comes out crisper, with both models, though not every word is clear. Three full-band songs so far, the same lyrics and seed.
- [x] The server draws with MOSS-Image and Ideogram (2026-12-25), with the add-on for fewer steps when it lies beside the model. One picture each, 256x256, integrated GPU, beside a small chat model: the same as `stingray image`'s, byte for byte; 31 and 20 s with loading.
- SeedVR2 stays with the command line: OpenAI's routes have none for enlarging.
- [ ] The three have no times on the processor.

## Recommendation on admission (2026-12-25, before the decision above)

All seven are built and match their references. Times: this PC's integrated graphics, 512x512, whole run with loading. For comparison, Krea-2 Turbo took 100 to 104 s in the same afternoon.
Samples to look at and listen to: `F:\_models\diffusion\samples-for-review-2026-12-25\`.

| Model | Advice | Why |
|---|---|---|
| Mage-Flow Turbo and Edit Turbo | already admitted | quick preview and quick editor (owner, 2026-12-25) |
| MiniMax-H3-Image | leave as decided | runs, but not recommended (owner, 2026-12-25); 52 s, 12.9 GB |
| SeedVR2 3B | **admit, and recommend it for enlarging** | clearly better than Real-ESRGAN on the same picture in about the same time and memory; works after every picture model. It does not repair a warped face |
| MOSS-Image, with its add-on for 8 steps | **admit, for photos on a PC with little memory** | 71 to 84 s and 5.7 GB, so quicker than Krea-2 Turbo; people, hands and lettering are right. Not for watercolour. The add-on's makers call it work in progress |
| Ideogram 4.6, with the add-on for 2 steps | **admit, for signs, menus and posters** (changed on 2026-12-25 after I7; before: supported, not recommended) | 33 to 35 s, a third of Krea-2 Turbo's time, and 147 s at 1024x1024; 8.4 GB. Lettering right except very small print at 512x512. Weak at the number and ages of people. Of two edits, one changed the wrong thing, so it is not an editor to recommend. The add-on is a community file |
| YuE2 3B | the owner's ear decides (**admitted**); if yes, for whole songs | a whole song with verses, choruses and an ending, words clear to Whisper; 17 minutes for 2 minutes of music, 13.9 GB |
| ACE-Music V1 Flash | the owner's ear decides (**admitted**); if yes, for short pieces | words clear to Whisper; 30 seconds in 5 to 6 minutes, 10.2 GB. It did not keep the tempo asked for |

Small samples: one or two seeds for a prompt and one to three pieces of music per model, judged by eye by the assistant, the songs only through Whisper and their spectrum.

## How they were chosen

ComfyUI's `comfy/supported_models.py` (0.50.0, commit `934c2c6`) has 116 classes, 55 of them families of their own. Downloads are Hugging Face's figure for the last 30 days, read on 2026-12-24.

| # | Model | Downloads | Transformer | Prompt reader | Picture or sound converter | Steps |
|---|---|---|---|---|---|---|
| 1 | Mage-Flow Turbo, and Edit Turbo (Microsoft) | 146 K | 12 of Qwen-Image's blocks, 8.2 GB BF16 | Qwen3-VL 4B: **have** (Krea-2's) | Mage-VAE, 0.3 GB: new | 4 |
| 2 | MiniMax-H3-Image, draws and edits | 5.3 M, GGUF 948 K | 12.7 GB Q4_K_M | Qwen3-VL 32B, or the 4B we **have** with P-H3's text connector (0.3 GB) | its own, 1.2 GB: new | 6, fixed noise levels |
| 3 | MOSS-Image SFT | 5.2 M, GGUF 479 K | 42 blocks of 3072, 3.2 GB Q4_K_M | Qwen3.5 9B: engine **has** the architecture | FLUX.2's: **have** | 50 guided by its makers, 20 in stable-diffusion.cpp's script; 8 unguided with a community add-on that calls itself work in progress |
| 4 | Ideogram 4.6 dev, draws and edits | 569 K | 5.8 GB Q4_K_M | Qwen3-VL 8B: **have** | FLUX.2's: **have** | 12 |
| 5 | SeedVR2 3B, enlarges and sharpens | 1.8 M | 6.8 GB FP16 | none | its own: new | not read yet |
| 6 | YuE2 3B, songs | 244 K, GGUFs 591 K and 253 K | 7.8 GB BF16, all in one file | in the file | in the file | not read yet |
| 7 | ACE-Music V1 Flash, songs | 198 K, GGUF 166 K | 6.8 GB Q8_0, all in one file | in the file | in the file | not read yet |

**Left out**
- Chroma: left out here as "older, and little used now", which was wrong (Chroma1-HD: about 353,000 downloads in 30 days, 2026-12-26). It has [its own plan](2026-12-26-chroma1-port-plan.md).
- HiDream, Lumina 2, OmniGen2, Hunyuan Image 2.1, Mochi, CogVideoX: older, and little used now.
- FLUX.1 Kontext, Qwen-Image-Edit 2509 and 2511: the editors we have are newer.
- MiniMax H3 (video with sound, 38 M downloads): video is out of scope for now (owner). A foundation from 2026-10-03 is in `src/OpenTail.Stingray.Diffusion/MiniMaxH3`; it was never run on real weights.
- Ming-Image: uses Z-Image's blocks, but its prompt reader is 12.8 GB or more.

**Beside the models:** add-ons (LoRA) for the newer families. One collection for Krea-2 had 1.4 M downloads, one for Z-Image 536 K. Krea-2 comes first; the work is tracked in the [picture model plan](../4-performance/diffusion/2026-12-23-picture-model-comparison-plan.md).

## Contracts this must satisfy

- `IDiffusionPipeline.Generate(ImageGenerationRequest)`: writes the picture to `OutputPath`; `Steps` of -1 and `Guidance` of 1 mean "the model's own default"; reports `Progress` and `StatusCallback`; honours `Upscaler`. A field the family cannot use (`InitImagePath`, `MaskImagePath`, `ControlImagePath`) must be refused before the run, not ignored.
- `ImageCommand.RunNative` picks the family by file name, in a fixed order that ends in FLUX.1. A new family needs its own test there, and `ReadsInitImage`, `DrawsTwice` and `UnusableOptions` must give the right answer for it.
- `IWeightLoader`: weights stay as the file has them and are read when needed; `ReleasePages` gives the file's pages back.
- On a graphics chip: the blocks go up only when they fit (`QuantizedGpuUpload.BlocksFitOn`), otherwise the processor does the work and the status line says so.
- Models are loaded one after another, so that the prompt reader is gone before the transformer is read.
- Prompt ids must equal the reference's before any picture is compared.

## Each model is done when

1. Its prompt ids, one transformer pass and its converter match a reference on the same input, and the numbers are written here.
2. Four pictures (fisherman with a sign, three bottles, hands, a group of people) are looked at beside stable-diffusion.cpp's and our best models'.
3. It is timed on the chip and the processor with files in memory, with peak memory.
4. Fast tests on small made-up weights are in `Tests.Diffusion`; a command is in the download guide and its picture in `scripts/check-images.ps1`.
5. A speed pass and a pass for duplicate code are done.
6. The owner has seen the pictures and said whether it is admitted. STATUS, README and stars follow after that.

**Reference.** ComfyUI's source is in `C:\Git-Public\example\ComfyUI` (read only, not installed). Our checkout of stable-diffusion.cpp (upstream `de298c2`, 2026-08-12, with our own switches for writing numbers out) has `mage_flow.hpp` and `minimax_h3.hpp`, but no `moss_image.hpp`. (Corrected 2026-12-25: this said `3c7d6a5`, a local commit on top that only changes notes.) Upstream of 2026-12-25 (`0a45f1e`) reads MiniMax-H3-Image, MOSS-Image, Ideogram 4.6, SeedVR2, FLUX.3 and Qwen-Image 2.1 too; it is built outside the repository since that day and is the reference for the models below.
- [x] R1. The `sd-cli.exe` built there was from 2026-09-27, older than the checkout; a current one is built outside the repository (Release, Vulkan, no BLAS). **For comparing numbers it is run with `GGML_VK_DISABLE_F16=1`:** with half precision, its default, one step of the first Qwen-Image is 3% too large, and its processor run rounds the inputs of products to 8 bits (0.996 from its own graphics path).

## Downloads

- [x] D1. 19 files, 69.1 GB, each checked against the checksum on its page. Done 2026-12-24, 23:38.

## 1. Mage-Flow Turbo

Read in ComfyUI's `ldm/mage_flow/model.py`, `ldm/mage_flow/vae.py` and `text_encoders/mage_flow.py`.

**The same as our Qwen-Image:** the block (24 heads of 128, 3072 wide), the rotation's axes 16, 56, 56, the time embedding, the last layer, and the prompt template with its 34 dropped tokens.

**Different**
- One token per latent cell (128 channels at 1/16 of the size); Qwen-Image packs 2x2 cells of 16 channels.
- Prompt tokens are not rotated (position 0). Qwen-Image counts them up from half the picture's longer side.
- Picture positions start at `-(n - n / 2)`, which differs from Qwen-Image for odd sizes.
- The prompt is the last layer *after* the final norm, 2560 wide. Krea-2 reads twelve layers before it.
- The time and the table of its frequencies are rounded to BF16, as the model was trained that way.
- Noise levels: shift 6, four Euler steps, no guidance.

Steps
- [x] M1. (Done 2026-12-24. The comparison also found two faults in the first Qwen-Image, see [STATUS](../STATUS.md).) Read our `QwenImageModel` against this list. Its sizes are constants (`InChannels` 64, `ContextDim` 3584, `PatchSize` 2): make them parameters, so that both models share one block on both devices. Qwen-Image's pictures must not change.
- [x] M2. Prompt states against the reference, "a red apple on a wooden table": 12 tokens in both, cosine 0.9974 to 0.9996 each. (Both read a Q4_K_M file; the rest is their rounding.)
- [x] M3. One pass of the transformer from the reference's noise and prompt states, 256x256: **relative L2 0.0024 on the processor, 0.0069 on the chip** (`MageFlowRealWeightsTests.OneStep_MatchesTheReference`). The reference needs `--type f32` and `GGML_VK_DISABLE_F16=1` for this; its default is 1.5% off at 32 bits and draws grey noise at half precision on the Radeon 5700G.
  - **Found on the way:** this model's numbers are very large (up to 8e8 between blocks, 1e5 in the attention's values). Our attention kept values at half precision (at most 65,504) and overflowed from the sixth block on. Values are now stored divided by 16, and tiles with still larger ones go to the full-precision program. This holds for every model with heads of 64 or 128; test: `MultiHeadAttentionTiledGpuParityTests.ValuesOfAnySize_MatchCpuReference`.
- [x] M4. (Encoder and decoder: a photo there and back, 32.5 dB. The decoder also gives clean pictures from the transformer.) Mage-VAE, decoder: a small decoder (three residual blocks, two attention layers in windows of 32), 21 convolution blocks modulated at time 0, then a small network per 16x16 patch. One pass, no noise.
- [x] M5. (Done 2026-12-25; 512x512 on a quiet PC: chip 15.2 and 19.0 s, 8.3 GB; processor 34.3 to 41.1 s, 8.3 GB.) Pipeline, command line, tests, pictures, times. **First pictures 2026-12-24**, before any speed work, one run each with downloads running, files in memory, with loading, on the chip:

  | Prompt | Size | Seed | Time | Peak memory | Seen |
  |---|---|---|---|---|---|
  | Fisherman with the sign OPEN | 512x512 | 42 | 16.2 s | 8.1 GB | Letters, face, beard and boat right; both hands hold the sign |
  | Pianist's hands | 512x512 | 42 | 15.3 s | 8.1 GB | Natural, fingers right |
  | Three bottles, two lemons | 512x512 | 42, 43 | 15.8, 15.4 s | 8.2 GB | Two bottles both times; one and two lemons |
  | Six friends at a campfire | 512x512 | 42, 43 | 15.2, 15.3 s | 8.2 GB | Faces very good; four friends both times |
  | Bottles; friends | 1024x1024 | 42 | 48.8, 48.2 s | 9.2 GB | Two bottles, two lemons; five friends, faces very good |

  **It does not count.** Nor does it in stable-diffusion.cpp at full precision (two bottles, two lemons, five friends), so this is the model. That program took 37.3, 37.2 and 38.4 s for bottles, friends and fisherman at 512x512 the same evening (`GGML_VK_DISABLE_F16=1`; at its default, 36 s, the pictures are noise).
- [x] M5a. **Can its counting be helped?** (2026-12-25, owner's questions; 512x512, bottles, four seeds for each row, counted by eye. Guidance was tried in a copy of the code outside the repository.)

  | | Three bottles | Two lemons | Time |
  |---|---|---|---|
  | Ordinary prompt | 0 of 4 | 3 of 4 | 16 s |
  | Guidance 2; guidance 3 | 0 of 4; 0 of 4 | 4 of 4; 4 of 4 | 26 s |
  | Number spelled out ("exactly three ...: a first bottle, a second bottle and a third bottle") | 3 of 4 | 4 of 4 | 16 s |
  | The same with guidance 2 | 3 of 4 | 4 of 4 | 26 s |
  | `(three)`; `((three green glass bottles:1.5))` | 0 of 4; 0 of 4 | 3 of 4; 3 of 4 | 16 s |

  Eight steps instead of four: two bottles, twice. **Guidance is not kept:** it costs 10 s, makes the colours harsher and does not add the bottle.
  - **A loop** (Qwen3-VL 4B spells the prompt out, Mage-Flow draws, Qwen3-VL counts, the next seed if it is wrong, four tries), five new scenes: people on a bench, boats with ducks and candles came out right, after 37, 37 and 93 s;
    five apples and two cats with a dog never did (117 and 123 s). The ordinary prompt got people and boats right too, so the loop won one scene of five.
  - **Its eye is good:** Qwen3-VL's verdict, right or wrong, was correct for all 51 pictures (about 12 s each with loading). Twice it said eight candles where there are seven.
  - **Acting on what it sees:** Edit Turbo, told to add a cat, did so in both tries (30 s); told to go from three or four apples to five, it did not. Krea-2 Turbo drew cats and apples right at the first try (99 and 97 s).
  - **Built (2026-12-25): `--check`, and `--redraw-with <model>`**, which hands the prompt to the other model when a number is wrong. Three bottles and two lemons, 512x512, seed 42, one run: Mage-Flow 29 s, check 12 s ("bottles 2 instead of 3"), Krea-2 99 s,
    check 10 s ("bottles 3, lemons 2"); 150.2 s in all, 9.4 GB. Its count was right for all ten pictures looked at by eye. For "a lighthouse in a storm" it asked for one lighthouse and one storm, so a prompt that asks for no more than one of anything is not checked.
- [x] M6. Edit Turbo: the converter's encoder, given pictures as extra tokens with a frame index of 1 and up, and the prompt reader with its eyes. Our Qwen-Image 2.1 editor already does the last two for its own model.
  **Built and tried 2026-12-25; admitted by the owner the same day as the quick editor, with Qwen-Image 2.1 Turbo staying the recommended one.** Not done: a comparison with the reference in numbers (the owner wants no C++ runs for now). Seed 42, integrated GPU, with loading, PC in use, one run each, judged by eye:

  | Asked for | Result | Time |
  |---|---|---|
  | The red apple green, all else the same | Done; the apple is a little larger and further right. Qwen-Image 2.1 and Klein keep its place | 37.9 s |
  | The boat blue, the sign CLOSED | Both boats blue, letters right, the plank still wood (Qwen-Image 2.1 painted it blue). One mast stayed red | 34.6 s |
  | A snowy winter evening, lights in the boats, man and sign the same | All of it; the same boats, as Qwen-Image 2.1 keeps them and Klein does not | 34.9 s |
  | Red woolly hats for four friends, faces the same | Four hats; the same people, but their expressions changed a little | 33.7 s |
  | The same at 1024x1024, five friends | Five hats, faces, clothes and fire the same | 123.5 s, 10.6 GB |
  | Remove the lemon at the back | **Both lemons are gone** | 33.5 s |
  | Remove one of the two lemons and keep the other one | One is left, all else the same | 31.8 s |
  | A mountain lake instead of the harbour, man and sign the same | As asked; the man, his hands and the sign unchanged | 31.0 s |
  | A pencil drawing of it | As asked, the letters right | 31.3 s |
  | Its own 768x512 street: the car yellow, the street wet from rain | Both, with the car mirrored in the wet road; the houses the same | 42.1 s, 9.0 GB |
  | On its own pictures: blue boat and CLOSED; a snowy day; a watercolour | As asked, with a fur hood and orange hills that nobody asked for | 38.7, 29.2, 29.7 s |
  | Add a cat; from four apples to five | The cat twice out of two; the apples not | about 30 s |

  8.6 to 8.7 GB at the peak for 512x512. The apple again after the fix below, files in memory, the PC in light use: 33.3 s on the integrated GPU (48.6 s the first time, with the files still to be read) and 74.0 s on the
  processor (9.0 GB), the same picture by eye. For comparison (2026-12-24, quiet PC): Klein 4B 63.5 to 67.3 s, Qwen-Image 2.1 Turbo 118.7 s; at 1024x1024 264.5 and 590.3 s.
  - [x] **An edit did not come out the same twice (found and fixed 2026-12-25).** The seed is mixed with the given picture, and for about half of all pictures that gave a number below 0, which means a random seed. Qwen-Image 2.1's editor
    had the same fault: the fisherman's edits on the samples page were not touched by it, the green apple was. Test: `AnEditsNoise_IsRandomOnlyWhenAskedFor`.
- [x] M7. **Owner, 2026-12-25: Turbo is admitted, with the caveat that it is a "quick preview" model** ("Water colour is good"). The reasons are on the [samples page](../diffusion-samples/README.md#mage-flow-turbo-a-quick-preview). Speed pass done, duplicate code done (below). **Speed, 2026-12-24**, friends at 512x512, seed 42, old and new program in turn, downloads running:

  | | Three runs | Middle | Peak memory |
  |---|---|---|---|
  | Before | 17.8, 17.6, 17.6 s | 17.6 s | 8.1 to 8.2 GB |
  | Blocks placed while the chip draws; decoding while the transformer's memory is given back | 15.7, 15.6, 15.3 s | 15.6 s | 8.3 GB |

  The picture is the same. Splitting the wide middle layer into squares, which helps the 4-bit files, gained nothing at half precision (8.4 s of chip work against 8.2 s) and was taken out again.

  The attention fix touches every model, so all 17 check pictures were drawn again: 16 match the stored ones (28.7 dB or more). SDXL base (20 steps with guidance) drew another fox, 18.6 dB. The build from
  before the fix still draws the stored one (41 dB), so the fix is the cause: values are rounded elsewhere, and many guided steps make that visible. Both pictures are good; the new one is now stored.

  **Duplicate code, 2026-12-25.** Mage-Flow, Krea-2, FLUX.3 Klein and Qwen-Image 2.1 now share the loop over the steps (`EulerFlowScheduler.FromLevels`, which also counts and times their steps for telemetry; before, these four were
  missing there), the guidance formula, the turning of rows into planes, and the whole frame of their commands: finding the reader, converter and eye, the notes, the heading, loading, one error line (`ImageCommand.Shared.cs`). Krea-2's own
  packing of the latent was the shared one written again. Left as they are: opening the prompt reader (four lines in three places; a class for it would be longer) and Mage-Flow's converter, which shares nothing more with the others.
  Old and new program, same prompt and seed, 256x256: the pictures of Mage-Flow, Krea-2 Turbo and Raw, FLUX.3 quick, slow and with the add-on, and Qwen-Image 2.1 are the same byte for byte.
  New for users: Qwen-Image 2.1 finds its reader and converter beside the model, as the other three did.

## 2. MiniMax-H3-Image

Same family as the video model whose sizes the [older plan](2026-10-03-minimax-h3-port-plan.md) lists, with its own converter. Euler, six steps at the levels 1, 0.96752, 0.88755, 0.75, 0.53277, 0.23201, 0.
**Off hold since 2026-12-25 (owner), together with models 3 to 7.** It was on hold for a few hours that day.
- [x] H1. Read (2026-12-25): stable-diffusion.cpp's `minimax_h3.hpp`, `minimax_h3_vae.hpp`, `ph3_image_connector.hpp`, the prompt's part of `llm_conditioner.cpp`, `tiling.cpp`.
  - The picture model gets code of its own, `MiniMaxH3Image/`. The foundation in `MiniMaxH3/` is for video, and it differs in ways that matter: the kinds of rows in another order (here picture, text, sound),
    time scaled to 1000 (here 1 - level, on a table of 1025 points), no refiner for the prompt, scalar products. It stays untouched: video is out of scope, and it is not this task's to delete.
  - The transformer (50 blocks), the refiner (2) and the converter (24) are one kind of block: RMS norms, one joint product for queries, keys and values, a gated MLP, a weight on each result.
    So there is one block for the processor and one for the chip (`GatedBlocks/`, first called `H3Blocks`), used by all three.
  - Rotation: the first half of the rotated values is paired with the second half, and a quarter of each head (in the converter half) is not rotated. Our chip operation turns neighbours.
    No new shader: the rows of the query and key matrices are reordered while they go up, which leaves their products as they are.
  - The converter knows only squares of 256x256 pixels. The reference always works in tiles of that size, a quarter overlapping, and so do we.
  - The prompt is read as it is, without a template.
- [x] H2. The GGUF holds them: `final_layer.video_out` has 576 outputs, six times 96. No tensors for sound.
- [x] H3. Memory and time. The code for the whole was there already, so whole pictures were timed (2026-12-25, quiet PC, six steps, with loading; one run each):

  | Size, where | Time | Peak memory |
  |---|---|---|
  | 512x512, integrated GPU | 51.9, 51.9, 52.3, 52.6 and 52.7 s (five prompts) | 12.9 GB |
  | 1024x1024, integrated GPU | 160.1 and 160.2 s (two prompts) | 13.1 GB |
  | 512x512, processor | 126.7 s | 12.4 GB, of which 0.7 GB its own (the rest is the file) |

  For scale, Krea-2 Turbo needs 427 to 433 s at 1024x1024 on the same chip.
- [x] H4. Prompt states with the 4B reader and the connector, transformer, converter, each against the reference (2026-12-25, `H3ImageRealWeightsTests`; "a red apple on a wooden table", 256x256, seed 42):
  - Prompt: 7 tokens in both, relative L2 0.0005, each token's cosine at least 0.9999.
  - First step from the reference's noise and prompt states: relative L2 under 0.0001 on the processor, 0.0045 on the chip.
  - Converter, from the reference's last latent: 0.23 of 255 off on average on both, where the reference's picture is rounded to whole numbers.
  - **At 256x256 the reference's own picture is broken**, squares that do not belong together, so this size is only good for comparing numbers.
- [x] H5. Pictures with the small reader (2026-12-25, the four standard prompts, seed 42, judged by eye). Its makers' reader is 32B (15.7 GB or more) and was not tried.
  - Good: the sign says OPEN in all three pictures of the fisherman, the watercolour, the light; at 1024x1024 the faces and hands of the people in front.
  - Weak: four or five friends where six were asked for; at 512x512 their faces are warped; the menu has "TEA 1.90" for 1.80 and a line that makes no sense, and the cup of tea is missing.
  - Made for 1024x1024 and up, it seems: 512x512 is the smallest size worth using, and 256x256 comes out broken in the reference too.
- [x] H6. Editing (2026-12-25), one picture or several, with the same file. Each given picture goes in twice: Qwen3-VL's eye shows it to the prompt reader ("Picture 1: ..."), and the converter's encoder gives the transformer its latent
  as rows between the prompt and the new picture, at time 0.999 with a trace of noise. In the prompt, the picture's places take the pictures' modulation and not the words'.
  - Against the reference ("Edit <Picture 1>. Make the apple green."): the encoder's estimate has relative L2 under 0.0001; the 82 prompt states a cosine of at least 0.998; the first step from the picture and the words on 0.025
    (cosine 0.9997), the latent after six steps 0.023, at 512x512 as well, where the picture is read in overlapping squares. The reference's run had no trace of noise. By eye the two green apples are the same.
  - The encoder's result is a draw around its estimate, as in both programs. It hardly matters: the spread is 0.018 on average.
  - **The reference enlarges a given picture to at least 1024 pixels on its shorter side; we take it at the size that is drawn**, as our other editors do. Our times below are for that.
  - Seed 42, 512x512, integrated GPU, with loading, quiet PC, one run each, judged by eye, with the pictures and words Mage-Flow Edit Turbo was judged on:

  | Asked for | Result | Time |
  |---|---|---|
  | The red apple green, all else the same | As asked, in its place, a little rounder | 135.7 s |
  | The boat blue, the sign CLOSED | Both boats blue, letters right, but the plank painted blue too, as Qwen-Image 2.1 did | 132.3 s |
  | A snowy winter evening, lights in the boats, man and sign the same | As asked | 133.3 s |
  | A mountain lake instead of the harbour, man and sign the same | As asked | 132.3 s |
  | A pencil drawing of it | As asked, the letters right | 132.1 s |
  | Red woolly hats for four friends, faces the same | Four hats, rather large; poses, clothes and fire the same | 133.2 s |
  | Remove one of the two lemons and keep the other one | As asked, all else the same | 132.6 s |

  13.6 to 13.7 GB at the peak. For comparison: Mage-Flow Edit Turbo about 33 s, Klein 4B 63.5 to 67.3 s, Qwen-Image 2.1 Turbo 118.7 s.
  - **Tried and dropped: showing the prompt reader a smaller copy** (longer side 384, as Mage-Flow does). 112.9 to 118.7 s in place of 132.3 to 133.2 s, but one edit of four failed: the lemon stayed.
- [x] H7. The owner's word (2026-12-25): "compatibility, but not "OpenTail Approved" with this checkpoint." In the lists of supported models since then, and in the server, for drawing and for editing. Not on the approved list.
- [x] H8. Duplicate code (2026-12-25): the blocks, the cutting into squares and the uploads are shared with MOSS-Image, SeedVR2 and YuE2. Speed: the chip is at work for 95% of a run at 1024x1024, nearly all of it in the blocks. Not looked into further, as the model is there for compatibility only.

## 3. MOSS-Image

**Read on 2026-12-25** (ComfyUI `ldm/moss_image/model.py`, `text_encoders/moss_image.py`, `supported_models.py`; stable-diffusion.cpp `docs/models/moss_image.md` and its scripts):

- Prompt: Qwen3.5 9B (32 layers, 4096 wide), last layer after the final norm, all tokens of `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`. The empty prompt goes through the same template for guidance.
- 42 blocks of 3072 (24 heads of 128, MLP 8192), the block of MiniMax-H3-Image but for four things: one modulation shared by all blocks, queries, keys and values in files of their own, a gate `4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)`
  (SiTU) in place of SiLU, with the gate in the second half, and positions on four axes of 32 values each (reference picture, order, row, column; frequency base 10000, rows and columns counted from the middle).
- The rows are the picture first (16x16 pixels each, 128 values, FLUX.2's converter), then the prompt, which first goes through a projection and two blocks of its own with biases. The picture's order number is the prompt's length.
- Euler with shift 5, 20 steps, guidance 3. For the empty prompt stable-diffusion.cpp leaves out block 22 (its script says `skip_layers = [22]`); ComfyUI's code for the model does not mention it.
- **The add-on for 8 steps is simpler than thought.** Its page now says to load `lora.safetensors` at strength 1 like any other add-on; the sampler of its own, the replaced time embedding and the warning about BF16 stand under "deprecated, ignore this section".
  It calls itself work in progress, and was trained on prompts written as JSON scene descriptions.
- Changing pictures needs a further add-on, which is here (`moss_image_edit_lora_rank_64_bf16.safetensors`), and Qwen3.5 9B's mmproj file, which is not.

- [x] O1. Prompt states (2026-12-25): our own engine for Qwen3.5 now gives every token's state after the final norm (`HybridGdnForwardPass.ExtractHiddenStates`). The prompt's 17 tokens and the empty prompt's 10 have a cosine of at least
  0.998 with the reference's, relative L2 0.029 and 0.039; the reference's own two backends are 0.032 and 0.045 apart. 5.9 s with loading, on the processor.
- [x] O2. Transformer and FLUX.2's converter (2026-12-25). It is made of the shared `GatedBlocks/`, which learned the SiTU gate, products of their own for queries, keys and values, and leaving a block out.
  - One step from the reference's noise and prompt states, prompt and empty prompt: relative L2 0.0003 on the processor, 0.0010 and 0.0005 on the chip.
  - **That holds for the reference at full precision.** As it comes, it is 1.2 to 1.8% away from us: it joins queries, keys and values into one matrix stored as Q4_K, though 21 of the file's 42 blocks have the values as Q6_K, and it
    rounds what goes into BF16 layers to BF16. With `tensor_type_rules` for both, the two programs agree to 0.00000 after every block tried. We read the file as it is.
  - The time goes in as 1000 times the noise level. ComfyUI's code does not show it: its helper for the embedding multiplies.
  - Its 20 noise levels end at 0.005, so its last step does next to nothing. Ours are the even ones shifted by 5, as for our other models, and end at 0.208.
- [x] O2b. Pictures (2026-12-25): Q4_K_M, 512x512, 20 guided steps, seed 42, on the integrated GPU, whole run with loading.

  | Prompt | Time | Peak memory | By eye |
  |---|---|---|---|
  | Fisherman with an OPEN sign | 270.4 s | 5.6 to 5.7 GB for all four | The word is right, face and hands natural |
  | Six friends | 267.2 s | | All six there |
  | Watercolour | 268.2 s | | Real watercolour, with the village, the river and the bridge |
  | Menu | 270.0 s | | All three prices right (4.50, 2.00, 1.80); a garbled scribble at the top and the bottom |

  The GPU was busy 95 to 96% of the time.
- [x] O3. The add-on for 8 steps (2026-12-25), through the same code as other add-ons, without guidance, kept apart from the packed weights. `--turbo <8-steps/lora.safetensors>` sets the 8 steps and turns guidance off.
- [x] O4. 8 steps against 20 guided ones (2026-12-25), the same four prompts, 512x512, seed 42, integrated GPU, whole run with loading: **70.6 to 84.3 s** against 267 to 270 s, 5.7 GB both ways.
  - By eye the 8 steps are as good or better for photos: the word, face and hands of the fisherman, all six friends, and all three prices are right, with less scribble on the menu.
  - They are worse for watercolour: strong colours and hard edges, more like a printed illustration. The 20 steps give a real watercolour.
  - 1024x1024 in 8 steps: 322.9 s, 5.8 GB, one run; the picture is right and natural.
  - Counting, 8 steps, 71.6 to 82.0 s each, seeds 42 and 43: five apples right twice, two cats and a dog right twice. Three bottles and three lemons were right for only one of the two in each picture: four bottles with seed 42, a cut fourth lemon with seed 43.
- Not built: changing pictures. It needs 20 guided steps (over four minutes at 512x512 before the given picture's own rows), an add-on, and the eye of Qwen3.5 9B; Qwen-Image 2.1 Turbo and Mage-Flow Edit Turbo cover it.

## 4. Ideogram 4.6

- [x] I1. Read (2026-12-25; stable-diffusion.cpp `0a45f1e` and ComfyUI's `ldm/ideogram4/model.py`): 34 blocks of 4608 with 18 heads of 256 and an MLP of 12288, the shared `GatedBlocks/` again; the prompt is read by Qwen3-VL 8B, whose states after 13 of its
  layers go in side by side; FLUX.2's converter. 12 steps without guidance.
- [x] I2. Against the reference on the real weights (`IdeogramRealWeightsTests`), relative L2: prompt states 0.0046, one step 0.0017 on the processor and 0.0047 on the chip.
- [x] I3. The chip needed two things. Heads of 256 had no fast attention shader, and one block at 1024x1024 took longer than the two seconds after which Windows resets the graphics driver. There are shaders for heads of 256 now, and a block goes to the chip in parts.
- [x] I4. Times (Q4_K_M, 12 steps, integrated GPU, whole run with loading): 512x512 in 151.6 to 157.8 s with 8.3 to 8.4 GB, **1024x1024 in 774 s** with 8.4 GB, one run.
- [x] I5. Signs beside Krea-2 Turbo (2026-12-25), its strength by its makers' account. Two prompts, 512x512, seed 42, one picture each: Ideogram 154.6 and 154.9 s, Krea-2 104.4 and 100.6 s.
  - A shop window with a neon sign and a small note: both have the neon sign right; Krea-2 has the note right too, Ideogram's is unreadable.
  - A travel poster with a title and a small line: both have every letter right. Ideogram's layout looks more like a designed poster; Krea-2's small line is larger and easier to read.
  - So it is not better at signs than what we have, at one and a half times the time.
- [x] I6. Editing (2026-12-25), `--init-image`, 512x512: 203.3 and 188.7 s, 9.4 GB.
  - Against the reference (`OneEditStep_MatchesTheReference`), relative L2: given picture 0.0003, one step 0.0090.
  - By eye, two edits of one picture. "Paint the boat blue and change the sign to CLOSED": the word is right, but the sign became blue and the boat stayed red. "As a watercolour": good.
  - So it is slower than our editors, Qwen-Image 2.1 Turbo and Mage-Flow Edit Turbo, and was wrong once in two.
- [x] I7. Fewer steps (2026-12-25; the owner: "Ideogram 4.6 feels slow", then "worth testing"). Three community add-ons from Hugging Face, `--turbo <file>`, which sets the number of steps from the file's name.
  All follow the model's own schedule without guidance. Same prompts and seed as the 12-step pictures, 512x512 unless noted, whole run with loading, files already in memory:

  | | Text to picture | Editing | 1024x1024 | By eye |
  |---|---|---|---|---|
  | 12 steps, no add-on | 151.6 to 157.8 s | 203.3, 188.7 s | 774 s | the reference |
  | 6 steps, no add-on | 79.6, 79.9 s | | | two pictures, both good, every letter of the poster right |
  | 3 steps, no add-on | 45.1 s | | | one picture; the poster's small line is unreadable |
  | **2 steps**, `linoyts/Ideogram-4.6-dev-DMD2-2steps` (80 MB) | 33.3 to 34.9 s | 41.8, 40.7 s | 146.8, 147.9 s | eight pictures and two edits: signs, menu, fisherman and watercolour good, the poster's small line garbled at 512x512 and right at 1024x1024. Four or five of the six friends asked for, all of one age (12 steps: five, one a child) |
  | **3 steps**, `lvladikov/Ideogram-4.6-dev-Distill-3steps-eDMD-LADD-LoRA` (501 MB, the ComfyUI file) | 47.7 to 49.0 s | 60.5, 59.1 s | 221.4 s | six pictures: the poster's small line is right too. Often a smaller subject, like a picture on a wall; one cup with two handles |
  | 4 steps, `akhaliq/Ideogram-4.6-dev-TurboTime` (839 MB) | 63.8 s | | | one picture; mistakes in the small line. Carried over from an add-on for Ideogram 4 |

  Peak memory 8.4 GB as before, 9.4 GB for editing, 8.7 GB at 1024x1024 with the 3-step file.
  - Both files make the same edits as 12 steps, with the same mistake: the sign turned blue, not the boat.
  - Asked for a poster, it sometimes draws one lying on the grey chequers that picture programs show for "transparent" (once each with the 2-step and the 3-step file).
  - So the 2-step file is the one to use, and the 3-step file where small print matters at 512x512.
  - Code: the blocks on the chip take add-ons with a SiLU gate now (they had them for MOSS-Image's gate only), add-ons may have a layer each for queries, keys and values where the model has one for all three, and ranks that change nothing
    are left out (two thirds of the 3-step file's, as it joins the three). Checked against the same blocks with the changes worked into their matrices, on the processor and on the chip.

## 5. SeedVR2 3B

It draws nothing itself: it enlarges and sharpens a picture, in one step and without a prompt. `stingray image -m seedvr2_3b_fp16.safetensors --init-image x.png --enlarge 2`.

- [x] S1. Read (2026-12-25; stable-diffusion.cpp `0a45f1e` and ComfyUI's `ldm/seedvr`): blocks with attention in windows that shift from block to block, and a converter of its own.
- [x] S2. Against the reference on the real weights (`SeedVr2RealWeightsTests`), relative L2: converter at most 0.0035, the step 0.0022 on the processor and 0.0058 on the chip. A first difference of 0.09 was only the rule for enlarging the given picture: ours is ComfyUI's.
- [x] S3. 512x512 to 1024x1024 on the integrated GPU: 35.7 to 36.5 s, 9.3 to 9.4 GB, whole run with loading.
- [x] S4. By eye: it sharpens faithfully and is very good on pictures that are right already. **It does not repair warped faces**, so it is no replacement for the second pass.
- [x] S5. As `--upscaler` for every model (2026-12-25), 512x512 drawn and enlarged to 1024x1024 in one command, integrated GPU, whole run with loading, 9.5 to 10.0 GB: MOSS-Image in 8 steps 107.5 s, Krea-2 Turbo 134.3 and 143.7 s, FLUX.2 Klein 89.8 s, Mage-Flow Turbo 63.8 s.
  All five pictures are sharp and natural. Ideogram at 512x512 and then SeedVR2 takes 207.8 s with 9.5 GB in one command, against 774 s for Ideogram at 1024x1024, and the picture is sharp and natural.
- [x] S6. 1024x1024 to 2048x2048: 141.8 s, 11.1 GB; sharper and faithful, a little hard, with more contrast.
  - The same Krea-2 picture with Real-ESRGAN (four times the side, 9.7 GB) took 135.0 s in all, so the two cost about the same time. SeedVR2 is clearly better: skin, beard, eyes and ropes look real, where Real-ESRGAN smooths the face and smears the beard. One picture.

## 6. YuE2 3B

`stingray audio -m yue2_3b_bf16.safetensors -p "<style>" --lyrics-file words.txt -o song.wav`. A language model writes a score as text (ABC notation), then the music as words; a second model turns the words into sound, and a converter into samples at 48 kHz in stereo.

- [x] Y1. Read (2026-12-25; ComfyUI's `ldm/yue2/model.py` and `text_encoders/yue2.py`).
- [x] Y2. Against the same weights in transformers 5.7's Qwen3 and a converter written in plain torch 2.11 (`YuE2RealWeightsTests`): the prompt's words equal, 24 words of music equal, one step of sound relative L2 below 0.00001 on the processor and 0.0007 and 0.0016 on the
  chip, converter 0.000002.
- [x] Y3. Where it runs: the language model on the processor through the engine's own `ForwardPass`, the sound model on the chip through `GatedBlocks/`, the converter on the processor. A step of sound takes 0.16 s on the chip and 0.43 s on the processor (24 frames).
- [x] Y4. A song of 20 seconds, one run: 183.9 s with loading, 9.5 GB; score 50 s, music 26 s, sound 94 s, converter 10 s. Other programs took 22% of the processor meanwhile.
- [x] Y5. Can the words be made out? Our Whisper large-v3 and medium hear nearly all of the lyrics in the first song.
- Choices: with `--score none` we use no guidance, where the reference uses 1.01; the score goes on to the music as the words that the model wrote, and is not turned into text and back.
- [x] Y6. A whole song that the model ends itself (2026-12-25, one run, seed 7): 119.6 s of music in **1017.2 s** (17 minutes), 13.9 GB. Score about 70 s, music 172 s, then 32 steps of sound of about 22 s each on the chip.
  The score has an intro, two verses, two choruses and an outro, and the sound fades out by itself at about 117 s. Most of the time is the 32 steps, so fewer steps would be the lever.
  Whisper (medium and large-v3, on pieces cut at the singing) hears nearly every line of both verses, both choruses and the outro.

## 7. ACE-Music V1 Flash

The same command as for YuE2, with `ace-music-v1-flash-q8_0.gguf`. Everything is in that one file: the language model, the sound model with its two readers, the converter and both tokenizers.

- [x] A1. Read (2026-12-25; ComfyUI's `ldm/ace/music_flash.py`, `music_flash_decoder.py` and `text_encoders/ace_music_flash.py`; audio.cpp's `ace_music` sources for how the file is packed). It has little in common with ACE-Step 1.5: its layers are Qwen3.5's, three with a
  running state to one with attention.
  - The language model writes a plan (tempo, key, language, length), then a score, then 25 words of music a second. Its 8 middle layers run twice for every word.
  - The sound model takes 15 steps (Adams, from ComfyUI's `ab3`) over the picture of the sound; every fourth layer reads it backwards.
  - The converter makes a spectrum with four columns a frame; an inverse transform of 4096 points gives the samples at 48 kHz, each side on its own.
- [x] A2. Against the same weights in transformers 5.7's Qwen3.5 layers and a converter in plain torch 2.11 (`AceMusicRealWeightsTests`): the words of all texts equal, 10 words of music and 12 of the plan equal, the two readers relative L2 0.00003 at most, one step of sound below 0.00001,
  converter 0.000006.
  - It found a fault in our tokenizer for Hugging Face files: words added after the vocabulary that are not marked "special", such as Qwen3's `<think>`, were cut into pieces. They are one word now, for every model that loads its tokenizer from `tokenizer.json`.
- [x] A3. First song: 8 seconds without a score, 143.5 s with loading, 12.3 GB (7.1 GB of its own), all on the processor: plan 23 s, music 21 s, sound 62 s, converter 33 s. It is clean guitar music; the singing had not begun.
- [x] A4. The converter on the chip (2026-12-25), with two new small shaders and otherwise the picture converters' blocks: 0.8 s for 0.4 s of sound where the processor takes 2.0 s, and as close to the reference (0.000004).
- [x] A5. The score's time varies: for 20 seconds of music the model once wrote more than 2000 words, 291 s at about 7 words a second; for the 30 seconds of A6 it took 55 s. `--score none` leaves it out.
- [x] A6. Songs with singing (2026-12-25, integrated GPU, whole runs with loading, one run each): 30 seconds, cut at the length asked for, **307.6 s without a score and 345.4 s with one**, 10.2 GB both.
  With the score: plan 22 s, score 55 s, music 76 s, 15 steps of about 6.4 s on the processor, converter about 85 s on the chip. The words can be made out: Whisper medium hears the verse and the first lines of the chorus in both.
  The score chose 120 beats a minute although the prompt asked for 92.

## Risks

- F: gave wrong data once and stopped answering on 2026-12-23: hence the checksums.
- MiniMax-H3-Image is the largest so far. With 64 GB shared by processor and chip it may fit but be slow; H3 finds out first.
- Everything is measured on one PC with integrated graphics.
