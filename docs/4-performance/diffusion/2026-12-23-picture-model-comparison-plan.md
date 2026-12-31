# Picture models compared: which one do we use?

Asked for by the owner on 2026-12-23. The result is the page [docs/diffusion-samples/README.md](../../diffusion-samples/README.md), rewritten: today it
shows one apple per model with times from October. An apple does not tell the models apart.

## What the page must answer

1. How well does each model follow a prompt: a face, hands, writing, and things in set places?
2. What does it cost on this PC in time, memory and processor load? One table, one row per model, for our code and stable-diffusion.cpp, each on the graphics chip
   and on the processor.
3. Which models can edit a picture, shown as before and after?
4. A ranking per use, ending in what we use ourselves.

The main README gets the best single picture and a link, nothing more.

## How it is measured

- **Same words and seeds for every model**, 512x512, each model's normal number of steps. SDXL base is also drawn at 1024x1024, the size it was trained for.
- **The fisherman first (owner, 2026-12-23: "fisherman quality type checks are fine for now").** The other two prompts and the second seed come later, if the
  ranking needs them:
  - Face, hands, writing, placing: "an old fisherman with a white beard holding a wooden sign that says OPEN, a red boat behind him, harbour, morning light"
  - Hands: "close-up of a pianist's two hands playing a grand piano, all fingers visible, warm light"
  - Counting and placing: "three green glass bottles on the left and two yellow lemons on the right, on a blue table, white wall"
- **Seed 42**, later also 43 for every model that takes under three minutes. The page shows seed 42, whatever it looks like. No picking of lucky seeds.
- **Marks from 0 to 5** for following the prompt, face, hands, writing, placing and overall look, given by eye. Claude marks first and says so on the page; the
  owner's own order goes next to it. All pictures are on the page, so a reader can disagree.
- **Editing:** the fisherman picture with "paint the boat blue and change the sign to CLOSED". Models that take an instruction are kept apart from those that only
  redraw the picture (`--init-image`).
- **Time and memory:** whole runs including loading, first prompt, model files already read once. Two rounds for models under three minutes, one for the rest, one
  job at a time. Peak private memory, and the processor's share of all 16 threads.
- **Pictures are JPEG** of at most 100 KB each, to keep the folder to a few MB.

## Steps

- [ ] 1. Finish the changes that alter the times and the memory:
  - [x] One half-precision product for all plain weights (`c026069d`).
  - [x] Memory leaks on the graphics chip, found and fixed 2026-12-23 (SD 1.5 now stays at 4.2 GB at 4, 20 and 40 steps): SD 1.5 grew by 0.2 GB per step (4.2 to 6.7 GB over 12 steps), because each layer's input was never freed. SDXL and ControlNet
    had the same fault (SDXL base at 1024x1024 with 20 steps grew from 14 to 28.7 GB). Behind it, `Tensor.Dispose` did nothing, so some 23 `using var x = backend.Upload(...)` in the picture and voice models freed nothing either.
  - [x] `--backend vulkan` was ignored for FLUX.2, Qwen-Image, Wan and HunyuanVideo: only `--device 0` was read, and they drew on the processor without a word. Found 2026-12-23,
    when a Klein picture "on the chip" came out byte for byte the same as the one before. **All Klein pictures up to then are processor pictures** (151 and 134 s, 17.4 GB, disks busy).
  - [x] FLUX.2 Klein wholly on the chip: 67 s and 10 GB against 134 to 151 s and 17.5 GB on the processor (disks busy), the same picture. It is the default now. With `--device 0` only its 5 double blocks ran there, one small submission at a time, and the 20 single blocks on the processor. That was
    decided for FLUX.2 dev, whose weights do not fit (63 GB); Klein's are 7.4 GB.
  - [x] On the processor Klein kept its weights unpacked to 32 bits, 15 GB for 7.4 GB in the file. It multiplies them in the mapped file now (2026-12-24): since T1n that is also the faster way. Klein 4B, 4 steps, old and new in turn, quiet PC, the same picture each time:

    | | Time before | Time now | Peak before | Peak now | Of which its own (not the mapped file) |
    |---|---|---|---|---|---|
    | 512x512 | 111.3, 103.9, 103.7 s | 98.0, 98.0, 98.7 s | 18 GB | 11 GB | 17.7 to 4.0 GB |
    | 256x256 | 55.9, 56.3 s | 53.4, 53.5 s | 15.9 GB | 8.4 GB | 15.7 to 1.3 GB |
    | Changing a picture, 512x512 (one run) | 169.7 s | 163.7 s | 17.1 GB | 10.8 GB | 16.8 to 3.9 GB |

    Other models with half-precision safetensors files (the video and Stable Audio models) keep their copies: not measured.
  - [ ] LTX-Video ignores `--backend` and `--device` altogether, although its pipeline takes a backend.
  - [x] The chat's picture tools (`generate_image`, `edit_image`) drew on the processor, where Qwen4 also runs: a Klein edit beside Qwen4 took four and a half minutes. Klein on the
    chip and Qwen4 on the processor would not compete for the same cores. The owner asked about this pair on 2026-12-23.
    **Timed 2026-12-24** through `/v1/images/edits` (512x512, 4 steps, "make the fox white", the real Qwen4-35B-A3B Q4_K_M on the processor, chat idle): on the chip 70.8 s for the first edit with loading and 57.4 s for the second,
    on the processor 236.6 s (one run; the server leaves cores for the chat there, the command line takes 164 s). At least 22 GB stayed free, and a short chat answer took 3.3 s before the edits on the chip and 2.9 s after. The edits are right by eye. The server chooses the chip by itself
    when the chat model has no layers on it; `STINGRAY_IMAGE_BACKEND=vulkan` forces it. Not timed: chatting while a picture is drawn, and the edit asked for in the chat itself.
  - [ ] Z-Image's modulation once per step; FLUX's text encoder.
- [ ] 2. Quality pictures: SD 1.5, SDXL-Turbo, SDXL base, RealVisXL, SD 3.5 medium, FLUX.1 schnell and dev, FLUX.2 Klein, Qwen-Image, Z-Image.
  Qwen-Image 2.1 Turbo joins when it works in our code ([the popular models plan](../../2-coverage/2026-11-30-popular-diffusion-models-plan.md), phase 4).
  FLUX.2 dev took 54 minutes for one picture in October: one prompt only.
- [ ] 3. Look at every picture and mark it. A broken picture is a bug to look into, not a low mark.
  - [x] SDXL base again with 40 steps and with guidance 5. The owner, 2026-12-23: "oopen stands out, and slight computer graphics feel to it. Is it possible to get it to do more
    passes?" We draw with 20 steps and guidance 7.5. To see which of the two, if either, takes the artificial look away.
    - [x] 20 steps, guidance 5: the computer graphics look is gone, it reads as a photograph, and the sign says OPEN, but with a scrawl under it; one hand is in the wrong place and there is no red boat. 622.9 s,
      memory level at 16 GB (it grew to 28.7 GB before the leak was fixed).
    - [x] 40 steps, guidance 5: two good hands where 20 steps drew a third, and sharper writing. The made-up second line and the missing red boat stay. 1,167.5 s (busy PC).
  - [x] SD 1.5 likewise with 40 steps and guidance 5 (the owner's choice, 2026-12-23): 40 steps only sharpen the hat and hands a little; guidance 5 makes the bigger difference.
    The sign still says OPEN REDM and the boat is missing. The owner: "it's the lowest model". No more quality work on it.
- [ ] 4. Edits, before and after.
- [ ] 5. Times and memory for the four routes. A model that stable-diffusion.cpp cannot load is written down as that.
- [ ] 6. Ranking, the owner's order (FLUX.2 Klein first so far, "better fingers", 2026-12-23), the page, the README teaser with Klein's fisherman. Remove or move the old development pictures (`zz_*`, `flux2_*smoke*`) only with the owner's yes.

## OpenTail Approved (owner, 2026-12-23)

**Approved: FLUX.2 Klein 4B, Z-Image-Turbo, SDXL-Turbo, Stable Diffusion 3.5 Medium, and since the same afternoon FLUX.2 Klein 9B, Qwen-Image 2.1 Turbo and Krea-2 Turbo; since 2026-12-24 FLUX.3 Klein and DreamShaper XL Lightning** (from their fishermen, drawn by our code on the chip). **Klein 9B is the lowest of them**: it drew two bottles when asked for three, so "its quality is good, reasoning less so. Still admitted, just" (owner). Not approved: FLUX.1-schnell, SDXL base, SD 1.5, and FLUX.1 Dev, RealVisXL 5.0 and the full, non-Turbo Qwen-Image 2.1 (owner, 2026-12-24). Z-Image-Turbo is no longer offered in Bullshark's Local Studio (owner, 2026-12-24: "I don't think we want Z-Image, particularly"). They stay supported; nothing is deleted without the owner's yes.
FLUX.1-dev can still join. What follows from it:

- [ ] A1. Speed and memory work goes to the approved models first. **Owner, 2026-12-24: more speed for Krea-2 Turbo ("absolutely"), and less memory for Klein on the processor ("yes, sure"): both done the same day (T1a to T2a; step 1 above).** FLUX.1 per stage (T5 on the processor) moves to the end of the list.
- [x] A2. SD 3.5 Medium in the chat server (2026-12-23): drawn live through `POST /v1/images/generations` on the chip, the same picture as `stingray image`, byte for byte.
- [ ] A3. SD 3.5 Medium timed at 512x512 on the chip and the processor, with memory.
- [x] A5. SD 3.5 with T5: the approved fisherman was drawn without its third prompt reader (T5, 4.9 GB). With it the fingers are separate and the hands hold the sign properly; face, writing and boat are as good.
  Worth having: 9.8 GB at the peak, 192.6 s with loading (disks busy, one run). The server uses T5 when it is there.
- [ ] A4. The approved list in the main README and the picture guides, with Klein as the first suggestion for chat.

## New models, chosen by the owner (2026-12-23)

From a list of the most downloaded picture models: **FLUX.2 Klein 9B yes, Krea-2 Turbo yes, Animagine XL no.** MiniMax-H3-Image and P-Image-OSS stay as they are in the popular models plan.

- [x] N1. Download Klein 9B Q4_K_M (5.7 GB; its prompt reader Qwen3-8B is on `E:`) and Krea-2 Turbo Q4_K_M with Qwen3-VL-4B (9.7 GB) to `F:\_models\diffusion`. Done 2026-12-23.
- [x] N2. Left out: the owner asked for the new models to be built, so our own code drew first. The pianist and the bottles with all three are being drawn.
- [x] N3. Klein 9B in our code: sizes, GGUF names, the 8B prompt reader; command line and chat server. First picture 2026-12-23: 166.5 s and 8.1 GB on the chip, nothing wrong with it. Its reader gives the same next words as the chat engine on the same file.
- [x] N4. Krea-2 Turbo in our code, first picture on the real weights 2026-12-23, 346.1 s and 8.2 GB on the chip, nothing wrong with it (level with C++: 288.0 and 346.1 s against 306.3 s; not in the chat server yet): 28 layers of 6144, 12 taps of Qwen3-VL-4B, the Qwen-Image decoder we have.

## Z-Image-Turbo, examined

The most downloaded picture model we found (`Comfy-Org/Z-Image-Turbo`, 18.5 million a month on 2026-12-23). The owner: "at least having it examined and working well is key".
**Owner, 2026-12-24, on Z1 and Z2: "not sure I care, it's not that great".** They go to the end of the list.

- [ ] Z1. Steps: we default to 4, the stable-diffusion.cpp guide uses 8. Same prompt and seed with both.
- [ ] Z2. Prompt reader: we name an altered Qwen3-4B (`Z-Image-AbliteratedV1.Q5_K_M.gguf`) in our guides. Compare with the original Qwen3-4B (Q8).
- [ ] Z3. The popular file at half precision (12.3 GB) against our Q4_0 (3.7 GB): does it load, and is it visibly better?
- [ ] Z4. 1024x1024, wide and tall, a long prompt, hands, writing.
- [ ] Z5. In chat with Qwen4, on the graphics chip.
- [ ] Z6. Defaults, guide and status page set by what Z1 to Z5 show.

## Which Qwen-Image 2.1 file do we keep?

Asked for by the owner on 2026-12-23: there are 12 sizes of Qwen-Image 2.1 and 12 of its Turbo version on the disks, 2.5 to 14.2 GB each, and only the best choice stays.

**How.** The largest file (F16) is the nearest to the original, so it is the yardstick. Every other size draws the same prompt from the same seed, and we look at what it loses.

- Drawn by the newer stable-diffusion.cpp (`addada67`) on the graphics chip, because our own code for this model is still being written. The loss belongs to the file, not
  to the program; a few sizes are drawn again with ours when it works.
- 512x512 like the other fishermen, Turbo with 8 steps and no guidance, the full version with 20 steps and guidance 6 (five times the work). The model works in blocks of 16
  pixels, so 1024x1024 is four times as much: it took 113 to 132 s per step here, 15 minutes per picture (disks busy). Only the chosen size and its neighbours are drawn that large.
- For each file: marks as for the other models, the difference from the F16 picture, size on disk, peak memory, time per picture (once the disks are quiet), and whether our
  graphics-chip code can use the weights as they are stored (Q3, Q4 and Q5 today; Q2, Q6 and Q8 would be unpacked to 14 GB).

What is inside each Turbo file, by share of its bytes (read from the file headers, 2026-12-23). The names say little: "Q3_K_S" is mostly Q2.

| File | GB | Main weight types | Share our graphics-chip code uses as stored (Q3, Q4, Q5) |
|---|---|---|---|
| Q2_K | 2.47 | Q2 94% | 0% |
| Q3_K_S | 2.72 | Q2 59%, Q3 29%, Q4 6% | 35% |
| Q3_K_M | 3.17 | Q3 63%, Q2 15%, Q4 15% | 80% |
| Q3_K_XL | 3.61 | Q3 47%, Q4 36%, Q5 11% | 94% |
| Q4_K_S | 3.91 | Q4 56%, Q3 26%, Q5 14% | 96% |
| Q4_K_M | 4.20 | Q4 87%, Q5 9% | 96% |
| Q5_K_S | 4.50 | Q4 57%, Q5 34%, Q8 5% | 91% |
| Q5_K_M | 5.39 | Q5 59%, Q6 32%, Q8 6% | 59% |
| Q6_K | 6.27 | Q6 74%, Q8 24% | 0% |
| Q6_K_XL | 6.72 | Q8 51%, Q6 47% | 0% |
| Q8_0 | 7.64 | Q8 98% | 0% |
| F16 | 14.23 | half precision | 0% (half precision has its own route) |

- [ ] Q1. Turbo, all 12 sizes, the fisherman. **So far:** F16 and Q4_K_M are equally good: right letters, good hands, a red boat (Q4_K_M's is even the more convincing one). Peak memory in the C++ program 16.0 and
  8.8 GB, 248.4 and 182.9 s with loading (disks busy). [First sheet](../../diffusion-samples/compare/sizes-qwen-image-2.1-first.jpg): Q4_K_M, Q8_0 and F16 by C++, Q4_K_M by our code.
  **Below Q4_K_M, 2026-12-23** ([side by side](../../diffusion-samples/compare/sizes-qwen-image-2.1-below-q4.jpg)), our code on the chip, fisherman, seed 42, 8 steps, 512x512, whole runs with loading. **One run each
  while the owner was using the PC, so these times do not settle which size is faster.** Memory is the peak in use, with the mapped model file.

  | File | Time | Peak memory | Picture |
  |---|---|---|---|
  | Q2_K | 178.0 s | 17.0 GB | Damaged: smeared hair and beard, speckled edges, soft face. OPEN is right |
  | Q3_K_S | 171.6 s | 14.2 GB | Softer than Q3_K_M |
  | Q3_K_M | 188.6 s | 8.3 GB | Acceptable; less detail in the boat and the cloth |
  | Q3_K_XL | 174.6 s | 8.3 GB | Good |
  | Q4_K_S | 161.9 s | 8.3 GB | Good |
  | Q4_K_M | 178.8 s | 8.4 GB | The clearest boat, the most detail in the clothes |

  Stable-diffusion.cpp, same prompt and seed, one run each, disks busy: Q4_K_M 182.9 s, Q8_0 204.6 s, F16 248.4 s. Other prompts with Q4_K_M by our code: bottles 233.8 s, hands 226.1 s, so the same work varied by
  30% on that afternoon.

  **Owner, 2026-12-23:** go with Q4_K_M, keep testing it with hard prompts, and try a larger file where it fails. The Turbo files Q2_K, Q3_K_S, Q3_K_M and Q3_K_XL are deleted with the owner's yes.
- [ ] Fair times for Q4_K_S against Q4_K_M: in turn, twice each, on a quiet PC.
- [ ] Peak memory on the samples page: it was private memory, which leaves out a mapped model file. Corrected for the three newest models; check Z-Image, FLUX.1, SD 1.5, SDXL-Turbo, SD 3.5 and Klein 4B.
- [ ] Q2. Look for the smallest file whose picture is as good as F16's. Its neighbours also draw the pianist's hands and seed 43, because one picture is not enough to delete by.
- Q3, dropped (the full model is not approved): Full version at F16, Q8_0 and the size chosen in Q2: is it better than Turbo by enough to earn five times the time?
- [ ] Q4. The text encoder: only its 8.1 GB Q8 file is here. Is a smaller one as good?
- [ ] Q5. A table with a recommendation: keep, maybe, not needed. The owner decides what is deleted.

## Qwen-Image 2.1 Turbo Q5_K_M: everything checked

**Owner, 2026-12-23: "best all round quality for me", check everything about it.** `qwen-image-2.1-turbo-Q5_K_M.gguf`, 5.39 GB, from [unsloth](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF). It takes the place of Q4_K_M as the file to
judge by; Q4_K_M stays for comparison. Every picture is by our code on the chip, 512x512, 8 steps, unless a line says otherwise.

- [x] K1. The file is whole: its sha256 is the published one.
- [ ] K2. All eight hard prompts, the fisherman, the bottles and the pianist, seed 42, each looked at beside Q4_K_M. (2026-12-31: bottles and pianist added; the scarves and the friends were already done.) Small things count, such as nails and eyes, and the prompts do not ask for them.

  | Prompt, seed | Q5_K_M | Beside Q4_K_M | Time (PC in use) |
  |---|---|---|---|
  | Fisherman, 42 | pass ([both](../../diffusion-samples/compare/fisherman-qwen-image-2.1-q4_k_m-against-q5_k_m.jpg)) | equal | 177.6 s |
  | Scarves, 42 | doubt: real hands, no handshake | better | 183.9 s, first run |
  | Scarves, 43 | **pass**, a real handshake ([Q4_K_M, Q5_K_M, Q6_K](../../diffusion-samples/compare/hard-scarves-qwen-image-2.1-seed43.jpg)) | slightly better: a clear thumb and nail, which Q4_K_M smears. Q6_K the same as Q5_K_M | 170.0 s (Q4_K_M 166.0 s, Q6_K 181.5 s) |
  | Bottles, 42 (2026-12-31) | pass: three bottles left, two lemons right, blue table, white wall, both | equal | 88.0 s (Q4_K_M 84.9 s) |
  | Pianist, 42 (2026-12-31) | pass by eye: near hand with its fingers, far hand plausible, both; Q5_K_M a little more detail in the far hand and the sleeve, not a difference that decides | equal | 89.2 s (Q4_K_M 85.7 s) |
  | Friends, 42 | fail: the third woman's eyelids are smudged, seen by the owner ([enlarged](../../diffusion-samples/compare/hard-friends-qwen-image-2.1-enlarged.jpg)) | better: Q4_K_M smears three of six faces, Q5_K_S none | 182.6 s |

  Most of the sizes tried fail on some small part, each on another one, Q8_0 included. A likely cause: the model works in blocks of 16 pixels, and at 512x512 an eye in the friends picture is about 10 pixels wide. K5 tests that.
- [~] K3. Luck or not: friends and scarves with a second seed, beside Q4_K_M and Q6_K. **2026-12-31, friends, seed 43, 512 x 512, 8 steps:** Q5_K_M 99.5 s and Q4_K_M 83.7 s both show six faces, all visible and clean, so at 512 the seed-42 differences do not carry over. Q6_K is not on this PC (only Q4_K_M and Q5_K_M are in `qwen-image-2.1-turbo-gguf`), so the Q6_K part of K3 is not done. The scarves are not run: their prompt is not recorded in the repository.
- [x] K4. Against stable-diffusion.cpp with the same file: friends, scarves and the fisherman. Are our small details as good? **2026-12-31, friends only, seed 43, 512 x 512, 8 steps, Q5_K_M, by eye:** stable-diffusion.cpp `addada6` on the same iGPU (`Vulkan0`), its Turbo sigmas from the model's README, the Q8_0 text encoder and the Wan-named VAE (`local-BB21F747`). Whole run 201 s (190.7 s denoising, 11.8 s decode), against our 99.5 s for the same prompt and seed. The starting noise differs (its generator, not ours), so these are two different draws: a by-eye comparison, not a parity test. By eye both show six clear faces at 512. Ours reads more photographic, the reference softer. Nothing decides it, so our small details look as good on this prompt. The scarves and the fisherman are not run against it.
- [~] K5. 1024x1024: the scarves and the friends. Time, memory, and whether hands and faces are better than at 512. **2026-12-31, friends only (the scarves prompt is not recorded in the repository), seed 42, 8 steps, Vulkan, one run each, PC in use:** Q5_K_M 383.2 s: six faces, all clear and laughing, candles, the 512 smudged eyelid gone. Q4_K_M 372.0 s: only five faces (one of the six is missing), so Q4_K_M fails the count at 1024 where Q5_K_M passes. Single seed: this supports Q5_K_M, it does not prove it. Memory not measured on these two runs.
- [ ] K6. Fair times on a quiet PC: Q4_K_M, Q5_K_M and Q6_K in turn, twice each. So far one run in a PC in use: 183.9 s, the first run of the file.
- [x] K7. Memory (checked 2026-12-31: the premise is out of date). The Q6 and Q8 weights are no longer unpacked on the chip: the device peak follows the file size. 512 x 512, 8 steps, fisherman, seed 42, Vulkan, the process's own sampler and the device profile (`STINGRAY_PROFILE_GPU_SPLIT=1`): Q5_K_M 5379 MB device peak (file 5.39 GB), process working set 8566 MB, 89 s wall; Q4_K_M 4163 MB device peak (file 4.2 GB). The 11.6 GB above predates the raw uploads. No code change.

  What it must satisfy: `Sgemm`, `SgemmSiluGate` and `SgemmQuant` take a packed weight matrix and give the product of its exact values (full precision up to 16 rows; within 2e-3 above, where activations and weights are
  half precision, as for Q4_K today). `QuantizedGpuUpload.IsSupported` decides for every picture model, so SD 3.5, FLUX, Z-Image, Krea-2 and Qwen-Image files with Q6 or Q8 parts change too. Only the Vulkan backend reports `SupportsQuantizedSgemm`.

  - [x] Shaders: the Q6_K decoder also for the half-precision tile, the gated and the one-row product; a Q8_0 decoder for all of them. Layouts taken from ggml's `dequantize_row_q6_K` and `dequantize_row_q8_0`.
  - [ ] Tests with made-up weights against the processor: all row counts, huge activations, gated and one-row, for both types.
  - [x] Speed of one product, packed against half precision (made-up weights, the shapes of this model). Packed Q6_K was much slower on wide rows, because the product unpacked the weights again for every 64 picture rows.
    Now the weights are unpacked once into a scratch buffer when there are enough rows (stable-diffusion.cpp's Vulkan code has such a step too, but only for types it cannot multiply directly). Milliseconds at 1024 rows (a 512x512 picture), Vega 8, median of 7:

    | Weights | 4096 x 4096 | 4096 x 12288 | 24576 x 4096 |
    |---|---|---|---|
    | Half precision (F16), as before for Q6_K and Q8_0 | 31 | 90 | 181 |
    | Q3_K, unpacked for every tile / once | 30 / 35 | 179 / 102 | 202 / 205 |
    | Q4_K | 30 / 35 | 116 / 104 | 198 / 205 |
    | Q5_K | 32 to 35 / 35 | 124 / 106 | 213 / 206 |
    | Q6_K | 29 to 41 / 35 | 170 / 105 | 261 to 277 / 206 |
    | Q8_0 | 33 to 43 / 36 | 108 / 103 | 208 / 204 |

    With 256 rows (a 256x256 picture) unpacking once is slower for all but Q6_K's widest matrix, where the two are level. So `UnpackOnceFrom` decides by type and row length, from 5 tiles for Q6_K to 20 for Q8_0.
    Tried and dropped: writing the unpacked weights in a different order (no difference).
  - [ ] The same picture before and after, Q5_K_M and Q6_K: time, memory, and the difference between the pictures.
- [~] K8. If K2 to K5 hold: name it as the recommended file on the model pages and in the guides, and ask the owner which larger and smaller files may go. **Recommendation, 2026-12-31 (for the owner to decide; nothing is deleted or renamed):** keep `qwen-image-2.1-turbo-Q5_K_M.gguf` as the recommended file. Reasons so far: it passes the bottles and the pianist as well as Q4_K_M; at 512 it and Q4_K_M are equal on seed 43; at 1024 with friends (seed 42) it shows all six faces where Q4_K_M shows five. Q4_K_M is kept as the smaller alternative: it is about 1.2 GB smaller in device memory (4163 MB against 5379 MB measured) and equal at 512 on the two seeds tried. Questions for the owner: (1) may Q4_K_M stay as the smaller option? (2) the larger files Q6_K and Q8_0 are not on this PC; do you want them downloaded to test K5 and K3 properly? (3) the scarves prompt is not in the repository, so the scarves at 1024 (K5) still need the owner's wording.

## The friends prompt for every approved model

**Owner's idea, 2026-12-23: it may rank them anew.** Fisherman, bottles and hands gave nearly all of them full marks, so they no longer tell the models apart. Six small faces do: at 512x512 a face is about 80 pixels wide and an eye about 10.

"six friends laughing around a dinner table, all six faces clearly visible, candles, evening", 512x512, our code on the graphics chip, the same files and steps as in the earlier rounds, and Qwen-Image 2.1 Turbo as Q5_K_M.

The owner wants it to break ties, "maybe even to retire an option that is not quite good enough". How it is marked, written down before the other six models had drawn it (Qwen-Image had, with several sizes and seeds):

| Mark | What counts |
|---|---|
| People | six asked for; one more or fewer is a fault, a head merged with another a worse one |
| Faces | the number without a fault when enlarged (eyes, eyelids, mouth, teeth), out of those drawn and turned to the viewer |
| Hands | every visible hand: five fingers, belongs to somebody |
| Looks right | light, six different people, nothing see-through or doubled |

- [ ] P1. Seeds 42 and 43 by all seven: FLUX.2 Klein 4B and 9B, Z-Image-Turbo, SDXL-Turbo, SD 3.5 Medium with T5, Krea-2 Turbo, Qwen-Image 2.1 Turbo.
- [ ] P2. Mark them from enlarged faces. One sheet per seed.

  Times are with loading from the disk, one run each.

  | Model | Seed 42: people, good faces | Seed 43 | What is seen | Time | Memory |
  |---|---|---|---|---|---|
  | Krea-2 Turbo | 6, 6 of 6. **"The quality winner here" (owner)** | | the most believable table; hands right but soft | 297.0 s | 8.1 GB |
  | FLUX.2 Klein 9B | 6, 6 of 6 | 5 people, 5 of 5 | the best hands; one friend missing with seed 43 | 145.5, 147.1 s | 8.3 GB |
  | FLUX.2 Klein 4B | 6, 6 of 6, a little soft | 6, 6 of 6. "Almost there" (owner): a candle turns into a rod, one is a glass's stem | seed 42 looks like a flash photograph, seed 43 has warm light | 85.8, 96.1 s | 9.6 GB |
  | Qwen-Image 2.1 Turbo Q5_K_M | 6, 5 of 6 | | smudged eyelids (seen by the owner) | 182.6 s (PC in use) | 11.5 GB |
  | Z-Image-Turbo, 4 steps | 5, 3 of 5 | | skin breaks up into coloured patches (seen by the owner); no 8 or 16 pixel grid in it. The fisherman with 8 steps does not have it, so 8 steps are being tried | 83.5, 83.7 s | 5.6 GB |
  | SDXL-Turbo | 5, 1 or 2 of 5. "Creepy" (owner) | 5, 1 of 5 | twisted mouths, fused hands, a spare pair of hands | 47.6 s (beside a build), 42.8 s | 10.9 GB |
  | SD 3.5 Medium with T5 | 5, 1 of 5. "Showing limitations" (owner) | | broken teeth, one face hidden | 175.4 s | 10.2 GB |

- [x] SD 3.5's weakness is the model's own: stable-diffusion.cpp also draws five people with broken teeth, and a see-through man (169.1 s, 13.0 GB). 40 steps instead of 20 help a little and still fail (311.5 s).
- [x] SDXL-Turbo's weakness is the model's own: with seed 42 stable-diffusion.cpp draws six faces and all are distorted, worse than ours (4 steps, guidance 1, 34.7 s, 6.2 GB).
- [ ] P2a. Before a weak model is blamed: SDXL-Turbo and SD 3.5 by stable-diffusion.cpp, SD 3.5 with 40 steps, Z-Image with 8 steps and by stable-diffusion.cpp with 4 and 8. Same prompt and seed.
- [ ] P3. Where two models are close or one seed contradicts the other, a third seed (44). One picture alone does not move a model.
- [ ] P4. The best model for each kind of picture (see the next section), proposed to the owner, who decides; then the table "OpenTail Approved" on the [samples page](../../diffusion-samples/README.md).
- [ ] P5. A model is proposed for retirement only if it fails with both seeds and nothing else speaks for it: speed (SDXL-Turbo takes 27 s), memory (Z-Image-Turbo needs 6 GB), or changing pictures with words (Klein). Its files stay until the owner says otherwise.

## The best model for each kind of picture

**Owner, 2026-12-23: "what we will try to pick is the best model for the type of picture".** This replaces one ranking for everything (P4).

**Owner, later the same night: "Krea-2 is the overall winner, quality is better across the board for me".** So Krea-2 Turbo with 6 steps (about 186 s at 512x512) is the first choice for a good picture; the table says where another model is
worth a look, and which one is quick. A model is only proposed for retirement if it is the best, or the best for its speed, at no kind of picture (P5).

| Kind of picture | Judged on | Best so far | Quick choice |
|---|---|---|---|
| People, groups, faces | friends, seeds 42 and 43 | Krea-2 Turbo ("the quality winner here", owner) | FLUX.2 Klein 4B |
| Watercolour, places | harbour, all seven drawn | Krea-2 Turbo for light and composition; FLUX.2 Klein 9B and 4B close | SDXL-Turbo, 29 s; FLUX.2 Klein 4B, 102 s |
| Watercolour, animals | hare and tortoise | Krea-2 Turbo so far (Qwen and Z-Image still to come); then FLUX.2 Klein 9B and 4B: "did a very nice job" (owner) | FLUX.2 Klein 4B, 69 s |
| Watercolour, people | portrait | Krea-2 Turbo for character, FLUX.2 Klein 9B and 4B for the paint; Z-Image-Turbo excellent too (Qwen and SD 3.5 still to come) | FLUX.2 Klein 4B, 98 s; SDXL-Turbo, 48 s |
| Anime | bus stop | **FLUX.2 Klein 9B, "most interesting" (owner)**, 135 s; Krea-2 Turbo has the truest 1990s look, Z-Image-Turbo the most dramatic one | FLUX.2 Klein 4B, "not bad" (owner), 65 s |
| Writing in the picture | the fisherman's sign, menu | open | open |
| Hands doing something | scarves, hands | open | open |
| Counting and placing things | bottles, apples | open | open |

- [ ] B1. Fill the table from the pictures there are. The Qwen prompts (menu, bottles, hands) go to the other models only where a row would otherwise be empty.
- [x] B1a. Krea-2 in the chat server, and with it FLUX.3 Klein, Mage-Flow Turbo and Qwen-Image 2.1, which also edits there (2026-12-25). Drawn through `POST /v1/images/generations` and `/edits` beside a small chat model,
  integrated GPU, 256x256: all five pictures the same as `stingray image`'s, byte for byte. A `flux-3-…` file was taken for a FLUX.1 before. Mage-Flow Edit Turbo edits there too, since its admission later that day. Not tried on the processor.
  **Beside the real Qwen4-35B-A3B Q4_K_M** on the processor (2026-12-25, pictures on the chip, chosen by the server itself, one run each): the same four 256x256 pictures, again byte for byte. Asked in the chat for "a small red fishing boat in a quiet harbour
  at sunrise", Qwen4 wrote the prompt, chose 768x576 and answered with the picture: Mage-Flow Turbo 61.0 s, Qwen-Image 2.1 Turbo 173.6 s, FLUX.3 Klein 189.6 s, Krea-2 Turbo 190.2 s, all four right by eye. 18.2 to 22.7 GB stayed available, and a one-word
  answer after it took 1.0 to 1.2 s. Not timed: chatting while a picture is drawn.
- [ ] B2. The table, once the owner agrees, on the [samples page](../../diffusion-samples/README.md) with one picture for each row.

## Watercolour by every approved model

**Owner, 2026-12-23: "see if the models are any good at doing watercolour style".** 512x512, seed 42, our code on the graphics chip. The prompts name the style and nothing about how it looks, so a model has to know it.
Z-Image draws with 8 steps here, because 4 leave coloured patches.

| Name | Prompt |
|---|---|
| harbour | a watercolour painting of a small fishing harbour at sunrise |
| portrait | a watercolour portrait of an old woman in her garden, smiling |
| hare (the owner's challenge) | a watercolour painting of a hare and a tortoise, with a painterly surround fading to white paper |

What counts, written down before the first picture: **paint** (washes, soft edges that run into each other, white paper left showing; not a photograph with a filter, not an oil or a digital painting), **drawing** (boats,
face and hands make sense), **pleasing** (would one hang it up?), and **nothing extra** (made-up signatures, brushes and pencils lying on the picture, frames).

- [ ] S1. All three prompts by all seven. One sheet per prompt.

  | Model | Harbour | Portrait | Hare and tortoise | Time (busy PC) |
  |---|---|---|---|---|
  | Krea-2 Turbo | **Excellent**: the best light and composition so far, sound boats; made-up letters on the bow | **Excellent**: the face with the most character | **The best so far**: a true hare, a tortoise that looks up at it, a misty surround that breaks into splashes on white paper | 298.1, 298.3 s (old build), portrait 266.9 s |
  | FLUX.2 Klein 9B | **Excellent**: washes, paper grain, white edges, sound boats | **Excellent**: warm face, roses, white edges | **Excellent**: a true hare with long legs, a wash fading to white paper | 152.3, 147.1 s; portrait about 139 s without the 51 minutes the PC slept |
  | FLUX.2 Klein 4B | **Excellent**, the same style; a made-up signature | **Excellent**, hardly to be told from 9B | **Excellent**: a wash fading to white paper, both animals sound; more a rabbit than a hare | 102.1, 98.0, 68.7 s |
  | SDXL-Turbo | Good: loose washes and drips, a real painter's harbour; paper toned, no white left | **Very good**: warm, truly painted, one large face is no trouble | A true hare, beautifully painted; the tortoise small at the edge, half of a second one, a made-up signature, no fading to white | 29.1, 47.6, 26.7 s |
  | SD 3.5 Medium | **Very good** (the owner agrees): wet washes, light on the water; the masts are a little odd | | Mixed: fades to white well, but the tortoise has a pale head with a bulging eye and the hare is half hidden | 189.4, 175.7 s |
  | Qwen-Image 2.1 Turbo Q5_K_M | Good and full of mood, nearer to pastel than to watercolour | | | 213.8 s |
  | Z-Image-Turbo, 8 steps | Weak: almost a photograph with a little grain; made-up letters on the bow. "Does not understand watercolour" (owner, on the harbour) | **Excellent**, and a real watercolour: loose washes, white paper in the flowers, a warm, sound face | | 133.8 s |
  | FLUX 3 Klein, quick model (2026-12-24) | Good: a real watercolour sky and paper edge, tight drawing; the boat's stern is muddled, and it is more an anchorage than a harbour | **Very good**: a warm, sound face, the garden in loose washes; the face and shirt nearer to a careful illustration | Mixed: a fine wash fading to white; a stiff hare drawn hair by hair, a tortoise with a small smooth head and hardly any legs, a made-up signature | 105.5, 101.2, 102.1 s (quiet PC), 3.3 GB |
- [ ] S2. Marks, and which model to use for it; on the samples page.
- S3, dropped (the full model is not approved): The full Qwen-Image 2.1 on the better of the two prompts, if it is still in the running (F5).

## Anime by every approved model

**Owner, 2026-12-23: "we could also try anime style. Think of something specific, that could split the field".** 512x512, seed 42, our code on the graphics chip, one prompt (`bus stop`):

> a 1990s hand-drawn anime film still, a woman with short silver hair in a red raincoat holding a transparent umbrella at a rainy night bus stop, a giant black cat asleep beside her, neon signs reflected in the puddles

What counts, written down before the first picture: **the era** (flat painted colours, ink lines and a painted background; not a 3D render, not glossy digital art, not a photograph), **the umbrella** (one can see her through it, and a sound hand holds it),
**the colours** (silver hair, red raincoat, black cat), **the cat** (giant and asleep), and **the puddles** (they reflect the signs that are there).

- [x] A1. All seven, one sheet.

  | Model | Era | Umbrella | Colours | Cat | Puddles | Time (busy PC) |
  |---|---|---|---|---|---|---|
  | Krea-2 Turbo, 8 steps | **the best**: flat cel colour, a real film still | tinted, not clearly see-through; sound hand | all right | giant, asleep sitting up | good | 246.1 s |
  | FLUX.2 Klein 9B | ink lines and flat colour, but modern | see-through, sound hands | all right | **the best**: giant, curled up asleep | good | 134.7 s |
  | Qwen-Image 2.1 Turbo Q5_K_M | painterly, partly like 3D | see-through | all right | giant and asleep, but a dark lump | good | 175.0 s |
  | Z-Image-Turbo, 8 steps | **very good**, dramatic | see-through, sound hand | all right | by far the biggest, but wide awake | good | 113.8 s |
  | SD 3.5 Medium | very good, fine mood and light | see-through, nobody holds it | all right | small and awake | very good | 170.5 s; her face is a smudge |
  | SDXL-Turbo | surprisingly true to the era | red, nobody holds it: wrong | the cat is brown: wrong | small, awake, misshapen: wrong | some | 45.3 s |
  | FLUX.2 Klein 4B | ink lines and flat colour, but a modern manga look | see-through, sound hand | all right | large, not giant; lying down, one eye half open | good | 65.0 s |
- The owner on the first five, 2026-12-23: "all are good, 9B is most interesting, 4B not bad, Krea-2 also, turbo is weaker to me personally" (taken to mean SDXL-Turbo).
- [ ] A2. Marks, and the row "Anime" in the table above. Where two are close, a second seed (43).

## Krea-2 Turbo faster

**Owner, 2026-12-23: "Krea-2 Turbo is great. Are there any levers to improve its performance?"** 297.0 s for 512x512, the slowest of the good ones. No loss of quality is accepted without the owner's eye.

- [x] T1. Where the time goes, stage by stage (512x512, friends, seed 42, one run of each build, `--verbose`):

  | Stage | Build before (ran first) | New build (ran second) |
  |---|---|---|
  | Reading the prompt | 6.4 s | 2.3 s |
  | Opening the drawing model | 1.0 s | 0.5 s |
  | First step, with loading the weights | 56.1 s | 38.1 s |
  | Each later step (mean of 7) | 32.3 s | 31.8 s |
  | Last layer, decoder, file | about 8 s | about 7.5 s |
  | **Whole picture** | **298.8 s** | **271.3 s** |

  - The new build is only 0.5 s a step faster (under 2%). The rest of the 27 s is most likely the files being in memory already for the second run, so it is **not** counted as a gain.
  - The drawing steps are about 94% of the time. The guess of 65 to 115 s outside them was wrong: it is about 16 s, so T2 can save little.
  - The two pictures differ by 0.80 of 255 on average (largest 121, 1.3% of the values by more than 10): to be looked at by eye before the change is pushed.
- [ ] T1a. Every operation of one block on its own (32 s a step = 1.13 s a block): what is not a weight product, and what a product costs beside the F16 one.
  Old build, 1052 rows, one block 1246 ms (the new build's run was disturbed by a compile and does not count):

  | Part | ms | What stands out |
  |---|---|---|
  | `gate`+`up` [32768x6144] | 468 | 2.3 ms per million weights, like the other products |
  | `down` with the gate built in [6144x16384] | 371 | 3.7 ms per million: the gate is worked out again for each of the 96 tiles of outputs |
  | `q`, `gate`, `out` | 251 | |
  | `k`, `v` | 39 | |
  | attention | 52 | |
  | q/k norm and positions | 87 | far too much for so few numbers: 64 threads read 64 places 512 bytes apart |
  | everything else | 22 | |
  | One block, all operations in one batch | 512 (1052 rows) | 1024 (4124 rows) |
  |---|---|---|
  | Build of this afternoon | 1113 ms | 4962 ms |
  | With T1b | 1059 ms | 4749 ms |
  | With T1b and T1c | see below | not measured as a whole; about 4470 ms from the parts |

  Whole block at 512, old and new in turn, median of 12 each: **1134, 1133 ms before; 1011, 1028 ms after: 10% less.** Single operations wobble by up to 20 ms from run to run, so only the whole block counts.
- [x] T1b. The norm (`QKNorm`) and the positions (`Flux2DRoPE`) with neighbouring threads on neighbouring values. Same inputs, outputs and formulas; also used by FLUX.1, Qwen-Image, SD 3.5, HunyuanVideo, Z-Image and LTX-Video. Norm 39.2 to 2.8 ms, positions 21.2 to 2.5 ms at 512; 152 to 16 and 95 to 10 ms at 1024. Agrees with plain C# within 2e-5 for five head sizes (`VulkanHeadNormRopeTests`, 5 of 5).
- [x] T1c. The gate worked out once before the `down` product (from 64 rows and 512 outputs): 307 to 228 ms at 512, 1097 to 821 ms at 1024. Also used by Klein and Qwen-Image 2.1. 141 tests run, 0 failed (6 more skipped: only for chips without half precision).
- [x] T1d. The noise levels are Krea's own now (`torch.linspace(1, 0, steps + 1)`, shifted by e^1.15, in Krea's `sampling.py`, and the same in diffusers' `Krea2Pipeline`). Ours were copied from stable-diffusion.cpp,
  whose eighth step goes from 0.003 to 0: 32 s for 0.3% of the noise. `--steps` is accepted. To be judged by eye: 8 of Krea's steps against the old 8, and 7, 6 and 5.
- [x] T1e. The matrix products themselves (2026-12-24, `SgemmAhead*` in `Shaders.cs`): each thread group fetches the next weights while it works on the last ones. For F16 and Q4_K weights, and for other packed types after unpacking once the
  product is large enough. One block at 1052 rows, old and new in turn, twice: **994, 997 ms before; 558, 575 ms after**, 27.8 to 15.6-16.1 s a step. Krea-2 Turbo, 6 steps, 512x512: 186 s before (files in memory), 113 to 120 s after, 7.8 to 8.2 GB.
  Same picture by eye; mean difference 0.87 of 255. Tests: 221 in ten classes, 9 skipped by design, 0 failed. Not measured yet: the block at 4124 rows (1024x1024).
- [x] T1f. Krea-2 and Qwen-Image 2.1 use the graphics chip with `--backend auto`; they stayed on the processor unless told `vulkan`, which is what Bullshark's Local Studio ran into (3 steps in 4 min 22 s).
- [x] T1g. Klein 4B's weights are BF16, which T1e's kernels do not read. They are now turned into half precision while they are loaded (`QuantizedGpuUpload.TryUploadBf16(asHalf)`): the same memory, and no new kernel. FLUX.2 Klein 4B, 4 steps, 512x512, files in
  memory, old and new in turn: **60.0, 60.8 s before; 49.4, 50.4, 51.8 and 61.7 s after** (the last one started its first step 10 s late while another build ran), 9.6-10.3 to 6.6-7.4 s a step, 9.7 GB at the peak both times. Same picture: mean difference 0.24 of 255,
  largest 27. The product is as exact as before (`Bf16AsHalfUploadTests`: error 4.47e-4 both ways); chip against processor on the real weights passes (`Flux2KleinGpuParityTests`, 29 s). The video models' text encoder keeps BF16: its large values were not checked in half precision.
- [x] T1i. Attention (2026-12-24, `AttentionAhead128` in `Shaders.cs`), for every model with heads of 128 values: Krea-2, FLUX.1 to 3, Qwen-Image, Z-Image, Wan. It did 0.4 to 0.5 TFLOP/s where the products reach 1.8: every 64 queries were read again for
  every 64 keys. Now half precision, the queries kept in shared memory, and the next keys and values asked for ahead. Median ms, with packing the inputs by head:

  | Rows | 24 heads (FLUX 3, Klein 4B), before | after | 48 heads (Krea-2), before | after |
  |---|---|---|---|---|
  | about 1050 (512x512) | 26 | 17 | 52-73 | 43 |
  | about 4125 (1024x1024) | 522 | 229 | 1032-1036 | 511 |

  A whole Krea-2 block: 560-590 to 541 ms at 512x512; **2996-3031 to 2462 ms at 1024x1024, 18% less** (random numbers of the right size, not a picture).
  Real pictures at 512x512, one run each: a step 15.7 to 15.3 s with Krea-2 and 6.2 to 5.8 s with FLUX 3. The Krea-2 picture is the same to the eye (1.2 of 255 on average).
  **How exact.** Two faults of the first version, both found with real weights:
  - It added 32 products at a time in half precision: relative error 7.2e-4, Klein 4B 1.6 to 2.0% from the processor instead of 0.8 to 1.7% (its check failed at 2%). Now 8 products for a score and 2 for an output: 3.0e-4, no slower, Klein 1.1 to 1.6%.
  - Krea-2's first layer has scores up to 31,589, only a little apart (its other layers: up to 36). Half precision cannot tell those apart: that layer's result was 30% off, and in the picture one man looked the other way.
    The kernel now works out the largest score a tile could have, from the lengths of its queries and keys, and leaves tiles above 100 to the fp32 kernel: 340 of the first layer's 816, none in the ten other layers looked at. The first layer is now 0.17% off.
  `VulkanAttention128Tests` 7 of 7 against the processor; the two with such scores are 24 to 28% off without that check.
  Tried and dropped, as they gained nothing: working through the keys in blocks that fit the cache; fewer heads per dispatch; keeping the packed inputs in the chip's own 256 MB.
- [x] T1h. Packed types other than Q4_K use T1e's kernels from far fewer rows than before (2026-12-24; `UnpackOnceFrom` in `VulkanBackend.cs`), as unpacking the weights once pays much earlier with them. Bench, random weights, median ms of 5,
  left packed against unpacked first, 4096 outputs of 4096 weights at 1056 rows (a 512x512 picture): Q8_0 44 to 22, Q6_K 44 to 22, Q5_K 32 to 22, Q3_K 29 to 21, Q4_0 26 to 20. With 12288 weights each: 111-188 to 60-62.
  Before, Q8_0 and Q4_0 left them packed up to 1216 rows, which is every 512x512 picture. No picture timed.
- [x] T2a. The converter of Krea-2, Qwen-Image and Wan (`WanVaeDecoder3D`), on the processor (2026-12-24). Half of its time was one step: attention over the 4,096 places of the smallest picture, one number at a time from places far apart. It now uses
  the same kernel as Qwen-Image 2.1's converter (`AttendPositions`, shared), and the norm works on neighbouring places. 512x512, Krea-2's own weights, noise as input: **whole converter 5.9-7.7 s before, 2.5-3.6 s after**; attention 3.0-3.3 s to 0.09 s; norm 27-41 to 14-20 ms.
  Values differ by 2.5e-6 at most. In a real Krea-2 picture the part after the last step went from 7.2 to 4.3 s; a whole one with 6 steps now takes 106.4 s (one run, files in memory). Attention grows with the square of the picture's area, so at 1024x1024 it would have been 16 times as long; not measured. `WanVaeKernelTests` 5 of 5.
  HunyuanVideo's converter has the same slow loop; left, as video is not worked on now. Wan's real-weights tests did not run: they look for its file inside the repo, where it is not.
- [x] T2b. 3x3 convolutions on the chip (2026-12-24, `Conv3x3Ahead`): the converters of FLUX.1 to 3, Z-Image, SD and SDXL, and the networks of SD 1.5 and SDXL. Pixels and weights are first put in the order in which the kernel reads them.
  All 3x3 convolutions of a 512x512 picture (bench): **4.1 to 2.4 s**. **The numbers are exactly the old ones**: the pictures of Klein 4B, SDXL-Turbo and SD 1.5 are the same files, byte for byte.

  | 512x512, seed 42, one run each | Before | After |
  |---|---|---|
  | SDXL-Turbo, a step after the first | 1.79 s | 1.53 s |
  | SDXL-Turbo, converter | 5.3-5.7 s | 3.8 s |
  | SD 1.5, 20 steps | 60.7 s | 52.5 s |
  | Klein 4B, after the last step (converter and saving) | 6.1-7.4 s | 5.4 s |
  | Peak memory: Klein 4B, SDXL-Turbo, SD 1.5 | 9.7, 11.8, 4.1 GB | 10.2, 12.1, 4.8 GB |

  A version in half precision took 1.6 s in the bench, but moved 3% of an SDXL picture's values by one step of 255 and 17 to 29 of 786,432 by up to 4.6; not kept. `VulkanConv3x3Tests` 8 of 8 against the processor (1e-6).
- [x] T1j. Loading the weights onto the chip (2026-12-24, `GpuBuffer.CreateForUpload`, `IComputeBackend.UploadHalf` with a fill). On integrated graphics the weights now go straight into shared memory, several parts at a time, where before they were
  copied into a staging buffer and then copied again by the chip; and what has to become half precision is converted into that memory, without an array of its own. Klein 4B's 7.8 GB: 3.6 to 2.3 s. A bench found products as fast from shared as from the chip's own memory (1, 64 and 1056 rows).

  | 512x512, one step, seed 42, files in memory, new and old in turn, twice each | Before | After |
  |---|---|---|
  | Krea-2 Turbo, whole picture | 27.4, 27.3 s | 26.3, 26.0 s |
  | SDXL-Turbo | 16.1, 16.0 s | 13.4, 12.9 s |
  | Klein 4B | 22.5, 22.4 s | 20.8, 20.7 s |

  With the files not in memory yet (a fresh copy for every run), Krea-2 took 45.3 and 45.1 s before, 43.4 and 44.7 s after.
  This is saved once per picture, whatever the number of steps. The pictures are the same files, byte for byte; peak memory is the same (8.2, 12.3 to 12.6 and 10.1 to 10.2 GB). Separate graphics cards keep the staging copy; not run on one.
  An upload while a batch is being recorded is now refused with an error on every device: with a staging copy it would destroy the recording, and on integrated graphics it would have gone unnoticed. `VulkanUploadTests` 6 of 6.
- [x] T1k. Files that are not in memory yet, as after a restart (2026-12-24, `ModelReadAhead`): Krea-2, FLUX.2 Klein, FLUX.3 Klein, Qwen-Image 2.1, SD 1.5 and SDXL. A mapped file was read a little at a time, when each layer was reached, while the chip waited.
  Now a thread reads it ahead at the disk's own speed (0.55 GB/s here, a SATA SSD), in the order of use: files list layers 10 to 19 before layer 2, and Krea-2's text part last though it is used first.

  | 512x512, one step, seed 42 | Files not in memory, before | after | Files in memory, before | after |
  |---|---|---|---|---|
  | Krea-2 Turbo | 43.3, 45.3 s | 37.4, 37.2 s | 25.1, 24.9 s | 25.2, 25.2 s |
  | FLUX.2 Klein 4B | 47.8 s | 36.8 s | 21.4, 21.1 s | 21.8, 21.3 s |
  | SDXL-Turbo | 25.2 s | 18.6 s | 12.0, 11.9 s | 12.1, 12.2 s |

  Every run without the files in memory had a fresh copy of them. The pictures are the same files; peak memory is the same (the cache is the system's, not the program's). FLUX.3, Qwen-Image 2.1 and SD 1.5 were not timed.
  A file is only read ahead if there is free memory for it twice, once for the cache and once for the copy on the chip. `STINGRAY_PREFAULT=0` turns it off.
- [x] T1l. The first step waited until every layer was in place (2026-12-24, `DeviceLayers`). On integrated graphics an upload is a write to shared memory, so a thread of its own now places the later layers while the chip computes the first ones:
  Krea-2, FLUX.3 Klein, FLUX.2 Klein (4B and 9B) and Qwen-Image 2.1. That thread may only upload; anything that computes on the chip is refused there. Separate graphics cards upload everything first, as before.
- [x] T1m. SDXL-Turbo's file is in half precision, and so is the chip's copy: the weights now go straight from the file to the chip, without the detour through 32 bits (`IWeightLoader.TryGetHalf`). SD 1.5's file is in full precision, so nothing changes there.

  | 512x512, seed 42, files in memory, old and new in turn | Steps | Before | After | Peak memory, before / after |
  |---|---|---|---|---|
  | Krea-2 Turbo | 1 | 26.5, 25.6 s | 24.4, 22.4 s | 8.5 / 8.5 GB |
  | FLUX.2 Klein 4B | 1 | 23.5, 23.1 s | 20.7, 20.3 s | 10.2 / 10.2 GB |
  | FLUX.2 Klein 9B | 1 | 33.4, 33.2 s | 31.9, 31.8 s | 9.0 / 9.0 GB |
  | Qwen-Image 2.1 Turbo Q5_K_M | 8 | 88.9, 89.3 s | 87.6, 87.3 s | 8.3 / 8.4 GB |
  | FLUX.3 Klein, quick | 1 | 13.5, 13.4, 14.0, 13.4, 13.4 s | 14.1, 12.4, 12.7, 12.6, 12.5 s | 3.5 / 3.5 GB |
  | SDXL-Turbo (T1m) | 1 | 13.7, 13.4 s | 12.2, 10.9 s | **12.4 / 10.6 GB** |

  Saved once per picture, whatever the number of steps. All pictures are the same files, byte for byte. Tests: `DeviceLayersTests`, `HalfPrecisionUploadTests`.
- [x] T1n. Reading the prompt runs on the processor. Its product (`PackedSgemmF32.GemmQuant`) took each group of six rows from places thousands of values apart; from 512 rows on, 96 rows at a time are now copied next to each other first, and so are the results (2026-12-24). The bits are the same.
  BF16 weights, best of 12 (4 for the long ones), old and new in turn, twice, average in ms:

  | Rows | 9728 x 2560, before / after | 2560 x 9728 | 2560 x 2560 |
  |---|---|---|---|
  | 480 (as before) | 38 / 37 | 47 / 44 | 12 / 13 |
  | 512 | 41 / 40 | 51 / 42 | 14 / 12 |
  | 1100 | 95 / 84 | 130 / 86 | 25 / 22 |
  | 4096 | 416 / 328 | 518 / 343 | 112 / 89 |

  FLUX.2 Klein 4B, whose prompt always has 512 rows, one step, 512x512: 21.5, 21.5, 21.5 to 20.9, 20.9, 20.8 s, the same picture and peak memory. Krea-2's and FLUX.3's prompts are shorter and gain nothing. Pictures drawn on the processor and the vision encoders use the same product; not timed.
- [x] T1o. All eight models timed again on the final build (2026-12-24, `99c11263`): the table is in [the samples page](../../diffusion-samples/README.md#time-and-memory).
- [x] T1p. All ten models timed on the GPU and on the processor (2026-12-24, `d314e4c7`), with the part of the run the GPU works and the peak memory: [the samples page](../../diffusion-samples/README.md#time-and-memory). Pictures before and after that day's speed work: SD 1.5 the same, Krea-2 and Qwen-Image 2.1 at most 1 of 255 apart, SDXL-Turbo 1.7 of 255 on average (its prompt reader differs by 3 in a million, and four half-precision steps enlarge that).
- [x] T2. The picture converters of Krea-2, Qwen-Image and Qwen-Image 2.1 on the graphics chip (`WanConverterOnDevice`, commit `2ed43cec`, 2026-12-24). They were the last ones on the processor; the owner: "it's 9 seconds every single time for that
  model". The one attention step stays on the processor (about 0.1 s). Real weights, one picture:

  | Model | Size | Processor | Chip | Largest difference, of 255 |
  |---|---|---|---|---|
  | Qwen-Image 2.1 | 512x512 | 9.9 to 10.0 s | 4.6 to 5.0 s | 0.15 |
  | Qwen-Image 2.1 | 1024x1024 | 34.3 s | 21.3 s | 0.21 |
  | Krea-2 (also Qwen-Image) | 512x512 | 2.9 to 3.1 s | 1.4 to 1.5 s | 0.001 |
  | Krea-2 (also Qwen-Image) | 1024x1024 | 13.4 s | 6.3 s | 0.001 |

  Tests: `WanConverterOnDeviceTests` (made-up weights) and `WanConverterOnDeviceRealWeightsTests` (4 of 4). Videos still decode on the processor.
- [x] T2b. SDXL and SD 1.5: the network goes to the chip while the prompt is read (`UploadsAhead`), and the CLIP readers multiply the file's half-precision weights as they are (`HalfInFile`); commit `d314e4c7`, 2026-12-24. SDXL-Turbo, 4 steps, 512x512, whole
  runs: 16.7 and 16.7 s before, 11.8 and 11.3 s after; peak 10.5 to 9.1 GB. The readers' output differs by 3 in a million, the picture by 1.7 of 255 on average (chip against processor before: 2.1).
- [x] T2c. The same early start for FLUX.2 Klein, Krea-2, FLUX.3 Klein and Qwen-Image 2.1: their layers already go up on a thread of their own, but only after the prompt was read. Only where memory has room for both (`UploadsAhead.HasRoom`), so not beside
  Qwen4 on a full PC.
  Built, measured and taken out again on 2026-12-24: slower or level on all four models tried, old and new in turn, two runs each. Klein 4B with 4 steps 38.6 and 38.7 s without, 41.2 and 40.0 s with, and 12.7 GB instead of 10.1;
  with one step Krea-2 22.3 and 22.1 s against 23.3 and 23.4, FLUX.3 Klein 12.5 and 12.3 against 13.0 and 12.4, Klein 9B 31.4 and 30.8 against 32.1 and 32.0. Not timed for Qwen-Image 2.1. Likely, not measured: the prompt's reader and the
  uploads share the same memory, so each slows the other. SDXL and SD 1.5 keep theirs, where it helped (SDXL-Turbo from 16.7 s down to 11.8 and 11.3 s, together with reading the half-precision weights straight from the file).
- [ ] T2d. The last second of every run frees memory. The network's weights could be freed while the converter computes; that needs a free that is safe beside a recorded batch.
- [ ] T2e. Fewer steps with a better sampler for SD 1.5 and SD 3.5 (20 steps each). It changes the pictures, so they are judged by eye.
  SD 1.5 has it since 2026-12-24 with the LCM add-on (T2h): 4 steps, 12.5 s with loading in place of 55.9 s. SD 3.5 is open.
- [x] T2f. `stingray image` took `--mask` and `--control-net` and did nothing with them (found 2026-12-24). Connected the same day, chosen while the owner was away:
  - Masks for SD 1.5 and SDXL (`InpaintMask`): the kept part is held to the given picture in the model's space at every step (as stable-diffusion.cpp does), and put back pixel by pixel at the end, with a seam of 8 pixels inside
    the white part. Filling the hole with the colours around it first was tried on four pictures and left out: no better. Models with 4 or 5 steps draw a background of their own; Realistic Vision fits it in.
  - ControlNet for SD 1.5: `--control-net`, `--control-image`, `--control-strength`, and `--canny`, which finds the edges itself (the steps and thresholds of OpenCV's `Canny(100, 200)`, read against its source, 4.x of that day; its output was not compared).
    Fault found: the pass without the prompt used the ControlNet's answer to the prompt. Now each has its own, as in stable-diffusion.cpp; a step costs one more ControlNet pass. 88.7 and 96.5 s, 7.9 GB.
  - Every other model refuses the options by name, and so does `POST /v1/images/edits` when it is sent a `mask` (it used to change the whole picture). OpenAI's masks are transparent pixels, which our PNG reader drops: open.
  - Also found: `--strength 0.8` with 5 steps left out no step, a rounding slip (`StartStepFor`).
- [x] T2h. Add-ons (LoRA) for SD 1.5 and SDXL, `--lora file.safetensors:0.8` (`LoraWeights`, 2026-12-24). They are worked into each weight as it is read, so memory stays the same (4.8 GB with the LCM add-on, SD 1.5).
  `DiffusionLoraApplier`, which was there before, is called by nothing and cannot match the names that real files use; it stays until the owner says it may go. Not covered: other kinds (LoHa, LoKr, DoRA), GGUF checkpoints, the other model families, the server.
  Tried on 26 pictures on 2026-12-24 (512x512, integrated GPU, files in memory, one run each, looked at). LCM add-on, 4 steps: SD 1.5 11.7 to 12.1 s (18.4 s for the first, which read the file), Realistic Vision 11.3 to 12.0 s;
  8 steps at guidance 1.5: 26.1 to 26.8 s; 20 steps without it: 53.7 to 54.1 s. Pictures: [samples](../../diffusion-samples/README.md#steering-a-picture). With ControlNet and the add-on together the processor (18.2 s) and the chip (10.4 s) draw the
  same picture at 384x384. SDXL base at 512x512 with guidance 5 draws "a red fox in snow" as two panels, as it does below its own size; at 1024x1024 it is one clean picture with 5 and with 7.5 (looked at).
- [x] T2g. One command that checks every model: `scripts/check-images.ps1` draws the 16 commands of the download guide at half their size and compares them with stored pictures
  (`docs/diffusion-samples/check`). First full run against them on 2026-12-24, `a36fa870`, integrated GPU: all 16 the same to 32 to 46 dB, 13 minutes, peaks from 2.8 GB (Realistic Vision) to
  12.5 GB (SDXL base). It does not cover the server, the processor (`-Backend cpu` does that by hand), or the sizes people use.
- [x] Q0. **Inputs rounded to 8 bits on the processor.** Products of a GGUF matrix with few rows, among them the time modulation, still round their inputs in FLUX.1, Z-Image, Wan, HunyuanVideo, LTX-Video and Stable Audio (`QuantizedWeightCache.Linear` without `allowQ8: false`). In the first Qwen-Image that moved a step's result by 9% (2026-12-24, fixed there). For each: one pass on the processor against the chip, with and without, and what it costs in time.
  - [x] Q0a. FLUX.1 (2026-12-25, schnell Q4_K_S, 512x512): one step moved by 9.3% (relative distance to the exact one), all of it in the large products, which the repacked Q4_K kernel rounds. Now exact, without unpacked copies in memory. Four steps:
    27% from the chip's result before, 13% now (where the rest comes from was not looked into). It costs time: 114.2 and 119.0 s before, 158.2 and 163.4 s now, peak 24.2 and 24.1 GB. Kept for correctness; the chip's picture is byte for byte the same.
  - [x] Q0b. Z-Image Turbo (Q4_0, same day): only the products with few rows were rounded, 0.35% for a step. Now exact: 111.2 s before, 96.8 s now (one quiet run each), 7.1 and 6.9 GB. Those few products run on the processor in a chip run too, so its picture changed slightly (0.9 of 255 on average).
  - [x] Q0c. Wan (2026-12-25, one frame of 256x256, 2 steps). 2.2 14B Q4_K_S: 6.5% off after two steps; now exact. 47.5 s before, 62.2 and 63.1 s now; memory of its own 7.4 GB before, 1.4 GB now.
    2.1 1.3B Q4_0: the same result with and without. Not measured: 2.2 on the chip, where it unpacks to more than 34 GB and the PC ran short of memory.
  - [x] Q0d. HunyuanVideo, LTX-Video and Stable Audio (2026-12-25): exact is now the default of `QuantizedWeightCache.Linear`, so these three and every future model get it without asking; only FLUX.2 [dev] still asks for rounded inputs.
    Not measured: the files here for the three hold no quantized weights, so nothing changes for them. Their GGUF files will be slower and exact.
- [ ] Q1. Better pictures from the models off the list (owner, 2026-12-24):
  - [x] Q1a. SD 1.5's guidance is 5 when none is given, not 7.5 (`StableDiffusionPipeline.DefaultGuidance`). SDXL base too, since the owner said yes on 2026-12-24 (`SdxlPipeline.DefaultGuidance`).
  - [x] Q1b. A photo version of SD 1.5, "if it's not reported to be too slow": Realistic Vision V5.1 (half precision, 2.13 GB; the most downloaded of the six looked at; its maker: Euler A or DPM++ 2M Karras, guidance 3.5 to 7), with the maker's
    recommended converter (`vae-ft-mse-840000`, 0.33 GB), which needs `--vae` for SD 1.5. V6.0 is out: 25 and more steps of a sampler that runs the network twice a step. Against SD 1.5 on the same prompts, with times.
  - [x] Q1c. A second pass for faces and hands: draw at 512, enlarge, redraw lightly at 768 or 1024. First by hand with SDXL-Turbo and SD 1.5; an option only if the pictures are better.
    **Tried by hand on 2026-12-24** (512x512 first, seed 42; five friends at dinner and a pianist's hands; one picture each, judged by eye, not yet by the owner):
    SDXL-Turbo's warped faces come out right in all three versions. 768 at strength 0.5: 25.6 and 28.5 s on top of 12 to 15 s, but it moves
    things about. 1024 at 0.25 keeps the picture as it was: 42.4 and 48.2 s more. The hands hardly change. SD 1.5 at 768 and 0.4: a little cleaner, 98.7 s more.
    Peak memory goes from 9 to 14 GB (768) and 19 GB (1024). FLUX.2 Klein 4B draws good faces in 38 s without it. The GPU works for only 25 to 48% of a second
    pass, because the picture that goes in is read on the processor.
    **Approved by the owner the same day** ("much better to have a good result in the end, than speed without meaning"):
    - [x] Q1c-1. The picture that goes in is read on the GPU (SDXL, SD 1.5, FLUX.2 Klein); the converters share their blocks (`VaeGpuBlocks`). Found on the way: the
      FLUX.2 encoder's last norm was looked for under another name and silently left out (there and back 36.3 dB, now 42.3 dB).
    - [x] Q1c-2. One run (`--second-pass`, `second_pass`), model loaded once. SDXL-Turbo 512 then 1024 at 0.25: 36.0 to 36.9 s (3 prompts) and 12.5 GB on the integrated GPU, 79.7 s
      and 28.1 GB on the processor; by hand it was about 54 s and 19 GB. 768 at 0.25: 24.0 s; 768 at 0.5: 27.6 and 28.1 s. Enlarging the inner picture instead of the pixels saved 10 s
      more but came out blurred, with a grid: dropped.
    - [x] Q1c-3. **On by default for SDXL (owner, the same day: "--second-pass 2 should be the default for SDXL")**, for pictures from words up to 512x512. Two more groups (a choir, a market)
      confirm it: in one pass most of the choir's faces are distorted, in two nearly all are right. SD 1.5 stays at one pass ("too slow to be useful").
      The server keeps the size that was asked for: SDXL-Turbo draws 1024x1024 as 512 and a second pass, 36.2 s against 44.5 s in one pass, which also drew about 14 people for "six friends".
    - [x] Q1c-4. A third pass (owner: "what happens with 3 passes?"): once more at 1024 at 0.25, by hand, on the choir. Sharper, but new flaws in the faces, and it started from the same noise as the
      second. Cheaper versions with fresh noise were built and stopped before a result: the owner does not expect three passes to do it and asked for a better model (Lightning, below).
- [ ] L1. The Lightning models (SDXL in 5 steps). First look on 2026-12-24, the choir, seed 7, 5 steps, guidance 1, Euler ancestral, integrated GPU:

  | Model | 512, one pass | 512, then 1024 | 1024, one pass |
  |---|---|---|---|
  | DreamShaper XL Lightning | faces a little off | **48.8 s, the best picture: every face right** | 51.5 s, good faces, dark |
  | RealVisXL 5.0 Lightning | faces off | 50.0 s, very good in front, soft at the back | 59.1 s, dim, people small |
  | Juggernaut Lightning | faces off | dark and soft (not timed: the PC was busy) | the most natural faces, six people for eight (not timed) |

  - [x] L1a. The makers' settings, all in two passes: guidance 2 clears the haze and gives colour (70.5 to 71.4 s); DPM++ SDE Karras at guidance 1 takes 61.1 to 61.5 s and is no better, with one smeared
    face for RealVisXL. **Guidance 2 with a second pass of one step (strength 0.2): 53.4 to 53.8 s, as good by eye.** That is the default for every Lightning model (owner: "yes", 2026-12-24).
  - [x] L1b. Defaults (`SdxlCheckpoint`), times (GPU 53.4 to 53.8 s, CPU 126.8 s), stars and the guide's rows. DreamShaper is the one the guide recommends. No Lightning model spells: "OPEN 3X", "CFEN",
    "OPEN BOO"; the owner noticed it too ("writing did not work though"). FLUX.2 Klein 4B spelled the same sign right in 38 s.
  - [x] L1c. The owner's choice for the approved list, 2026-12-24: "DreamShaper admitted on that basis, and can be added to Bullshark". Juggernaut, RealVisXL Lightning and Realistic Vision stay supported, off the list.
- [x] G1. The smallest first-generation Qwen-Image file (Q2_K, 7.1 GB) in place of Q3_K_S (9.0 GB), as the owner asked on 2026-12-24. Tried the same day: on the processor it matches sd.cpp (one step, cosine
  0.99998), but the graphics chip has no kernel for Q2_K, so 697 of its 841 packed matrices are uploaded as half precision, about six times their size. Decided 2026-12-24: Q3_K_S stays, which the tests use too, and the owner keeps both Q2_K files. The same holds
  for FLUX.1 Dev Q2_K. On the way: the stored prompt data of `QwenImageSdCppParityTests` was not the reference's own; with the right data Q3_K_S matches at 0.99995 (0.99962 before).
- [x] E1. Changing a picture with Qwen-Image 2.1 Turbo (owner, 2026-12-24: "I like that idea", and after seeing the results: **"Qwen-Image 2.1 Turbo is admitted as the editor"**). Built from the makers' own code
  (diffusers `pipeline_qwenimage21.py`, `transformer_qwenimage21.py`, `autoencoder_kl_qwenimage21.py`), compared with stable-diffusion.cpp. The separate Qwen-Image-Edit 2511 (20B, older) is not proposed.
  - [x] E1a. The prompt: `<image1><|vision_start|>`, one `<|image_pad|>` for every 32x32 pixels, `<|vision_end|>`, then the words.
  - [x] E1b. The eye (`mmproj-Qwen3VL-8B-Instruct-F16.gguf`) with its three extra sets of features ("DeepStack") through `ForwardPass`. Found on the way: **`stingray run --image` gave
    Qwen3-VL CLIP's colour scaling, while its file asks for 0.5**. Now the file's numbers are used (`QwenVlColourScalingTests`). Qwen4 in the chat server prepares its pictures separately and was right all along.
  - [x] E1c. `QwenImage21VaeEncoder`, and `ReadPrompt` with given pictures: their latent tokens replace the prompt's states at their places, see all of their picture, and are kept for all steps, on the processor and on the chip.
  - [x] E1d. The noise by the picture and the seed; `-i` and `--qwen-eye` in `stingray image`. Against stable-diffusion.cpp on a 256x256 edit: cosine 0.9994 to 0.9999. Three edits beside Klein 4B and the times: [comparison](../../diffusion-samples/README.md#changing-a-picture-with-words).
  - [x] E1f. Photos (JPG) are read, for `-i`, `--image` and the server: `JpegDecoder`, baseline and progressive, turned upright by the EXIF orientation, without a new package. 109 pictures
    (22 made for the variants, 87 of ours) are byte-identical to libjpeg-turbo 3.1.4.1, at about 40 megapixels a second. CMYK is refused by name. Real runs: a photo stored on its side, through Klein and Qwen3-VL.
  - [x] E1e. Several given pictures on the command line (2026-12-25): `-i a.png -i b.png` with FLUX.2 Klein, Qwen-Image 2.1 and Mage-Flow Edit; other models refuse a second one. The first decides the size, the others are trimmed to its shape, with a note.
    Two edits with two pictures each, by all three models, looked at ([samples](../../diffusion-samples/README.md#two-pictures-in-one-edit)): every model used both. The chat server has Qwen-Image 2.1 since 2026-12-25, with one given picture (B1a). An edit at 1024x1024 takes 590.3 s and 25.7 GB (Klein 4B 264.5 s, 16.3 GB): prompt and picture 110 s, eight steps at 54.4 s, decoding 21 s.
  - [x] E1h. Several given pictures in `POST /v1/images/edits` (`image[]`, as OpenAI's clients send them), since 2026-12-25; until then it took the first `image` and dropped the others without a word. At most four (our choice, for the memory; tried with two). SDXL redraws one and refuses more. Two pictures through Mage-Flow Edit over HTTP: the same as `stingray image`'s, byte for byte.
- [x] T3. Fewer steps than 8, with tonight's build and Krea's noise levels, 512x512, seed 42 (scarves 43), one picture each:

  | Steps | Friends | Scarves | Fisherman | By eye, hands and faces enlarged |
  |---|---|---|---|---|
  | 8 | 242.0 s | 246.6 s | 243.3 s | six sound faces, a natural handshake, OPEN |
  | 7 | 213.5 s | 216.8 s | 215.7 s | no loss seen; the woman's glove turns yellow |
  | 6 | 185.9 s | 187.2 s | 186.5 s | no loss seen |
  | 5 | 156.6 s | 158.8 s | 159.4 s | very close; the hands at the table a touch softer |
  | 4 | 135.5 s | 131.3 s | 131.4 s | still six sound faces, a natural handshake, OPEN; knitwear and food streaky, hands at the table softer. Quicker than FLUX.2 Klein 9B (147 s) |

  - Whole pictures with 8 steps: 242 to 247 s now, against 271 s (quiet PC, files in memory) and 288 to 299 s before. 8.4 to 9.0 GB.
  - Harder prompts with 8, 6 and 4 steps (seed 42, friends 43): 243 to 249, 186 to 189 and 130 to 135 s.

    | Prompt | 6 steps | 4 steps |
    |---|---|---|
    | A pianist's hands | as good as 8 | hands still sound, but the shirt cuffs are gone and the shadows fill up |
    | Menu on a chalkboard | every letter and price right | every letter and price right; less chalk dust |
    | Anime bus stop | as good as 8 | good; the neon signs melt a little |
    | Friends, seed 43 | six sound faces | six sound faces, softer |

  - So over seven pictures 6 steps show no loss, and 4 steps lose fine texture but no hands, faces or letters. The default was left at 8, what the model was distilled for, until the owner decided.
  - The owner, 2026-12-23: "I cannot tell the difference between 4 steps and 8". Later the same night: "I'll trust that 6 steps on Krea-2 is actually good". **So 6 is the default now**; 8 and 4 through `--steps`.
- [x] T3a. Friends at 1024x1024 with 4, 6 and 8 steps, to confirm it there. 2026-12-25, seed 42, quiet PC, one run each: 288.2, 433.3 and 565.1 s, 9.5 to 9.9 GB. Six sound faces each time; 6 looks as good as 8, 4 is a little softer. **6 stays the default at this size too.**
  The fisherman with 6 steps: 426.7 s, OPEN, both hands right. A step takes about 69 s, against 14 s at 512x512.
- [ ] T4. Only then: reusing work between steps. Risky with so few steps.

## The full Qwen-Image 2.1 (not Turbo) in our own code

**Closed 2026-12-24. Owner: "I am not admitting it - it's too slow"** (736.6 s for a picture at 512x512, Turbo 178.8 s). It stays supported and off the approved list; what was open below is dropped, not done.

**Owner, 2026-12-23: get `F:\_models\diffusion\qwen-image-2.1-gguf` to work.** The network is the same as Turbo's: 265 tensors with equal names and shapes. Only the way of drawing differs, taken from the makers' files
([scheduler_config.json](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/scheduler/scheduler_config.json) and diffusers' `pipeline_qwenimage21.py`):

- **Steps:** 40. Turbo has 8 fixed ones.
- **Noise levels:** evenly spaced from 1 to 1/steps, shifted by the picture's size (`exp(mu)`, mu from 0.5 at 256 picture tokens to 0.9 at 8192), stretched to end at 0.02, then 0.
- **Guidance:** none. The pipeline's own words: "meant to be sampled without guidance". The packager of our files (unsloth) advises 20 steps with guidance 6, which doubles the work of a step. Both can be asked for.
- **Which is which:** the files do not say, so a file with "turbo" in its name is Turbo and any other is the full model.

Steps:

- [x] F1. Schedule, `--steps`, `--cfg-scale` and `--negative-prompt` for the full model; the levels match diffusers' scheduler to 2e-6 for 1024 tokens with 20 and 40 steps and 16384 tokens with 40.
- F2, half done: the fisherman with Q4_K_M, 40 steps, no guidance. Then 20 steps with guidance 6. Time, memory, and which is better.
  - [x] 40 steps: **it works, first try.** 736.6 s with loading (one run, PC partly in use), 8.3 GB at the peak like Turbo. OPEN right, a red and blue boat, natural hands, skin and light more like a photograph than
    Turbo's; enlarged, one squinting eye is a little smeared ([beside Turbo](../../diffusion-samples/compare/fisherman-qwen-image-2.1-turbo-against-full.jpg)).
  - Dropped: 20 steps with guidance 6 (the same work: two passes a step).
- F3, dropped: The same by stable-diffusion.cpp with our noise levels, as a check.
- F4, dropped: Hard prompts that Turbo fails at every size (chair, cartwheel, the handshake), and the friends: does the full model get them right?
- F5, decided: not worth five times the steps. All 12 files deleted 2026-12-24 with the owner's yes (60.4 GB freed).
- F6, dropped. Not built: transparent pictures (the decoder's fourth channel is laid over white), editing with reference pictures, and the chat server.

## Hard prompts for Qwen-Image 2.1 Turbo Q4_K_M

Asked for by the owner on 2026-12-23: go with Q4_K_M, keep testing it with tricky prompts, and where something fails or does not feel right, try the higher-quality file.

**How.** Our code on the graphics chip, 512x512, 8 steps, seed 42, the Q8_0 prompt reader. Each picture is looked at and gets a pass, a doubt or a fail; the owner's eye decides. Only the file size changes when a
prompt is drawn again. Pictures that show something go to `docs/diffusion-samples/compare/`.

| Name | Prompt | What must be right | Q4_K_M | Q5_K_S | Larger |
|---|---|---|---|---|---|
| menu | a cafe chalkboard menu that reads TOMATO SOUP 4.50, FRESH BREAD 2.00, CLOSED ON MONDAY, neat white chalk handwriting | every letter and number | [pass](../../diffusion-samples/compare/hard-menu-qwen-image-2.1-q4_k_m.jpg) | | |
| palm | an open left hand held up to the camera, palm facing the viewer, five fingers spread wide, plain grey background | five fingers, thumb on the correct side | [doubt](../../diffusion-samples/compare/hard-palm-qwen-image-2.1-q4_k_m.jpg): five good fingers, but it is a right hand | [doubt](../../diffusion-samples/compare/hard-qwen-image-2.1-q4_k_m-against-q5_k_s-1.jpg): the same | |
| scarves | a woman with a green hat and a red scarf shaking hands with a man with a blue hat and a yellow scarf, snowy street | four colours in the right places, two separate hands | [fail](../../diffusion-samples/compare/hard-scarves-qwen-image-2.1-q4_k_m.jpg): all four colours right, but no handshake, and [up close](../../diffusion-samples/compare/hard-scarves-qwen-image-2.1-enlarged.jpg) his hand is a smooth lump without fingers and hers is missing (seen by the owner) | [fail](../../diffusion-samples/compare/hard-qwen-image-2.1-q4_k_m-against-q5_k_s-1.jpg): the same | [Q5_K_M, Q6_K and Q8_0](../../diffusion-samples/compare/hard-scarves-qwen-image-2.1-five-sizes.jpg): doubt. Real hands around a mitten, but still no handshake; Q8_0 smears the man's face |
| chair | a white cat under a wooden chair, a black dog lying to the right of the chair, a yellow ball on the seat of the chair, empty room | three things, three places | [fail](../../diffusion-samples/compare/hard-chair-qwen-image-2.1-q4_k_m.jpg): the cat is on the chair, not under it; dog and ball are right | [fail](../../diffusion-samples/compare/hard-qwen-image-2.1-q4_k_m-against-q5_k_s-1.jpg): the same | |
| apples | seven apples in a row on a white shelf, six red apples and one green apple in the middle | seven, the fourth one green | [pass](../../diffusion-samples/compare/hard-apples-qwen-image-2.1-q4_k_m.jpg) | | |
| cartwheel | a gymnast in a tracksuit doing a cartwheel on a beach, full body, side view, arms and legs straight | two arms, two legs, a possible pose | [fail](../../diffusion-samples/compare/hard-cartwheel-qwen-image-2.1-q4_k_m.jpg): she stands on her toes; no cartwheel | [fail](../../diffusion-samples/compare/hard-qwen-image-2.1-q4_k_m-against-q5_k_s-2.jpg): she stands again | |
| bicycle | a man riding a bicycle, exact side view, both hands on the handlebar, both feet on the pedals, wheels with thin spokes | round wheels, a whole frame, hands and feet in place | [doubt](../../diffusion-samples/compare/hard-bicycle-qwen-image-2.1-q4_k_m.jpg): the bicycle is right, but it came as an ink drawing in black and white, and the far foot is almost hidden | [doubt](../../diffusion-samples/compare/hard-qwen-image-2.1-q4_k_m-against-q5_k_s-2.jpg): the same | |
| friends | six friends laughing around a dinner table, all six faces clearly visible, candles, evening | six people, no melted faces | [fail](../../diffusion-samples/compare/hard-friends-qwen-image-2.1-q4_k_m.jpg): six people, but the eyes of the woman on the right are smeared, and loose hair beside one man belongs to nobody | [pass](../../diffusion-samples/compare/hard-qwen-image-2.1-q4_k_m-against-q5_k_s-2.jpg): all twelve eyes are good | |

- [x] H1. All eight with Q4_K_M, 2026-12-23: 2 pass, 2 doubts, 4 fails. About 160 s each with loading (156 to 163 s, one run each, PC in use), peak memory 8.3 GB.
- [ ] H2. **One size up at a time (owner's rule, 2026-12-23):** a doubt or fail is drawn again by the next larger file, same prompt and seed, until it is right: Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q6_K_XL, Q8_0, F16. Wrong at every
  size means it is the model, not the file. (Q5_K_M and larger need more memory in our code: Q6 and Q8 weights are unpacked.)
- [ ] H3. Where a larger file was right: seed 43 with it and with the size below, because one picture can be luck.
  - [x] **Friends: Q5_K_S is not steadily better than Q4_K_M.** Seed 42: Q5_K_S clearly better, Q4_K_M smeared the eyes of three of the six ([enlarged](../../diffusion-samples/compare/hard-friends-qwen-image-2.1-enlarged.jpg)). Seed 43: both drew seven people and two merged faces, Q5_K_S a little worse. Seed 44: both right, six good faces ([both seeds](../../diffusion-samples/compare/hard-friends-qwen-image-2.1-seeds.jpg)).
- [ ] H3c. Small hands and faces: a larger file or a larger picture? The scarves, seed 42, 512x512, our code, one run each, PC in use. The first run of a file may be some 10 s slower than the next (Q5_K_S: 173, then 159 to 163 s).

  | File | Time | Peak memory | His hands | His face |
  |---|---|---|---|---|
  | Q4_K_M | 159.0 s | 8.3 GB | a smooth lump | good |
  | Q5_K_S | 159.4 s | 8.3 GB | a smooth lump | good |
  | Q5_K_M | 183.9 s (first run of the file) | 11.6 GB | thumbs and fingers | good |
  | Q6_K | 181.2 s (first run) | 20.6 GB | thumbs and fingers | good, small dark eye |
  | Q8_0 | 187.2 s (first run) | 21.9 GB | thumbs and fingers, slightly tidier | smeared eye and mouth (seen by the owner) |

  Q5_K_M and Q6_K draw almost the same picture. The owner leans to Q5_K_M (2026-12-23). To do: scarves with seed 43, the fisherman, friends and the pianist with Q5_K_M and Q6_K; the scarves with Q4_K_M at 1024x1024.
- [ ] H3a. (Six of the ten done: 159 to 173 s, 8.3 to 8.4 GB, level with Q4_K_M; one run each, PC in use.) All eight prompts, the fisherman and the pianist with Q5_K_S, to compare it with Q4_K_M side by side (owner).
- [ ] H3b. Nails and other small detail, **in ordinary pictures: the prompt never asks for them, and should not have to (owner)**. The owner sees nails in the F16 fisherman and hardly in the Q4 one.
  [Enlarged](../../diffusion-samples/compare/hands-enlarged-qwen-image-2.1.jpg): F16 and Q8_0 by C++ show them faintly, Q4_K_M by C++ a little softer, Q4_K_M by our code hardly at all. The hands are posed differently, so this may
  be chance, or our code may lose fine detail. To tell: the fisherman and the pianist with Q8_0 and Q5_K_S by our code, and the pianist with Q4_K_M and Q8_0 by C++. Then the fisherman at 1024x1024, because at 512 a nail
  is about 5 pixels wide.
- [ ] H3d. **Other versions of the model (owner, 2026-12-23: "download and try them")**, in `F:\_models\diffusion\qwen-image-2.1-turbo-gguf\extra\`. Friends, scarves and the fisherman, seed 42, 512x512. Our code has a fixed schedule of 8 steps, so the versions
  with fewer steps are drawn by stable-diffusion.cpp first, beside our Q5_K_S by the same program. Our code learns them only if they are good enough.

  | Version | File | Steps | Noise schedule at 512x512 | Why |
  |---|---|---|---|---|
  | [Viggle v0.3](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo), the newest | [Abiray](https://huggingface.co/Abiray/Qwen-Image-2.1-viggle-turbo-v0.3-6step-GGUF) Q5_K_M, 5.01 GB | 6 | 1, 0.962557, 0.923057, 0.837170, 0.631512, 0.363570, 0 | speed |
  | Viggle v0.1, a preview of 2026-09-22; its authors: "clearly worse than the 40-step base model", at 4 steps "usable" | [Abiray](https://huggingface.co/Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF) Q5_K_M, 5.01 GB | 4 | 1, 0.837170, 0.631512, 0.363570, 0 | speed |
  | The same Turbo as ours, packed with an importance matrix | [AtomicChat](https://huggingface.co/AtomicChat/Qwen-Image-2.1-Turbo-GGUF) AD-Q5_K, 5.40 GB: Q5 51%, Q6 45% | 8 | ours | the nearest thing to a "Q5 XL", which nobody offers |

  The schedules of 4 and 6 steps are Viggle's own numbers with the shift for this picture size (diffusers' formula, worked out here); another size needs other numbers.
- [ ] H4. A second round of prompts, aimed at what failed or felt wrong in the first, and at what the owner names.
- [ ] H5. Decide: Q4_K_M alone, or a larger file beside it, and which of Q4_K_S, Q5, Q6, Q8_0 and F16 may go. The owner decides what is deleted.
