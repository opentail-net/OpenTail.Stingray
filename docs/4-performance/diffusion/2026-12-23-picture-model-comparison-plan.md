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

- [ ] 1. Finish the speed changes that alter the times: shared half-precision product (in test), Z-Image's modulation, FLUX's text encoder.
- [ ] 2. Quality pictures: SD 1.5, SDXL-Turbo, SDXL base, RealVisXL, SD 3.5 medium, FLUX.1 schnell and dev, FLUX.2 Klein, Qwen-Image, Z-Image.
  Qwen-Image 2.1 Turbo joins when it works in our code ([the popular models plan](../../2-coverage/2026-11-30-popular-diffusion-models-plan.md), phase 4).
  FLUX.2 dev took 54 minutes for one picture in October: one prompt only.
- [ ] 3. Look at every picture and mark it. A broken picture is a bug to look into, not a low mark.
- [ ] 4. Edits, before and after.
- [ ] 5. Times and memory for the four routes. A model that stable-diffusion.cpp cannot load is written down as that.
- [ ] 6. Ranking, the owner's order, the page, the README teaser. Remove or move the old development pictures (`zz_*`, `flux2_*smoke*`) only with the owner's yes.
