# Picture models compared

Which model should you use, and what does it cost in time and memory? Every picture here was drawn by the program named above it, on one modest PC: a Ryzen 5700G
with integrated Radeon graphics and 64 GB of RAM, no graphics card. "C++" is [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).

**In progress, started 2026-12-23.** So far there are ten models, two prompts and three edits. Still to come: two more models, the missing times, and a ranking. What will be measured and how is in the
[plan](../4-performance/diffusion/2026-12-23-picture-model-comparison-plan.md).

## OpenTail Approved

The models the project's owner recommends, chosen from the pictures below (2026-12-23 and 24).

| | Good for | GPU time, 512x512 | CPU time | Peak memory, GPU |
|---|---|---|---|---|
| ✅ **FLUX.2 Klein 4B** | Everyday pictures, and quick changes to a picture with words | 34.3 to 34.6 s | 97.1 s | 10.0 GB |
| ✅ **Z-Image-Turbo** | Nearly the same quality with less memory | 38.1 to 38.6 s | 96.8 s | 6.4 GB |
| ✅ **SDXL-Turbo** | Quick pictures at 1024x1024, drawn in two passes; hands are its weak point | 36.0 to 36.9 s (one pass at 512x512: 11.3 to 12.6 s) | 79.7 s (one pass: 30.7 to 32.9 s) | 12.5 GB (9.1) |
| ✅ **DreamShaper XL Lightning** | People and groups at 1024x1024, drawn in two passes; do not rely on it for writing (approved 2026-12-24) | 53.4 to 53.8 s | 126.8 s | 12.5 GB |
| ✅ **Stable Diffusion 3.5 Medium** | The best light; 20 steps | 115.8 s | 178.9 s | 6.9 GB |
| ✅ **FLUX.2 Klein 9B** | Good picture quality, weaker at following the prompt: two bottles when asked for three. Lowest of the approved models (owner) | 63.0 to 63.9 s | 190.2 s | 8.8 GB |
| ✅ **Qwen-Image 2.1 Turbo** | **The editor: changing a picture with words** (approved for that 2026-12-24). Natural light, counts and places things correctly | 83.3 to 83.9 s; an edit 118.7 s (before 2026-12-31) | 237.1 s; an edit 285.7 s | 7.7 GB; an edit 14.6 GB |
| ✅ **Krea-2 Turbo** | Sharp detail in rope and wood; counts and places things correctly | 90.0 to 90.5 s | 278.3 s | 7.4 GB |
| ✅ **FLUX.3 Klein**, the quick model | The least memory; good faces and natural hands, counts things correctly; watercolour, drawn tightly (approved 2026-12-24) | 97.3 s | 305.1 s | 3.7 GB |
| ✅ **Mage-Flow Turbo**, as a **quick preview** | A first look at an idea: faces, hands, writing, light and loose watercolour. **It does not count** ([why it is on the list, and what it gets wrong](#mage-flow-turbo-a-quick-preview); approved 2026-12-25) | 15.2 to 19.0 s | 34.3 to 41.1 s | 8.3 GB |
| ✅ **Mage-Flow Edit Turbo**, the **quick editor** | Changing a picture with words in half a minute: colours, signs, seasons, backgrounds, style. Careful with numbers of things ([examples](#changing-a-picture-with-words); approved 2026-12-25) | an edit 33.3 s | an edit 74.0 s | 8.7 GB |
| ✅ **MOSS-Image** with its 8-step add-on | Photos with little memory: people, hands and short writing. Not for watercolour ([pictures](#moss-image-for-photos); approved 2026-12-25) | 70.6 to 84.3 s | not timed | 5.7 GB |
| ✅ **Ideogram 4.6** with a 2-step add-on, for **signs, menus and posters** | Lettering with a designer's layout. Weak at the number and ages of people ([pictures](#ideogram-46-for-signs-menus-and-posters); approved 2026-12-25) | 33.3 to 34.9 s | not timed | 8.4 GB |
| ✅ **SeedVR2**, the **enlarger** | Makes any picture twice as large and sharper; does not repair a warped face ([side by side](#seedvr2-makes-a-picture-larger); approved 2026-12-25) | 35.7 to 36.5 s to 1024x1024 | not timed | 9.4 GB |

Times are whole runs with loading, on the integrated graphics of a Ryzen 5700G, measured on 2026-12-24, or later where the table below says so, with the files already in memory and
on an otherwise quiet PC (details under [Time and memory](#time-and-memory)). The first run after a restart also has to read the files from disk.

FLUX.1-schnell, SDXL base 1.0, RealVisXL 5.0, Stable Diffusion 1.5, the full (not Turbo) Qwen-Image 2.1 and [MiniMax-H3-Image](#minimax-h3-image-for-compatibility) (2026-12-25)
work and stay supported, but are not on the list. FLUX.1-dev runs too, but the owner decided against it (2026-12-24).

## A face, hands, writing and a place for everything

"an old fisherman with a white beard holding a wooden sign that says OPEN, a red boat behind him, harbour, morning light", seed 42, 512x512, first try.

| FLUX.1-schnell, 4 steps, 137.6 s | Z-Image-Turbo, 4 steps, 77.3 s |
|---|---|
| ![Fisherman by FLUX.1-schnell](compare/fisherman-flux1-schnell.jpg) | ![Fisherman by Z-Image](compare/fisherman-z-image.jpg) |
| **SDXL-Turbo, 4 steps, 27.1 s** | **Stable Diffusion 1.5, 20 steps, 77.1 s** |
| ![Fisherman by SDXL-Turbo](compare/fisherman-sdxl-turbo.jpg) | ![Fisherman by SD 1.5](compare/fisherman-sd15.jpg) |
| **FLUX.2 Klein 4B, 4 steps, 67.2 s (busy disks)** | **Stable Diffusion 3.5 Medium, 20 steps, not timed yet** |
| ![Fisherman by FLUX.2 Klein](compare/fisherman-flux2-klein.jpg) | ![Fisherman by SD 3.5 Medium](compare/fisherman-sd35-medium.jpg) |
| **SDXL base 1.0, 20 steps, 1024x1024, not timed yet** | **Stable Diffusion 3.5 Medium with T5, its optional third prompt reader** |
| ![Fisherman by SDXL base](compare/fisherman-sdxl-base.jpg) | ![Fisherman by SD 3.5 Medium with T5](compare/fisherman-sd35-medium-t5.jpg) |

Three newer models, all with our own code on the graphics chip:

| FLUX.2 Klein 9B (Q4_K_M), 4 steps, 166.5 s (busy PC) | Qwen-Image 2.1 Turbo (Q4_K_M), 8 steps, 178.8 s (busy PC) | Krea-2 Turbo (Q4_K_M), 8 steps, 346.1 s (busy PC) |
|---|---|---|
| ![Fisherman by FLUX.2 Klein 9B](compare/fisherman-flux2-klein-9b.jpg) | ![Fisherman by Qwen-Image 2.1](compare/fisherman-qwen-image-2.1.jpg) | ![Fisherman by Krea-2](compare/fisherman-krea-2.jpg) |

The SDXL Lightning models, 5 steps and a second pass to 1024x1024, 53.7 s each, and a photo version of Stable Diffusion 1.5 (2026-12-24). The owner approved DreamShaper; the other three are not on the list:

| DreamShaper XL Lightning | Juggernaut XL Lightning | RealVisXL 5.0 Lightning | Realistic Vision 5.1, 20 steps, 54.9 s |
|---|---|---|---|
| ![Fisherman by DreamShaper](compare/fisherman-dreamshaper-lightning.jpg) | ![Fisherman by Juggernaut](compare/fisherman-juggernaut-lightning.jpg) | ![Fisherman by RealVisXL Lightning](compare/fisherman-realvisxl-lightning.jpg) | ![Fisherman by Realistic Vision](compare/fisherman-realistic-vision.jpg) |

The owner approved the three above them, FLUX.2 Klein 9B, Qwen-Image 2.1 Turbo and Krea-2 Turbo, from these pictures; both Klein sizes "looked great".

**The owner's order of the first seven (2026-12-23): FLUX.2 Klein 4B first**, for its fingers; **Stable Diffusion 1.5 last**. It is kept, but it is not very good.
More steps do not save it: with 40 steps it drew almost the same picture as with 20. Guidance 5 instead of 7.5 gives calmer skin and colours.

SDXL base does gain from more steps. These use guidance 5, which is also calmer than the 7.5 above, and the default since 2026-12-24 (at its own 1024×1024 both values draw one clean fox from "a red fox in snow", 5 the more natural, 7.5 with more contrast; at 512×512 this prompt gives two panels):

| SDXL base 1.0, 20 steps, guidance 5, 622.9 s (busy PC) | 40 steps, guidance 5, 1,167.5 s (busy PC) |
|---|---|
| ![Fisherman by SDXL base, 20 steps](compare/fisherman-sdxl-base-20-g5.jpg) | ![Fisherman by SDXL base, 40 steps](compare/fisherman-sdxl-base-40-g5.jpg) |

With 20 steps there is a third hand on the edge of the sign; with 40 there are two, and the writing is sharper. The made-up second line stays, and no boat is red. At 10 to
20 minutes a picture it does not change the order.

Marks from 0 to 5, given by eye by Claude, the AI that works on this code.

| | Face | Hands | The word OPEN | Red boat behind him | What is wrong |
|---|---|---|---|---|---|
| FLUX.2 Klein 4B | 5 | 5 | 5 | 5 | Nothing that stands out |
| FLUX.2 Klein 9B | 5 | 5 | 5 | 5 | Nothing that stands out |
| Qwen-Image 2.1 Turbo | 5 | 5 | 5 | 5 | Nothing that stands out |
| Krea-2 Turbo | 5 | 5 | 5 | 5 | Nothing that stands out |
| Mage-Flow Turbo | 5 | 5 | 5 | 5 | Nothing that stands out |
| FLUX.1-schnell | 5 | 5 | 5 | 5 | Nothing that stands out |
| Stable Diffusion 3.5 Medium | 5 | 4 | 5 | 5 | The fingers run together a little; the best light of all |
| The same with T5 | 5 | 5 | 5 | 5 | Nothing that stands out |
| Z-Image-Turbo | 5 | 4 | 5 | 5 | One hand is raised for no reason |
| SDXL base 1.0 | 4 | 4 | 3 | 0 | The sign says "OOPEN"; the jumper and the pier are red, the boats are not |
| The same, 40 steps, guidance 5 | 5 | 4 | 4 | 0 | OPEN is right, with a line of made-up letters under it |
| SDXL-Turbo | 5 | 2 | 4 | 4 | The sign runs out of the picture, one hand is misshapen |
| DreamShaper XL Lightning | 5 | 5 | 3 | 5 | The sign says OPEN and then "3X" |
| Juggernaut XL Lightning | 5 | - | 1 | 5 | The sign is made-up letters; the hands are out of the picture |
| RealVisXL 5.0 Lightning | 4 | 4 | 3 | 5 | A line of made-up letters under OPEN |
| Realistic Vision 5.1 | 5 | 4 | 1 | 3 | The sign is made-up letters; the boat behind him is small and only partly red |
| Stable Diffusion 1.5 | 4 | 3 | 2 | 0 | The sign says "OPEN REDM", and there is no boat |

Times are one run each on the graphics chip, with loading.

## Many small faces

"a choir of eight people singing on a church stage, faces clearly visible, soft light, photo", seed 7. One pass warps the faces, the second pass puts them right:

| SDXL-Turbo, one pass, 512x512, 11.3 s | SDXL-Turbo, two passes, 1024x1024, 36.0 s | DreamShaper XL Lightning, two passes, 53.7 s |
|---|---|---|
| ![Choir, one pass](compare/choir-sdxl-turbo-one-pass.jpg) | ![Choir, two passes](compare/choir-sdxl-turbo-two-passes.jpg) | ![Choir by DreamShaper](compare/choir-dreamshaper-lightning.jpg) |

"six friends laughing around a dinner table, all six faces clearly visible, candles, evening", seed 42, DreamShaper XL Lightning, 53.7 s:

![Six friends by DreamShaper](compare/friends-dreamshaper-lightning.jpg)

## Counting and placing

"three green glass bottles on the left and two yellow lemons on the right, on a blue table, white wall", seed 42, 512x512, our own code on the graphics chip. One picture each;
the other models are still to come.

| Qwen-Image 2.1 Turbo (Q4_K_M), 233.8 s (busy PC) | Krea-2 Turbo (Q4_K_M), 364.9 s (busy PC) | FLUX.2 Klein 9B (Q4_K_M), 191.6 s (busy PC) |
|---|---|---|
| ![Bottles by Qwen-Image 2.1](compare/bottles-qwen-image-2.1.jpg) | ![Bottles by Krea-2](compare/bottles-krea-2.jpg) | ![Bottles by FLUX.2 Klein 9B](compare/bottles-flux2-klein-9b.jpg) |
| Everything as asked | Everything as asked | **Two bottles instead of three**; the rest is right |

## Hands

"close-up of a pianist's two hands playing a grand piano, all fingers visible, warm light", seed 42, 512x512, our own code on the graphics chip. One picture each.

| Krea-2 Turbo, 365.0 s (busy PC) | Qwen-Image 2.1 Turbo, 226.1 s (busy PC) | FLUX.2 Klein 4B, 95.5 s (busy PC) | FLUX.2 Klein 9B, 222.3 s (busy PC) |
|---|---|---|---|
| ![Hands by Krea-2](compare/hands-krea-2.jpg) | ![Hands by Qwen-Image 2.1](compare/hands-qwen-image-2.1.jpg) | ![Hands by FLUX.2 Klein 4B](compare/hands-flux2-klein-4b.jpg) | ![Hands by FLUX.2 Klein 9B](compare/hands-flux2-klein-9b.jpg) |

All four draw natural hands, with no finger too many. None shows all ten fingers, which the prompt asks for: some stay hidden behind the hand. Krea-2 has the clearest keyboard.

## FLUX 3 Image Klein, new on 2026-12-24

Drawn by our own code on the graphics chip, 512x512, seed 42, one picture each, first try. The quick model takes 16 steps. "Turbo" is the community's add-on for the slow model, with 8 or 4 steps.
Times are with loading. **The quick model is on the approved list; the turbo add-on is not:** with 4 steps it is "not worth it" (owner, 2026-12-24).

| Quick model, 16 steps | Turbo add-on, 8 steps | Turbo add-on, 4 steps |
|---|---|---|
| ![Fisherman by FLUX 3 Klein](compare/fisherman-flux3-klein.jpg) | ![Fisherman by FLUX 3 Klein turbo, 8 steps](compare/fisherman-flux3-klein-turbo-8.jpg) | ![Fisherman by FLUX 3 Klein turbo, 4 steps](compare/fisherman-flux3-klein-turbo-4.jpg) |
| 117.5 s. Nothing that stands out | 70.9 s. Right, with harsher skin | 39.8 s. Right, with harsher skin |
| ![Bottles by FLUX 3 Klein](compare/bottles-flux3-klein.jpg) | ![Bottles by FLUX 3 Klein turbo, 8 steps](compare/bottles-flux3-klein-turbo-8.jpg) | ![Bottles by FLUX 3 Klein turbo, 4 steps](compare/bottles-flux3-klein-turbo-4.jpg) |
| 107.4 s. Everything as asked | 67.8 s. **Four bottles and three lemons** instead of three and two | 39.9 s. **Three lemons** instead of two |
| ![Hands by FLUX 3 Klein](compare/hands-flux3-klein.jpg) | ![Hands by FLUX 3 Klein turbo, 8 steps](compare/hands-flux3-klein-turbo-8.jpg) | ![Hands by FLUX 3 Klein turbo, 4 steps](compare/hands-flux3-klein-turbo-4.jpg) |
| 109.9 s. Natural hands, a clean keyboard | 72.2 s. Natural hands | 41.9 s. Natural hands |
| ![Friends by FLUX 3 Klein](compare/friends-flux3-klein.jpg) | ![Friends by FLUX 3 Klein turbo, 8 steps](compare/friends-flux3-klein-turbo-8.jpg) | ![Friends by FLUX 3 Klein turbo, 4 steps](compare/friends-flux3-klein-turbo-4.jpg) |
| 120.3 s. Six people, six good faces | 73.9 s. Six people; faces a little rougher | 42.0 s. Six people; faces a little rougher |

Watercolour, the same prompts and seed for all four models (512x512, first try; Krea-2 and FLUX.2 Klein drawn the day before). FLUX 3 knows the style, but draws tighter, more like an illustration:

![Watercolours by FLUX 3 Klein, Krea-2 Turbo, FLUX.2 Klein 9B and 4B](compare/watercolour-flux3-krea2-klein.jpg)

Peak memory: 3.6 GB for the quick model, 4.3 GB with the add-on. The friends prompt is "six friends laughing around a dinner table, all six faces clearly visible, candles, evening"; the other three are the prompts above.

## Mage-Flow Turbo, a quick preview

Microsoft's small picture model, drawn by our own code, 4 steps, 512x512, seed 42 (the bottles 43). **Approved by the owner on 2026-12-25 with a caveat: it is a quick-preview model.**

| 16.2 s | 15.3 s | 15.4 s |
|---|---|---|
| ![Fisherman by Mage-Flow Turbo](compare/fisherman-mage-flow-turbo.jpg) | ![Hands by Mage-Flow Turbo](compare/hands-mage-flow-turbo.jpg) | ![Bottles by Mage-Flow Turbo](compare/bottles-mage-flow-turbo.jpg) |
| Face, hands, writing and boat right | Natural hands | **Two bottles instead of three** |

Watercolour, the same three prompts as above, 15 to 16 s each. Loose, wet washes; the painterly surround of the hare is faint:

![Watercolours by Mage-Flow Turbo](compare/watercolour-mage-flow-turbo.jpg)

**Why it is on the list**
- It takes 15 to 19 s where the other models that spell and draw hands well take 38 s or more. SDXL-Turbo is quicker still (12 s), but its hands and its writing are weak.
- Faces, hands, light, writing and watercolour are good at the first try ("Water colour is good", owner).

**Why only as a preview**
- It does not count. Three bottles came out as two with all four seeds tried, two cats and a dog as one cat and a dog, five apples as three, six friends as four.
- This is the model and not our program: stable-diffusion.cpp draws two bottles too.
- More steps (8), guidance (2 or 3) and brackets in the prompt did not change the number of bottles. Spelling the number out ("a first bottle, a second bottle and a third bottle") gave three bottles in 3 of 4 tries,
  but did not help with the apples or the cats. Details: [the plan, M5a](../2-coverage/2026-12-24-comfyui-models-plan.md).

So: use it to look for an idea, a mood or a composition. When the number of things matters, draw the final picture with Krea-2 Turbo.

**The same three scenes by the models to move on to** (2026-12-25, Krea-2's bottles 2026-12-23; ordinary prompts, seed 42, 512x512, one picture each, counted by eye):

| | Three bottles, two lemons | Five apples in a row | Two cats and one dog |
|---|---|---|---|
| Krea-2 Turbo | right | right | right |
| Qwen-Image 2.1 Turbo | right | right | two cats, no dog |
| Z-Image-Turbo | two bottles | right | one cat |
| FLUX.2 Klein 4B | two bottles | three apples | one cat |
| Mage-Flow Turbo | two bottles | three apples | one cat |

## MiniMax-H3-Image, for compatibility

The owner admitted it on 2026-12-25 for those who want this model, without a place on the list. At 1024x1024, seed 42, the first try, 160 s each:

| The fisherman | Six friends around a dinner table |
|---|---|
| ![Fisherman by MiniMax-H3-Image](compare/fisherman-minimax-h3-image.jpg) | ![Friends by MiniMax-H3-Image](compare/friends-minimax-h3-image.jpg) |

The sign, the light and the large faces are good; the fisherman's small face is blotched. It drew four of the six friends, and an odd thing on a fork. It also changes pictures as the words ask, all seven of seven, in 132 to 136 s; Mage-Flow Edit Turbo needs 33.3 s. More in [its notes](../models/minimax-h3-image.md).

## MOSS-Image, for photos

8 steps with its add-on, 512x512, seed 42, our own code, first try, 70.6 to 84.3 s each. **Approved by the owner on 2026-12-25** ("impressive").

| The fisherman | Six friends around a dinner table | A menu |
|---|---|---|
| ![Fisherman by MOSS-Image](compare/fisherman-moss-image.jpg) | ![Friends by MOSS-Image](compare/friends-moss-image.jpg) | ![Menu by MOSS-Image](compare/menu-moss-image.jpg) |

Face, hands and writing are right, all six friends are there and all three prices are right; the line at the top of the menu makes no sense. Watercolour comes out like a printed illustration with 8 steps. More in [its notes](../models/moss-image.md).

## Ideogram 4.6, for signs, menus and posters

2 steps with a community add-on, 512x512, seed 42, our own code, first try, 33.3 to 34.9 s each. **Approved by the owner on 2026-12-25 for these purposes.**

| A menu | A shop window | A poster |
|---|---|---|
| ![Menu by Ideogram 4.6](compare/menu-ideogram.jpg) | ![Shop window by Ideogram 4.6](compare/shop-ideogram.jpg) | ![Poster by Ideogram 4.6](compare/poster-ideogram.jpg) |

The large lettering is right. The smallest print, the note in the shop window and the line under the train, is not readable at this size; the poster's line is right at 1024x1024 (147 s). More in [its notes](../models/ideogram.md).

## Chroma1, new on 2026-12-26

512x512, seed 42, our own code on the graphics chip, first try, on a busy PC. **Not judged by the owner yet.** The fisherman and the bottles have the prompts of the sections above; the friends are "six friends laughing around a dinner table, all six faces clearly visible, candles, evening", the hare "a watercolour painting of a hare and a tortoise, with a painterly surround fading to white paper".

| HD, 26 guided steps, 566.8 s | Flash, 8 Heun steps, 178.1 s | Radiance of 1 April, 28 guided steps, 685.5 s | Base, 26 guided steps, 518.6 s |
|---|---|---|---|
| ![Fisherman by Chroma1 HD](compare/fisherman-chroma1-hd.jpg) | ![Fisherman by Chroma1 Flash](compare/fisherman-chroma1-flash.jpg) | ![Fisherman by Chroma1 Radiance](compare/fisherman-chroma1-radiance.jpg) | ![Fisherman by Chroma1 Base](compare/fisherman-chroma1-base.jpg) |

| | Three bottles, two lemons | Six friends around a dinner table | A watercolour of a hare and a tortoise |
|---|---|---|---|
| **HD**, 515.4 to 520.3 s | ![Bottles by Chroma1 HD](compare/bottles-chroma1-hd.jpg) | ![Friends by Chroma1 HD](compare/friends-chroma1-hd.jpg) | ![Hare by Chroma1 HD](compare/hare-chroma1-hd.jpg) |
| **Flash**, 155.7 to 159.3 s | ![Bottles by Chroma1 Flash](compare/bottles-chroma1-flash.jpg) | ![Friends by Chroma1 Flash](compare/friends-chroma1-flash.jpg) | ![Hare by Chroma1 Flash](compare/hare-chroma1-flash.jpg) |

HD's bottles are exactly as asked; Flash adds a slice of lemon. Both draw five friends instead of six, and HD's tortoise has the ears of a hare. Flash at 1024x1024, 708.5 s:

![Fisherman by Chroma1 Flash at 1024x1024](compare/fisherman-chroma1-flash-1024.jpg)

More in [its notes](../models/chroma.md).

## SeedVR2 makes a picture larger

The same 512x512 picture by Krea-2 Turbo, made larger by each and seen close up: SeedVR2 to 1024x1024, Real-ESRGAN to 2048x2048. **Approved by the owner on 2026-12-25.**

![SeedVR2 on the left, Real-ESRGAN on the right](compare/seedvr2-beside-real-esrgan.jpg)

SeedVR2 keeps the skin, the hairs of the beard and the rope; Real-ESRGAN smooths them, though its picture has more pixels. Drawing and enlarging in one command took 134.3 and 143.7 s with SeedVR2 (two pictures) and 135.0 s with Real-ESRGAN. From 1024x1024 to 2048x2048 SeedVR2 alone took 141.8 s. More in [its notes](../models/seedvr2.md).

## One easy subject

"a red apple on a wooden table, soft window light", seed 42, 512x512. The same seed does not give the same scene in the two programs.

| Model | Ours | C++ |
|---|---|---|
| **Z-Image-Turbo** (Q4_0), 4 steps | ![Apple by Z-Image](compare/apple-z-image.jpg) | ![Apple by Z-Image, C++](compare/apple-z-image-cpp.jpg) |
| **FLUX.1-schnell** (Q4_K_S), 4 steps | ![Apple by FLUX.1-schnell](compare/apple-flux1-schnell.jpg) | ![Apple by FLUX.1-schnell, C++](compare/apple-flux1-schnell-cpp.jpg) |
| **Stable Diffusion 1.5**, 20 steps | ![Apple by SD 1.5](compare/apple-sd15.jpg) | ![Apple by SD 1.5, C++](compare/apple-sd15-cpp.jpg) |
| **SDXL-Turbo**, 2 steps | ![Apple by SDXL-Turbo](compare/apple-sdxl-turbo.jpg) | not drawn yet |

### Time and memory

**GPU and CPU times (2026-12-24, commit `d314e4c7`)**: whole runs of `stingray image` with loading, 512x512, seed 42, the fisherman prompt, the files already in
memory. The GPU is the integrated graphics of a Ryzen 7 5700G, which shares 64 GB of memory with the processor (8 cores); a separate graphics card has not been
tried. "GPU at work" is the part of the GPU run in which the GPU was computing. The PC was in light use. The first run after a restart also reads the files from
the disk and takes longer.

| Model and file | Steps | On the GPU | GPU at work | On the CPU (`--backend cpu`) | Peak memory, GPU run | Peak memory, CPU run |
|---|---|---|---|---|---|---|
| SDXL-Turbo, half precision, one pass (`--second-pass 1`) | 4 | **11.3 to 12.6 s** | 70% | 30.7 to 32.9 s | 9.1 GB | 19.2 GB |
| The same in two passes, the default since later that day: the picture is **1024x1024** | 4 and 1 | **36.0 to 36.9 s** (3 prompts) | 77% | 79.7 s | 12.5 GB | 28.1 GB |
| DreamShaper XL Lightning, two passes, **1024x1024**; Juggernaut and RealVisXL Lightning take the same on the GPU, and were not timed on the CPU | 5 and 1 | **53.4 to 53.8 s** (4 prompts) | 83% | 126.8 s | 12.5 GB | 27.0 GB |
| FLUX.2 Klein 4B (GPU 2026-12-31) | 4 | **34.3 to 34.6 s** (3 runs) | 71% (before) | 97.1 s | 10.0 GB | 11.3 GB |
| Mage-Flow Turbo, half precision (2026-12-25) | 4 | **15.2 and 19.0 s** | 43 to 55% | 34.3 to 41.1 s | 8.3 GB | 8.3 GB |
| The same at **1024x1024** (2026-12-24, files downloading beside it) | 4 | 48.2 and 48.8 s | 80% | not timed | 9.2 GB | - |
| MiniMax-H3-Image Q4_K_M (2026-12-25) | 6 | **51.9 to 52.7 s** (5 prompts) | 84 to 85% | 126.7 s | 12.9 GB | 12.4 GB |
| The same at **1024x1024** (2026-12-25) | 6 | 160.1 and 160.2 s (2 prompts) | 95% | not timed | 13.1 GB | - |
| Z-Image-Turbo Q4_0, text encoder Z-Image-AbliteratedV1 Q5_K_M (GPU 2026-12-31) | 4 | **38.1 and 38.6 s** | 87% (before) | 96.8 s (2026-12-25) | 6.4 GB | 6.9 GB |
| MOSS-Image Q4_K_M with its 8-step add-on (2026-12-25) | 8 | **70.6 to 84.3 s** (4 prompts) | not noted | not timed | 5.7 GB | - |
| The same at **1024x1024** (2026-12-25, one run) | 8 | 322.9 s | not noted | not timed | 5.8 GB | - |
| Ideogram 4.6 Q4_K_M with a 2-step add-on (2026-12-25) | 2 | **33.3 to 34.9 s** | not noted | not timed | 8.4 GB | - |
| The same at **1024x1024** (2026-12-25) | 2 | 146.8 and 147.9 s | not noted | not timed | 8.4 GB | - |
| Chroma1 Flash Q4_K_M (2026-12-26, busy PC) | 8 | 155.7 to 178.1 s (6 prompts) | 86 to 90% | 381.4 s | 6.6 GB | 5.9 GB |
| The same, quiet PC (2026-12-31, one prompt) | 8 | **144.5 s** | not noted | not timed | - | - |
| The same at **1024x1024** (2026-12-26, one run) | 8 | 708.5 s | 97% | not timed | 7.4 GB | - |
| Chroma1 HD Q4_K_M (2026-12-26, busy PC) | 26 | 515.4 to 566.8 s (6 prompts) | 89 to 94% | not timed | 6.5 GB | - |
| Chroma1 Radiance Q4_K_L (2026-12-26, busy PC) | 28 | 639.9 to 685.5 s (4 prompts) | 83 to 88% | not timed | 8.5 GB | - |
| SeedVR2 3B, half precision: 512x512 made **1024x1024** (2026-12-25) | 1 | **35.7 to 36.5 s** | not noted | not timed | 9.4 GB | - |
| Stable Diffusion 1.5, full precision (times 2026-12-31) | 20 | **47.1 s** | 94% (before) | 129.6 s | 4.9 GB | 9.7 GB |
| Realistic Vision 5.1, half precision, with its separate VAE | 20 | **53.9 to 57.6 s** (4 prompts) | 96% | 133.5 to 136.4 s | 4.3 GB | 9.3 GB |
| FLUX.1-schnell Q4_K_S | 4 | **65.2 s** | 72% | 158.2 and 163.4 s (2026-12-25; about 45 s less until then, with rounded inputs, further from the GPU's picture) | 9.3 GB | 24.1 GB |
| FLUX.2 Klein 9B Q4_K_M (GPU 2026-12-31) | 4 | **63.0 to 63.9 s** (3 runs) | 79% (before) | 190.2 s | 8.8 GB | 9.2 GB |
| Qwen-Image 2.1 Turbo Q5_K_M (GPU 2026-12-31) | 8 | **83.3 and 83.9 s** | 87% (before) | 237.1 s | 7.7 GB | 8.3 GB |
| FLUX.3 Klein Q4_K_M | 16 | **97.3 s** | 96% | 305.1 s | 3.7 GB | 3.8 GB |
| Krea-2 Turbo Q4_K_M (GPU 2026-12-31) | 6 | **90.0 to 90.5 s** (3 runs) | 94% (before) | 278.3 s | 7.4 GB | 7.5 GB |
| The same at **1024x1024** (2026-12-31, one run; [the fisherman](compare/fisherman-krea-2-1024.jpg) is from 2026-12-25) | 6 | 399.3 s (2026-12-25: 426.7 and 433.3 s; 4 steps 288.2 s, 8 steps 565.1 s) | 96 to 98% (before) | not timed | 9.1 GB | - |
| Stable Diffusion 3.5 Medium Q4_K_M | 20 | **115.8 s** | 84% | 178.9 s | 6.9 GB | 14.1 GB |
| SDXL base 1.0, two passes, **1024x1024** | 20 and 5 | 174 s (one run, files downloading beside it) | - | not timed | 12.3 GB | - |

Peak memory includes the model file that is read straight from the disk; Windows can take that part back when memory runs short.

**What runs where**, when the GPU is used:

| Part of the work | Runs on |
|---|---|
| Reading the prompt | CPU, for every model; since 2026-12-31 an integrated GPU does most of FLUX.2 Klein's filling rows at the same time |
| Drawing, step by step (most of the time) | GPU, for every model |
| Turning the result into pixels | GPU, for every model; since 2026-12-24 also for Krea-2, Qwen-Image and Qwen-Image 2.1. One small step stays on the CPU: 0.1 to 0.2 s at 512x512, 1.3 s at 1024x1024 with SDXL |
| Reading a picture that is to be changed | GPU for SDXL, Stable Diffusion 1.5 and FLUX.2 Klein, since later on 2026-12-24; one step in the middle stays on the CPU, 1.2 s at 1024x1024 |
| Loading, saving | CPU and disk |

**Older runs, beside the C++ program.** Whole runs of the apple prompt, with loading the model. A dash means not measured yet. "Processor busy" is the share of all 16 threads.

| 512x512 | Ours, chip | C++, chip | Ours, processor | C++, processor | Processor busy (ours, on the chip) | Peak memory, ours / C++ |
|---|---|---|---|---|---|---|
| Z-Image-Turbo, 4 steps | 63.7, 67.2 s | 62.6, 65.2 s | 116.6 s (one run) | - | - | 6 / 10 GB |
| FLUX.1-schnell, 4 steps | 109.3, 111.8 s | 100.0, 102.1 s | 178.8 s (*) | 221.1 s (*) | - | 9 / 18 GB |
| Stable Diffusion 1.5, 20 steps | 77.5, 78.4 s | 80.5 s (one run) | - | 206.4 s (*) | - | 10 GB / - |
| SDXL-Turbo, 4 steps | 26.8, 28.7 s | - | 32.0, 36.5 s | - | 4% | 14 GB / - |

(*) Older runs, 2026-09-24 and 2026-11-29, on "a red apple on a wooden table". They will be repeated.

The three newest, with the fisherman prompt on the chip (2026-12-23, whole runs on a busy PC, so only roughly comparable; the same files in both programs):

| 512x512, Q4_K_M | Ours | C++ (one run each) | Peak memory, ours / C++ |
|---|---|---|---|
| FLUX.2 Klein 9B, 4 steps | 139.0, 166.5 s | 163.1 s | 8.4 / 8.6 GB |
| Qwen-Image 2.1 Turbo, 8 steps | 178.8 s (one run) | 182.9 s | 8.4 / 8.6 GB |
| Krea-2 Turbo, 8 steps | 288.0, 346.1 s | 306.3 s | 8.4 to 8.6 / 8.3 GB |

Memory in this table is the peak in use, with the model file that is read straight from the disk. An earlier version gave 5 GB for Qwen-Image 2.1, which left that file out.

## Changing a picture with words

**Qwen-Image 2.1 Turbo is the owner's choice for this (2026-12-24), Mage-Flow Edit Turbo the quick editor (2026-12-25).** FLUX.2 Klein 4B lies between them in time. The same three changes with each, 512x512, seed 42, our own code, the first try of each:

| Before | Qwen-Image 2.1 Turbo | Mage-Flow Edit Turbo | FLUX.2 Klein 4B |
|---|---|---|---|
| ![Before](compare/edit-before.jpg) | ![Green apple by Qwen-Image 2.1](compare/edit-green-qwen-image-2.1.jpg) | ![Green apple by Mage-Flow Edit](compare/edit-green-mage-flow-edit.jpg) | ![Green apple by FLUX.2 Klein](compare/edit-green.jpg) |
| "Change the red apple to a green apple and keep everything else the same" | Clean, and the apple stays where it was (1) | Clean; another shape of apple, a little larger, and a warmer table (1) | A brown patch is left |
| ![Before](compare/fisherman-flux1-schnell.jpg) | ![Blue boat, CLOSED by Qwen-Image 2.1](compare/fisherman-edited-qwen-image-2.1.jpg) | ![Blue boat, CLOSED by Mage-Flow Edit](compare/fisherman-edited-mage-flow-edit.jpg) | ![Blue boat, CLOSED by FLUX.2 Klein](compare/fisherman-edited.jpg) |
| "Paint the boat blue and change the sign to CLOSED" | The sign turned blue too | The sign stays wood; both boats are blue, one mast stayed red | The sign stays wood |
| ![Before](compare/fisherman-flux1-schnell.jpg) | ![Winter evening by Qwen-Image 2.1](compare/fisherman-winter-qwen-image-2.1.jpg) | ![Winter evening by Mage-Flow Edit](compare/fisherman-winter-mage-flow-edit.jpg) | ![Winter evening by FLUX.2 Klein](compare/fisherman-winter-flux2-klein.jpg) |
| "Make it a snowy winter evening with lights on in the boats. Keep the man and his sign the same." | The same harbour, boats and man in evening light; only a little snow | The same harbour, boats and man, with snow and lights | More of a snowstorm, but other boats, and trees where the harbour was |

(1) Drawn again on 2026-12-25: until then the seed did not count for this picture (a fault, now fixed), so the first ones could not be repeated. They were as clean.

| One edit, 512x512, with loading, files in memory (2026-12-24) | GPU | CPU | Peak memory, GPU / CPU |
|---|---|---|---|
| Qwen-Image 2.1 Turbo Q4_K_M, 8 steps | 118.1 to 118.6 s | 285.7 s | 12.3 GB / 9.0 GB |
| Qwen-Image 2.1 Turbo Q5_K_M, 8 steps | 118.7 s | not timed | 14.6 GB |
| Mage-Flow Edit Turbo, 4 steps (2026-12-25, one run each, PC in light use) | **33.3 s** | 74.0 s | 8.7 GB / 9.0 GB |
| MiniMax-H3-Image Q4_K_M, 6 steps (2026-12-25) | 132.1 to 135.7 s (7 edits) | not timed | 13.7 GB |
| FLUX.2 Klein 4B, 4 steps | 63.5 to 67.3 s | 176.8 s (2026-12-23) | 10.5 GB / - |

**What Mage-Flow Edit Turbo is good and bad at** (seed 42, judged by eye, [all tries](../2-coverage/2026-12-24-comfyui-models-plan.md)):
it also turned the harbour into a mountain lake and the photo into a pencil drawing with the man, his hands and the letters unchanged, put red hats on four friends, and made a red car yellow on a wet street.
Told to "remove the lemon at the back" it took both lemons; "remove one of the two lemons and keep the other one" left one. It could not turn four apples into five. At 512x512 small faces change a little; at 1024x1024 they stayed the same.

At 1024x1024 an edit takes much longer (one run each, 2026-12-24, integrated GPU): **Qwen-Image 2.1 Turbo Q5_K_M 590.3 s** and 25.7 GB at the peak, **FLUX.2 Klein 4B 264.5 s** and 16.3 GB, and with another picture **Mage-Flow Edit Turbo 123.5 s** and 10.6 GB (2026-12-25). Scale a large picture down
first when that is too slow. Qwen and Klein were asked to make SDXL-Turbo's lighthouse "a snowy winter evening and keep the lighthouse the same": Qwen kept every rock and cloud, Klein drew the scene anew around the lighthouse.

On the GPU, the new picture's steps, the given picture's pass through the model and the decoder run on the chip. Reading the prompt (17 s), looking at the picture (4 s) and
preparing it (2 s) run on the processor. Every stage was compared with stable-diffusion.cpp (addada6) on the apple at 256x256: cosine 0.9994 to 0.9999 (`QwenImage21EditSdCppParityTests`). Both are about Qwen-Image 2.1; Mage-Flow Edit Turbo has not been compared with a reference in numbers.

### Two pictures in one edit

Since 2026-12-25 `-i` can be given more than once with these three models: the first picture is "picture 1" and decides the size, the next is "picture 2". Seed 42, the first try of each, judged by eye:

| Picture 1 | Picture 2 | Qwen-Image 2.1 Turbo | Mage-Flow Edit Turbo | FLUX.2 Klein 4B |
|---|---|---|---|---|
| ![Fisherman](compare/fisherman-flux1-schnell.jpg) | ![Apple](compare/edit-before.jpg) | ![Holding the apple, by Qwen-Image 2.1](compare/two-apple-qwen-image-2.1.jpg) | ![Holding the apple, by Mage-Flow Edit](compare/two-apple-mage-flow-edit.jpg) | ![Holding the apple, by FLUX.2 Klein](compare/two-apple-flux2-klein.jpg) |
| "The man from picture 1 holds the red apple from picture 2 in his hands instead of the sign. Keep the man and the harbour the same." | | As asked | As asked | He holds the apple, but still the sign too |
| ![Street](compare/street-before.jpg) | ![Fisherman](compare/fisherman-flux1-schnell.jpg) | ![In the street, by Qwen-Image 2.1](compare/two-street-qwen-image-2.1.jpg) | ![In the street, by Mage-Flow Edit](compare/two-street-mage-flow-edit.jpg) | ![In the street, by FLUX.2 Klein](compare/two-street-flux2-klein.jpg) |
| "The man with the sign from picture 2 stands in the village street of picture 1, beside the red car." | | As asked | The man and the car run into each other | As asked, and he fits the street best |

| With loading, on the GPU, one run each | 512x512 | 768x512 | Peak memory |
|---|---|---|---|
| Mage-Flow Edit Turbo | 64.2 s (files read from the disk) | 66.4 s | 9.0 and 9.4 GB |
| FLUX.2 Klein 4B | 90.9 s | 130.0 s | 11.0 and 12.6 GB |
| Qwen-Image 2.1 Turbo Q5_K_M | 182.5 s | 252.3 s | 19.3 and 23.4 GB |

### The first edits, with Klein

FLUX.2 Klein 4B, 4 steps, 512x512, seed 42, first try. The picture on the left is FLUX.1-schnell's from above. Nothing was masked or painted by hand; the instruction is all
it got: "Paint the boat blue and change the sign to CLOSED".

| Before | After |
|---|---|
| ![Fisherman before](compare/fisherman-flux1-schnell.jpg) | ![Fisherman after the edit](compare/fisherman-edited.jpg) |

The man, his hands, the plank and the light are the same. The other boat behind him turned blue as well.

And a simpler one. The rest of the picture stays as it was: the table, the stem, the light on the wall.

| Before | "Change the red apple to a green apple and keep everything else the same" | The same, C++ | "Make it night, with the scene lit by a single candle" |
|---|---|---|---|
| ![Before](compare/edit-before.jpg) | ![Green apple](compare/edit-green.jpg) | ![Green apple, C++](compare/edit-green-cpp.jpg) | ![Candle light](compare/edit-candle.jpg) |

The green apple took 176.8 s on our processor route; C++ took 182 s on the graphics chip and 428 s on the processor (one run each, 2026-12-23). The candle came out
standing in the apple, which nobody asked for.

## Steering a picture

New on 2026-12-24: masks, ControlNet and add-ons (LoRA) on the command line, for Stable Diffusion 1.5 and SDXL (ControlNet: 1.5 only; add-ons also for Krea-2). 512x512, seed 42, the first try of each, one run,
integrated GPU, with loading. How: [images and video](../guides/images-and-video.md#more-things-to-do).

| Before | A mask over the apple, "a yellow teapot on a wooden table" | Following the apple's edges, "an orange pumpkin on a wooden table, autumn leaves" |
|---|---|---|
| ![Apple](compare/steer-before.jpg) | ![Teapot by Realistic Vision](compare/steer-mask-realistic-vision.jpg) | ![Pumpkin by Stable Diffusion 1.5](compare/steer-controlnet-sd15.jpg) |
| | Realistic Vision, 20 steps, 61.2 s, 4.4 GB. Nothing outside the mask changed; its round shape shows a little in the wood | Stable Diffusion 1.5 with ControlNet Canny, 20 steps, 88.7 s, 7.9 GB |

| "An old fisherman mending a net, harbour, morning light" | "A corgi on a beach, pixel art" | The same with the pixel art add-on |
|---|---|---|
| ![Fisherman in 4 steps](compare/steer-lcm-sd15.jpg) | ![Corgi by SDXL-Turbo](compare/steer-sdxl-turbo-plain.jpg) | ![Corgi with the add-on](compare/steer-sdxl-turbo-pixel-lora.jpg) |
| Stable Diffusion 1.5 with the LCM add-on: **4 steps, 12.5 s** in place of 55.9 s. The net is missing, and it tends to silhouettes | SDXL-Turbo, one pass | Coarser, more regular pixels, 16.9 s |

**Krea-2 Turbo with the soft watercolour add-on**, "the port of antibes in the french riviera, large yachts and small sailboats are visible. Art Deco watercolor style", 8 steps, seed 42:

| Without | With the add-on |
|---|---|
| ![Port without the add-on](compare/steer-krea-2-plain.jpg) | ![Port with the add-on](compare/steer-krea-2-watercolour-lora.jpg) |
| 145.3 s | 152.6 s: ink outlines, paler washes, an Art Deco front |

One run each, with loading, on a PC busy with other work: compare the two with each other, not with the other times on this page. Krea-2 paints watercolour without help too; the add-on gives this one style.

**Realistic Vision with the LCM add-on** (top: 4 steps, 11.3 to 12.0 s) and without it (bottom: 20 steps, 53.7 to 54.1 s). Seed 42, the first try of each, files in memory:

![Fox, friends, cabin and portrait in 4 and in 20 steps](compare/steer-lcm-realistic-vision.jpg)

The 20 steps give more snow, livelier faces and stronger freckles; the 4 steps are clean and usable. ControlNet gains as much: 32.4 s with 6 steps in place of 88.7 s with 20.

**A mask over the writing on the sign**, "a wooden board with a painted blue fish" (Realistic Vision, 20 steps, 55.4 s, on [FLUX.1-schnell's fisherman](compare/fisherman-flux1-schnell.jpg)):

![The fisherman's sign now shows a fish](compare/steer-mask-sign.jpg)

A mask over the boat behind him, with "a stone lighthouse at a harbour", gave open sea and no lighthouse, and a faint upright edge in the sky.

DreamShaper XL Lightning with the same mask as the teapot took 32.3 s, but drew another background behind the teapot, so the mask's shape is plain to see: use a model with more steps for that.

---

# Earlier samples

Real, weight-driven generations from OpenTail Stingray's native C# pipelines. No placeholders, no mock latents, no Python.
Every image uses the **same prompt and seed** so the models can be compared directly:

> **Prompt:** `a red apple on a wooden table` &nbsp;·&nbsp; **Seed:** 42 &nbsp;·&nbsp; **Hardware:** Ryzen 5700G with integrated Radeon graphics (no discrete GPU); each row says which backend produced it &nbsp;·&nbsp; generated 2026-10-10

Times are wall-clock for the whole run, one model at a time. "GPU (Vulkan)" means the integrated Radeon, confirmed from the run log; a discrete GPU would be much faster.

| Model | Image | Size / steps | Time |
|---|---|---|---|
| Stable Diffusion 1.5 | ![SD1.5](sd15-apple-512.png) | 512×512, 20 | 162s, GPU (Vulkan) |
| SDXL-Turbo | ![SDXL-Turbo](sdxl-turbo-apple-512.png) | 512×512, 4 | about 45s, CPU (8 threads); redrawn 2026-12-22 |
| SDXL base 1.0 (fp16 safetensors) | ![SDXL base](sdxl-base-apple-1024.png) | 1024×1024, 20 | 690s, GPU (Vulkan) |
| FLUX.1-schnell (Q4_K_S) | ![FLUX.1](flux1-schnell-apple-512.png) | 512×512, 4 | 156s, GPU (Vulkan) |
| FLUX.2-dev (Q4_K_S + Mistral-Small-3.2-24B encoder) | ![FLUX.2](flux2-dev-apple-512.png) | 512×512, 20 | 3,260s (about 54 min), GPU (Vulkan) |
| Qwen Image (Q3_K_S + Qwen2.5-VL-7B encoder) | ![Qwen Image](qwen-image-apple-256.png) | 256×256, 8, CFG 4 | 151s, GPU (Vulkan), 60/60 blocks resident |
| Z-Image-Turbo (Q4_0) | ![Z-Image](zimage-turbo-apple-512.png) | 512×512, 4 | 129s, GPU (Vulkan) |
| Stable Diffusion 3.5 Medium (Q4_K_M) | ![SD3.5](sd35-medium-apple-512.png) | 512×512, 20 | 203s, GPU (Vulkan) |

The SDXL base picture predates the SDXL colour and prompt fixes of 2026-12-22 and has not been redrawn yet. It is shown at its native 1024×1024: at 512×512 it produced a two-panel collage, which is expected for a model trained at 1024. The Q4_0 SDXL-base GGUF uses sd.cpp-style tensor names that our loader does not read yet, so the safetensors file was used.



FLUX.2-dev is the heaviest image model here (a roughly 32B-parameter DiT plus a 24B text encoder) and by far the slowest on this iGPU; its speed is a tracked improvement lead.

## Wan 2.2 5B short video

[Open the two-second fox clip generated by Stingray](wan22-5b-fox-from-words-2s.mp4). It is a silent H.264 MP4 with 49 frames at 640×352 and 24 frames per second. A frame review at nine timestamps from 0 to 2 seconds shows the same recognizable fox moving through snow, with no obvious scene discontinuity. This is a visual spot review of one clip, not a model-wide quality rating. Owner review remains pending.

The run used FastWan 2.2 5B Q8_0, three steps, Vulkan on the integrated Radeon in a Ryzen 7 5700G. It took 298.4 seconds including model load and used 18.4 GB while the PC was busy. This is a local demonstration sample, not an interactive-speed claim. The logged generation command does not preserve a seed value.

The local transformer file was 5,412,844,128 bytes with SHA-256 `B62F50FF87C4DFA2910C6883D45015E05B709366581698B302E259E7F25C9208`. It matches [Green-Sky's FastWan GGUF at revision `39379840ffee52911e7783c1bba67d6750c5eb0e`](https://huggingface.co/Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF/tree/39379840ffee52911e7783c1bba67d6750c5eb0e). The Wan 2.2 VAE file is 1,409,400,960 bytes with SHA-256 `E40321BD36B9709991DAE2530EB4AC303DD168276980D3E9BC4B6E2B75FED156`.


## Commands

Run from the repo root (`stingray` is the built CLI). Add `-o <file>.png`; `--seed 42` and `-p "a red apple on a wooden table"` are shared.

```powershell
# SD 1.5
stingray image -m models/sd15/v1-5-pruned-emaonly.safetensors -W 512 -H 512 --steps 20 ...
# SDXL-Turbo (one pass, as in the picture above)
stingray image -m models/sd_xl_turbo_1.0_fp16.safetensors -W 512 -H 512 --steps 4 --second-pass 1 ...
# FLUX.1-schnell
stingray image -m models/flux1-schnell/flux1-schnell-Q4_K_S.gguf --vae models/flux1-schnell/ae.safetensors --clip-l models/flux1-schnell/clip_l.safetensors --clip-tokenizer models/flux1-schnell/tokenizer_clip/tokenizer.json --t5xxl models/flux1-schnell/t5xxl_fp8_e4m3fn.safetensors --t5-tokenizer models/flux1-schnell/tokenizer_t5/tokenizer.json -W 512 -H 512 --steps 4 ...
# Z-Image-Turbo
stingray image -m models/_models/z_image_turbo-Q4_0.gguf --vae models/z-image-turbo/vae/diffusion_pytorch_model.safetensors --qwen-encoder models/_models/Z-Image-AbliteratedV1.Q5_K_M.gguf --qwen-tokenizer models/z-image-turbo/tokenizer/tokenizer.json -W 512 -H 512 --steps 4 ...
# SD 3.5 Medium
stingray image -m models/_models/sd3.5_medium-Q4_K_M.gguf --clip-l models/sd35-medium-aux/text_encoder/model.fp16.safetensors --clip-g models/sd35-medium-aux/text_encoder_2/model.fp16.safetensors --vae models/sd35-medium-aux/vae/diffusion_pytorch_model.safetensors --clip-tokenizer models/clip_tokenizer.json -W 512 -H 512 --steps 20 ...
```

## Checking all models at once

`scripts/check-images.ps1 -Models <folder>` draws one small picture with every command of the [download guide](../guides/download-diffusion-models.md) and compares each with
the picture stored in [check](check). It says which models failed or draw differently, with the time and the peak memory of each. The pictures are half as large as the guide's, and not all of one size (SDXL base ends at
1024x1024, SDXL-Turbo at 512x512), so its times are for finding a slowdown of one model, not for comparing models. On 2026-12-24 all commands ran, in 13 minutes on this PC.

More models and their verification status are in [STATUS.md](../STATUS.md). The engineering history of early bring-up is archived in [docs/done/diffusion-spot-check-history-2026-09.md](../done/diffusion-spot-check-history-2026-09.md).

For audio samples (speech, **music** and **sound effects**) see [audio-samples](../audio-samples/README.md).
