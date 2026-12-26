# Download diffusion models

`stingray image` draws pictures from a text prompt. Each picture model is several files from Hugging Face. This page gives a link for every file, says where to save it, and gives one command to run the model. Each link goes to the maker's own repository where there is one, and otherwise to the repository of whoever made that GGUF file.

**In a hurry?**

- **Best quality:** [Krea-2 Turbo](#krea-2-turbo), 6 steps.
- **Best everyday pictures:** [FLUX.2 Klein 4B](#flux2-klein-4b), 4 steps.
- **Changing a picture with words:** [Qwen-Image 2.1 Turbo](#qwen-image-21-turbo), a 512×512 edit in about two minutes. **Quick edits:** [Mage-Flow Edit Turbo](#mage-flow-edit-turbo), about half a minute. FLUX.2 Klein 4B takes about one.
- **People, and groups of them, soon:** [DreamShaper XL Lightning](#sdxl-lightning-models), 1024×1024 in 54 s.
- **Words in the picture:** FLUX.2 Klein 4B or Krea-2 Turbo. The SDXL and Stable Diffusion 1.5 models cannot be relied on to spell.
- **Signs, menus and posters:** [Ideogram 4.6](#ideogram-46) with its 2-step add-on, 512×512 in 33 to 35 s.
- **Photos with little memory:** [MOSS-Image](#moss-image) with its 8-step add-on, 5.7 GB.
- **Making a picture larger:** [SeedVR2](#extras), after any of these models or for a picture you have.
- **Fastest:** [SDXL-Turbo](#sdxl-turbo): 1024×1024 in 36 s, or a 512×512 draft in 12 s. Its hands are its weak point.
- **A quick preview:** [Mage-Flow Turbo](#mage-flow-turbo), 512×512 in 15 to 19 s, with good faces, hands, writing and watercolour. It does not count: ask for three bottles and you get two.

## The models

| Model | Stars | Good for | Steps | GPU time | CPU time | Total download |
|---|---|---|---|---|---|---|
| [Krea-2 Turbo](#krea-2-turbo) | ★★★★★ | Best overall. Sharp detail in rope and wood; counts and places things correctly | 6 | 98.4 s | 278.3 s | 10.0 GB |
| [FLUX.2 Klein 4B](#flux2-klein-4b) | ★★★★★ | Everyday pictures, and changing a picture with words | 4 | 38.0 s | 97.1 s | 16.0 GB |
| [Qwen-Image 2.1 Turbo](#qwen-image-21-turbo) | ★★★★☆ | The recommended editor: changes a picture with words. Natural light; counts and places things correctly | 8 | 86.0 s; an edit 118.7 s | 237.1 s; an edit 285.7 s | 14.8 GB, plus 1.2 GB for edits |
| [Z-Image-Turbo](#z-image-turbo) | ★★★★☆ | Nearly the same quality as the best, with less memory | 4 | 40.2 s | 96.8 s | 6.4 GB |
| [FLUX.3 Klein, quick model](#flux3-klein-quick-model) | ★★★★☆ | Least memory; good faces and natural hands; watercolours drawn tightly | 16 | 97.3 s | 305.1 s | 6.5 GB |
| [DreamShaper XL Lightning](#sdxl-lightning-models) | ★★★★☆ | People and groups at 1024×1024, in two passes. Weak at writing | 5 and 1 | 53.4 to 53.8 s | 126.8 s | 6.9 GB |
| [MOSS-Image](#moss-image) | ★★★★☆ | Photos: people, hands and short writing, with little memory. Not for watercolour | 8, with the add-on | 70.6 to 84.3 s (2026-12-25) | not timed | 10.4 GB |
| [Ideogram 4.6](#ideogram-46) | ★★★★☆ | **Signs, menus and posters**, approved for these. Weak at the number and ages of people | 2, with the add-on | 33.3 to 34.9 s (2026-12-25) | not timed | 14.9 GB |
| [Chroma1](#chroma1) | not judged yet | Natural photos of people, short writing and watercolour. Flash is the quick one, HD the full one. Weak at hands | Flash 8; HD 26 | Flash 155.7 to 178.1 s; HD 515.4 to 566.8 s (2026-12-26, busy PC) | Flash 381.4 s | 10.8 GB |
| [Juggernaut XL Lightning](#sdxl-lightning-models) | ★★★☆☆ | The same, with natural portraits and good hands. Not on the approved list | 5 and 1 | 53.7 to 53.8 s | not timed | 7.1 GB |
| [RealVisXL 5.0 Lightning](#sdxl-lightning-models) | ★★★☆☆ | The same, like a photo, sometimes dark | 5 and 1 | 53.6 s | not timed | 6.9 GB |
| [Mage-Flow Turbo](#mage-flow-turbo) | ★★★☆☆ | **Quick preview**, approved as that: good faces, hands, writing and loose watercolour. Cannot count | 4 | 15.2 to 19.0 s | 34.3 to 41.1 s | 11.1 GB |
| [Mage-Flow Edit Turbo](#mage-flow-edit-turbo) | ★★★☆☆ | **The quick editor**: changes colours, signs, seasons, backgrounds and style with words. Draws nothing without a picture; weak at numbers | 4 | an edit 33.3 s | an edit 74.0 s | 11.9 GB, or 9.1 GB beside Mage-Flow Turbo |
| [SDXL-Turbo](#sdxl-turbo) | ★★★☆☆ | The fastest here, at 1024×1024 in two passes; good faces, weak hands | 4 and 1 | 36.0 to 36.9 s; one pass at 512×512 11.3 to 12.6 s | 79.7 s; one pass 30.7 to 32.9 s | 6.9 GB |
| [Stable Diffusion 3.5 Medium](#stable-diffusion-35-medium) | ★★★☆☆ | The best light; slow | 20 | 115.8 s | 178.9 s | 3.6 GB, plus 4.9 GB for the optional T5 reader |
| [FLUX.2 Klein 9B](#flux2-klein-9b) | ★★★☆☆ | Good pictures; weaker at counting (two bottles when asked for three) | 4 | 69.8 s | 190.2 s | 11.0 GB |
| [FLUX.1-schnell](#flux1-schnell) | ★★★☆☆ | An earlier fast FLUX model. Not on the approved list | 4 | 65.2 s | 158.2 s | 12.3 GB |
| [MiniMax-H3-Image](#minimax-h3-image) | ★★☆☆☆ | Works, for those who want this model; draws and changes pictures. Miscounts people. Not on the approved list | 6 | 51.9 to 52.7 s; an edit 132.1 to 135.7 s | 126.7 s | 16.7 GB, plus 0.8 GB for edits |
| [SDXL base 1.0](#sdxl-base-10) | ★★☆☆☆ | Slow, and superseded by the models above | 20 and 5 | 174 s at 1024×1024 in two passes (one run) | not timed yet | 6.9 GB |
| [Realistic Vision 5.1](#realistic-vision-51) | ★★☆☆☆ | Photos with little memory; the better Stable Diffusion 1.5 | 20 | 53.9 to 57.6 s | 133.5 to 136.4 s | 2.5 GB |
| [Stable Diffusion 1.5](#stable-diffusion-15) | ★☆☆☆☆ | The simplest first test. Kept, but not very good | 20 | 55.9 s | 136.3 s | 4.3 GB |

Times are whole runs with loading for one picture at the steps shown, 512×512 where the table gives no other size, measured on 2026-12-24 with the files already in memory. The GPU is the integrated graphics of a Ryzen 7 5700G; a separate graphics card has not been tried. [All times and memory](../diffusion-samples/README.md#time-and-memory).

The stars follow the project owner's picks and the pictures in the [comparison](../diffusion-samples/README.md), judged by eye. They are not a benchmark.

**Words used here.** A **VAE** is the picture converter: it turns the model's inner picture into pixels. A **text encoder** reads your prompt. **GGUF** is a compressed model file; the letters after the name (such as `Q4_K_M`) say how far it is squeezed. **Safetensors** is a plain model file. **Steps** are the passes the model makes: more steps are slower. A **gated** link needs a free Hugging Face account, and you must accept the page's terms before the download works. **GB** means 1,000,000,000 bytes.

The total counts every file a model needs, shared files included. Shared files download once; see [How to download](#how-to-download).

Every command starts from the folder that contains `models/`.

## Krea-2 Turbo

**Stars:** ★★★★★, the owner's best overall. Maker's page: [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) (gated). The GGUF file comes from realrebelai, a third party. Notes: [Krea-2](../models/krea-2.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `krea-2-turbo/Krea-2-Turbo-Q4_K_M.gguf` | The picture maker | 7.2 GB | [realrebelai/KREA-2_GGUFs](https://huggingface.co/realrebelai/KREA-2_GGUFs/resolve/main/TURBO/Krea-2-Turbo-Q4_K_M.gguf) (file in `TURBO/`) |
| `krea-2-turbo/Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | Text encoder, Qwen3-VL 4B. Shared with FLUX.3 Klein | 2.5 GB | [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3-VL-4B-Instruct-Q4_K_M.gguf) |
| `qwen_image_vae.safetensors` (in `models/`, one folder up) | VAE | 254 MB | [Comfy-Org/Qwen-Image_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors) |

```
models/
  qwen_image_vae.safetensors
  krea-2-turbo/
    Krea-2-Turbo-Q4_K_M.gguf
    Qwen3-VL-4B-Instruct-Q4_K_M.gguf
```

```
stingray image -m models/krea-2-turbo/Krea-2-Turbo-Q4_K_M.gguf -p "a red fox in snow" -W 512 -H 512 --steps 6 -o out.png
```

The program finds the text encoder in the model's folder and the VAE one folder up, so no other option is needed.

## FLUX.2 Klein 4B

**Stars:** ★★★★★, the owner's first pick of the first seven. Maker's page: [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B). Notes: [FLUX](../models/flux.md).

This model is not a GGUF file. Its files are the maker's own, in the folders of its repository.

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `flux2-klein-4b/flux-2-klein-4b.safetensors` | The picture maker | 7.8 GB | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/flux-2-klein-4b.safetensors) |
| `flux2-klein-4b/text_encoder/model-00001-of-00002.safetensors` | Text encoder, part 1 of 2 | 5.0 GB | [repository](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/text_encoder/model-00001-of-00002.safetensors) |
| `flux2-klein-4b/text_encoder/model-00002-of-00002.safetensors` | Text encoder, part 2 of 2 | 3.1 GB | [repository](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/text_encoder/model-00002-of-00002.safetensors) |
| `flux2-klein-4b/text_encoder/`: [model.safetensors.index.json](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/text_encoder/model.safetensors.index.json), [config.json](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/text_encoder/config.json), [generation_config.json](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/text_encoder/generation_config.json) | Say how the two parts fit together, and describe the encoder | 35 kB | the links |
| `flux2-klein-4b/tokenizer/`: [tokenizer.json](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/tokenizer/tokenizer.json), [vocab.json](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/tokenizer/vocab.json), [merges.txt](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/tokenizer/merges.txt), [tokenizer_config.json](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/tokenizer/tokenizer_config.json), [special_tokens_map.json](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/tokenizer/special_tokens_map.json), [added_tokens.json](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/tokenizer/added_tokens.json), [chat_template.jinja](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/tokenizer/chat_template.jinja) | Split the prompt into the pieces the encoder reads. Keep all seven | 15.9 MB | the links |
| `flux2-klein-4b/vae/`: [diffusion_pytorch_model.safetensors](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/vae/diffusion_pytorch_model.safetensors), [config.json](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/vae/config.json) | VAE | 168 MB | the links |

```
models/
  flux2-klein-4b/
    flux-2-klein-4b.safetensors
    text_encoder/
    tokenizer/
    vae/
```

```
stingray image -m models/flux2-klein-4b/flux-2-klein-4b.safetensors -p "a red fox in snow" -W 512 -H 512 --steps 4 -o out.png
```

Keep the three folders beside the model file: the program reads them from there. The repository has a few more small files, such as its README. They are not on this list.

## FLUX.2 Klein 9B

**Stars:** ★★★☆☆, the owner's lowest of the approved models. Maker's page: [black-forest-labs/FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) (gated). Notes: [FLUX](../models/flux.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `flux2-klein-9b/flux-2-klein-9b-Q4_K_M.gguf` | The picture maker, GGUF Q4_K_M | 5.7 GB | [unsloth/FLUX.2-klein-9B-GGUF](https://huggingface.co/unsloth/FLUX.2-klein-9B-GGUF/resolve/main/flux-2-klein-9b-Q4_K_M.gguf) |
| `flux2-klein-9b/Qwen3-8B-Q4_K_M.gguf` | Text encoder, Qwen3 8B | 5.0 GB | [Qwen/Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf) |
| `flux2-vae.safetensors` (in `models/`). Shared with FLUX.3 Klein | VAE | 336 MB | [Comfy-Org/flux2-dev](https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors) |

```
models/
  flux2-vae.safetensors
  flux2-klein-9b/
    flux-2-klein-9b-Q4_K_M.gguf
    Qwen3-8B-Q4_K_M.gguf
```

```
stingray image -m models/flux2-klein-9b/flux-2-klein-9b-Q4_K_M.gguf --text-encoder models/flux2-klein-9b/Qwen3-8B-Q4_K_M.gguf --vae models/flux2-vae.safetensors -p "a red fox in snow" -W 512 -H 512 --steps 4 -o out.png
```

## Qwen-Image 2.1 Turbo

**Stars:** ★★★★☆. Maker's page: [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo). The GGUF files come from unsloth and Qwen's own repository. Notes: [Qwen-Image 2.1](../models/qwen-image-2.1.md).

Keep the word `turbo` in the model's file name. The program reads the name to decide which model it is.

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `qwen-image-2.1-turbo-gguf/qwen-image-2.1-turbo-Q5_K_M.gguf` | The picture maker, Turbo, GGUF Q5_K_M | 5.4 GB | [unsloth/Qwen-Image-2.1-Turbo-GGUF](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/resolve/main/qwen-image-2.1-turbo-Q5_K_M.gguf) |
| `qwen3-vl-8b-gguf/Qwen3VL-8B-Instruct-Q8_0.gguf` | Text encoder, Qwen3-VL 8B | 8.7 GB | [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3VL-8B-Instruct-Q8_0.gguf) |
| `qwen3-vl-8b-gguf/mmproj-Qwen3VL-8B-Instruct-F16.gguf` | The text encoder's eye, only needed to change a picture | 1.2 GB | [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-8B-Instruct-F16.gguf) |
| `qwen-image-2.1-aux/qwen_image_2.1_vae_bf16.safetensors` | VAE | 676 MB | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors) |

```
models/
  qwen-image-2.1-turbo-gguf/
    qwen-image-2.1-turbo-Q5_K_M.gguf
  qwen3-vl-8b-gguf/
    Qwen3VL-8B-Instruct-Q8_0.gguf
    mmproj-Qwen3VL-8B-Instruct-F16.gguf
  qwen-image-2.1-aux/
    qwen_image_2.1_vae_bf16.safetensors
```

```
stingray image -m models/qwen-image-2.1-turbo-gguf/qwen-image-2.1-turbo-Q5_K_M.gguf --qwen-encoder models/qwen3-vl-8b-gguf/Qwen3VL-8B-Instruct-Q8_0.gguf --vae models/qwen-image-2.1-aux/qwen_image_2.1_vae_bf16.safetensors -p "a red fox in snow" -W 512 -H 512 --steps 8 -o out.png
```

The program does not find the text encoder or the VAE by itself, so both options are needed.

To change a picture, add it with `-i` and say what to change:

```
stingray image -m models/qwen-image-2.1-turbo-gguf/qwen-image-2.1-turbo-Q5_K_M.gguf --qwen-encoder models/qwen3-vl-8b-gguf/Qwen3VL-8B-Instruct-Q8_0.gguf --vae models/qwen-image-2.1-aux/qwen_image_2.1_vae_bf16.safetensors -i photo.png -p "Make the apple green and keep everything else the same" -o out.png
```

The picture must be a JPEG or a PNG; a photo that a phone stored on its side is turned upright. The result has its size, or the nearest one that fits (at most 1024 pixels on the longer side). A 1024×1024 picture takes about ten minutes on an integrated GPU, a 512×512 one two. The eye is found beside the text encoder; `--qwen-eye` names another place. `--strength` is not used. Name the thing to change exactly: asked to "paint the boat blue and change the sign to CLOSED", it painted the sign blue too.

## Z-Image-Turbo

**Stars:** ★★★★☆. Maker's page: [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). The GGUF file comes from leejet. Notes: [Z-Image-Turbo](../models/z-image-turbo.md).

The text encoder is the plain Qwen3-4B. The [Z-Image notes](../models/z-image-turbo.md) say this copy works.

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `z_image_turbo-Q4_0.gguf` (in `models/`) | The picture maker, GGUF Q4_0 | 3.7 GB | [leejet/Z-Image-Turbo-GGUF](https://huggingface.co/leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q4_0.gguf) |
| `z-image-turbo/vae/diffusion_pytorch_model.safetensors` | VAE | 168 MB | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/resolve/main/vae/diffusion_pytorch_model.safetensors) |
| `z-image-turbo/tokenizer/tokenizer.json` | Tokenizer for the text encoder | 11.4 MB | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/resolve/main/tokenizer/tokenizer.json) |
| `qwen3-4b-gguf/Qwen3-4B-Q4_K_M.gguf` | Text encoder, plain Qwen3-4B | 2.5 GB | [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf) |

```
models/
  z_image_turbo-Q4_0.gguf
  z-image-turbo/
    vae/diffusion_pytorch_model.safetensors
    tokenizer/tokenizer.json
  qwen3-4b-gguf/
    Qwen3-4B-Q4_K_M.gguf
```

```
stingray image -m models/z_image_turbo-Q4_0.gguf --vae models/z-image-turbo/vae/diffusion_pytorch_model.safetensors --qwen-encoder models/qwen3-4b-gguf/Qwen3-4B-Q4_K_M.gguf --qwen-tokenizer models/z-image-turbo/tokenizer/tokenizer.json -p "a red fox in snow" -W 512 -H 512 --steps 4 -o out.png
```

## FLUX.3 Klein, quick model

**Stars:** ★★★★☆. It needs the least memory of the approved models. Faces and hands come out well. Maker's page: [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) (gated). The GGUF file comes from unsloth. Notes: [FLUX.3 Klein](../models/flux3-klein.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `flux3-klein/flux-3-image-klein-Q4_K_M.gguf` | The picture maker, quick model, GGUF Q4_K_M | 3.7 GB | [unsloth/flux-3-image-klein-GGUF](https://huggingface.co/unsloth/flux-3-image-klein-GGUF/resolve/main/flux-3-image-klein-Q4_K_M.gguf) |
| `krea-2-turbo/Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | Text encoder. Shared with Krea-2 Turbo, so download it once | 2.5 GB | [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3-VL-4B-Instruct-Q4_K_M.gguf) |
| `flux2-vae.safetensors` (in `models/`). Shared with FLUX.2 Klein 9B | VAE | 336 MB | [Comfy-Org/flux2-dev](https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors) |

```
models/
  flux2-vae.safetensors
  krea-2-turbo/
    Qwen3-VL-4B-Instruct-Q4_K_M.gguf
  flux3-klein/
    flux-3-image-klein-Q4_K_M.gguf
```

```
stingray image -m models/flux3-klein/flux-3-image-klein-Q4_K_M.gguf -p "a red fox in snow" -W 512 -H 512 --steps 16 -o out.png
```

The program finds the text encoder in the Krea-2 folder, which lies beside this one, and the VAE in `models/`. To keep the encoder somewhere else, add `--qwen-encoder` and the path.

## Mage-Flow Turbo

**Stars:** ★★★☆☆, approved as a **quick preview**. Good faces, hands, writing and watercolour in 15 to 19 s. It does not count: three bottles come out as two, two cats as one. For a picture in which the numbers matter, use Krea-2 Turbo. Maker: Microsoft; the files are Comfy-Org's copy: [Comfy-Org/Mage-Flow](https://huggingface.co/Comfy-Org/Mage-Flow). Notes: [Mage-Flow](../models/mage-flow.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `mage-flow/mage_flow_turbo_bf16.safetensors` | The picture maker, half precision | 8.2 GB | [Comfy-Org/Mage-Flow](https://huggingface.co/Comfy-Org/Mage-Flow/resolve/main/diffusion_models/mage_flow_turbo_bf16.safetensors) |
| `mage-flow/mage_flow_vae_bf16.safetensors` | VAE | 345 MB | [Comfy-Org/Mage-Flow](https://huggingface.co/Comfy-Org/Mage-Flow/resolve/main/vae/mage_flow_vae_bf16.safetensors) |
| `krea-2-turbo/Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | Text encoder. Shared with Krea-2 Turbo and FLUX.3 Klein, so download it once | 2.5 GB | [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3-VL-4B-Instruct-Q4_K_M.gguf) |

```
models/
  krea-2-turbo/
    Qwen3-VL-4B-Instruct-Q4_K_M.gguf
  mage-flow/
    mage_flow_turbo_bf16.safetensors
    mage_flow_vae_bf16.safetensors
```

```
stingray image -m models/mage-flow/mage_flow_turbo_bf16.safetensors -p "a red fox in snow" -W 512 -H 512 --steps 4 -o out.png
```

The program finds the text encoder in the Krea-2 folder, which lies beside this one. To keep it somewhere else, add `--qwen-encoder` and the path.

## Mage-Flow Edit Turbo

**Stars:** ★★★☆☆, approved as the **quick editor**. It changes a picture as your words ask in about half a minute and keeps the rest. It is weak at numbers of things. For the best result, use Qwen-Image 2.1 Turbo. Maker and files: as above. Notes: [Mage-Flow](../models/mage-flow.md). [Examples](../diffusion-samples/README.md#changing-a-picture-with-words).

It needs the VAE and the text encoder of Mage-Flow Turbo, and these two:

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `mage-flow/mage_flow_edit_turbo_bf16.safetensors` | The editor, half precision | 8.2 GB | [Comfy-Org/Mage-Flow](https://huggingface.co/Comfy-Org/Mage-Flow/resolve/main/diffusion_models/mage_flow_edit_turbo_bf16.safetensors) |
| `krea-2-turbo/mmproj-Qwen3VL-4B-Instruct-F16.gguf` | The text encoder's eye, which looks at your picture | 836 MB | [Qwen/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-4B-Instruct-F16.gguf) |

```
stingray image -m models/mage-flow/mage_flow_edit_turbo_bf16.safetensors -i photo.jpg -p "make it a snowy winter evening" -o out.png
```

Keep the eye in the text encoder's folder: the program looks for it there. To keep it somewhere else, add `--qwen-eye` and the path.

## MOSS-Image

**Stars:** ★★★★☆, approved for **photos on a PC with little memory** (owner, 2026-12-25). Maker: [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT); the add-on for 8 steps is a community file whose makers call it work in progress. Notes: [MOSS-Image](../models/moss-image.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `moss-image/MOSS-Image-SFT-Q4_K_M.gguf` | The picture maker | 3.2 GB | [unsloth/MOSS-Image-SFT-GGUF](https://huggingface.co/unsloth/MOSS-Image-SFT-GGUF/resolve/main/MOSS-Image-SFT-Q4_K_M.gguf) |
| `moss-image/Qwen3.5-9B-Q4_K_M.gguf` | Text encoder | 5.7 GB | [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf) |
| `moss-image/8-steps/lora.safetensors` | The add-on for 8 steps | 1.2 GB | [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd/resolve/main/lora.safetensors) |
| `flux2-vae.safetensors` (in `models/`). Shared with FLUX.2 Klein 9B, FLUX.3 Klein and Ideogram 4.6 | VAE | 336 MB | [Comfy-Org/flux2-dev](https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors) |

```
stingray image -m models/moss-image/MOSS-Image-SFT-Q4_K_M.gguf --turbo models/moss-image/8-steps/lora.safetensors -p "a red fox in snow" -W 512 -H 512 -o out.png
```

Without `--turbo` it takes 20 steps with guidance, about four and a half minutes, and draws a better watercolour.

## Ideogram 4.6

**Stars:** ★★★★☆, approved for **signs, menus and posters** (owner, 2026-12-25). Maker: [ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev); the GGUF file and the add-on come from third parties. Notes: [Ideogram 4.6](../models/ideogram.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `ideogram-4.6/ideogram_4.6-Q4_K_M.gguf` | The picture maker | 5.8 GB | [leejet/Ideogram-4.6-dev-GGUF](https://huggingface.co/leejet/Ideogram-4.6-dev-GGUF/resolve/main/ideogram_4.6-Q4_K_M.gguf) |
| `ideogram-4.6/2-steps/dmd2-2steps-lora.safetensors` | The add-on for 2 steps. **Rename it like this:** the number of steps is read from the name | 80 MB | [linoyts/Ideogram-4.6-dev-DMD2-2steps](https://huggingface.co/linoyts/Ideogram-4.6-dev-DMD2-2steps/resolve/main/pytorch_lora_weights.safetensors) |
| `qwen3-vl-8b-gguf/Qwen3VL-8B-Instruct-Q8_0.gguf` | Text encoder. Shared with Qwen-Image 2.1, so download it once | 8.7 GB | [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3VL-8B-Instruct-Q8_0.gguf) |
| `flux2-vae.safetensors` (in `models/`). Shared with FLUX.2 Klein 9B, FLUX.3 Klein and MOSS-Image | VAE | 336 MB | [Comfy-Org/flux2-dev](https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors) |

```
stingray image -m models/ideogram-4.6/ideogram_4.6-Q4_K_M.gguf --turbo models/ideogram-4.6/2-steps/dmd2-2steps-lora.safetensors -p "a chalkboard menu that says SOUP 4.50, BREAD 2.00, TEA 1.80, in a small cafe" -W 512 -H 512 -o out.png
```

For very small print draw at 1024x1024 (147 s).

## MiniMax-H3-Image

**Stars:** ★★☆☆☆. Supported for compatibility, **not on the approved list**: Krea-2 Turbo draws better pictures, and Mage-Flow Edit Turbo edits in a quarter of the time. Use 512x512 or larger; smaller pictures fall apart. Maker: [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image). Notes: [MiniMax-H3-Image](../models/minimax-h3-image.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `minimax-h3-image/minimax_h3_image_pruned-Q4_K_M.gguf` | The picture maker | 12.7 GB | [unsloth/MiniMax-H3-Image-GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/resolve/main/minimax_h3_image_pruned-Q4_K_M.gguf) |
| `minimax-h3-image/minimax_h3_image_vae_fp16.safetensors` | VAE | 1.2 GB | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/vae/minimax_h3_image_vae_fp16.safetensors) |
| `minimax-h3-image/p-h3-text-connector/diffusion_pytorch_model.safetensors` | The connector that fits the small text encoder to this model | 262 MB | [PrunaAI/P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image/resolve/main/text_connector/diffusion_pytorch_model.safetensors) |
| `krea-2-turbo/Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | Text encoder. Shared with Krea-2 Turbo, FLUX.3 Klein and Mage-Flow, so download it once | 2.5 GB | [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3-VL-4B-Instruct-Q4_K_M.gguf) |
| `krea-2-turbo/mmproj-Qwen3VL-4B-Instruct-F16.gguf`, only to change pictures | The text encoder's eye. Shared with Mage-Flow Edit Turbo | 836 MB | [Qwen/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-4B-Instruct-F16.gguf) |

```
stingray image -m models/minimax-h3-image/minimax_h3_image_pruned-Q4_K_M.gguf -p "a red fox in snow" -W 512 -H 512 -o out.png
```

## Chroma1

**Stars:** not given yet; the owner has not judged its pictures. Maker: lodestones ([HD](https://huggingface.co/lodestones/Chroma1-HD), [Flash](https://huggingface.co/lodestones/Chroma1-Flash), [Base](https://huggingface.co/lodestones/Chroma1-Base), [Radiance](https://huggingface.co/lodestones/Chroma1-Radiance)). The GGUF files come from third parties. Notes: [Chroma1](../models/chroma.md).

Take one of the four picture makers. **Flash** draws in a third of the time of **HD**. **Base** is meant for further training. **Radiance** draws pixels itself and needs no VAE; its makers are still training it.

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `chroma1/Chroma1-HD-Flash-Q4_K_M.gguf` | The picture maker, Flash: 8 steps | 5.6 GB | [silveroxides/Chroma1-Flash-GGUF](https://huggingface.co/silveroxides/Chroma1-Flash-GGUF/resolve/main/Chroma1-HD-Flash-Q4_K_M.gguf) |
| `chroma1/Chroma1-HD-Q4_K_M.gguf` | The picture maker, HD: 26 steps with guidance | 5.6 GB | [silveroxides/Chroma1-HD-GGUF](https://huggingface.co/silveroxides/Chroma1-HD-GGUF/resolve/main/Chroma1-HD-Q4_K_M.gguf) |
| `chroma1/Chroma1-Base-Q4_K_M.gguf` | The picture maker, Base: as HD | 5.6 GB | [silveroxides/Chroma1-Base-GGUF](https://huggingface.co/silveroxides/Chroma1-Base-GGUF/resolve/main/Chroma1-Base-Q4_K_M.gguf) |
| `chroma1/Chroma1-Radiance-latest_x0_0401-Q4_K_L.gguf` | The picture maker, Radiance of 1 April 2026: 28 steps with guidance | 6.2 GB | [stduhpf/Chroma1-Radiance-gguf](https://huggingface.co/stduhpf/Chroma1-Radiance-gguf/resolve/main/Chroma1-Radiance-latest_x0_0401-Q4_K_L.gguf) |
| `t5xxl_fp8_e4m3fn.safetensors` (in `models/`). Shared with FLUX.1-schnell | Text encoder (T5-XXL) | 4.9 GB | [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors) |
| `tokenizer_2/tokenizer.json` (in `models/`). Shared with FLUX.1-schnell | Tokenizer for T5 | 2.4 MB | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/tokenizer_2/tokenizer.json) (gated) |
| `ae.safetensors` (in `models/`). Shared with FLUX.1-schnell; not for Radiance | VAE | 335 MB | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/ae.safetensors) (gated) |

```
stingray image -m models/chroma1/Chroma1-HD-Flash-Q4_K_M.gguf -p "a red fox in snow" -W 512 -H 512 -o out.png
```

Keep "Flash" or "Base" in the file's name: HD, Flash and Base are alike inside, and the name decides the steps and the guidance.

## SDXL-Turbo

**Stars:** ★★★☆☆. The fastest model on this list. Hands are its weak point. Maker's page: [stabilityai/sdxl-turbo](https://huggingface.co/stabilityai/sdxl-turbo). Notes: [Stable Diffusion](../models/stable-diffusion.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `sd_xl_turbo_1.0_fp16.safetensors` (in `models/`) | The picture maker, both text encoders and the VAE, in one file | 6.9 GB | [stabilityai/sdxl-turbo](https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors) |
| `clip_tokenizer.json` (in `models/`). The same file for every SDXL and Stable Diffusion model | Tokenizer for CLIP | 2.2 MB | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer.json) |

```
models/
  sd_xl_turbo_1.0_fp16.safetensors
  clip_tokenizer.json
```

```
stingray image -m models/sd_xl_turbo_1.0_fp16.safetensors -p "a red fox in snow" -W 512 -H 512 --steps 4 -o out.png
```

The picture is drawn at 512×512 and again, lightly, at 1024×1024, which puts small faces right. `--second-pass 1` stops after the first, for a quick draft.

## SDXL Lightning models

Three community models on the SDXL network, made to draw in about five steps. They take the same time and the same commands; only the look differs.

| Model | Stars | Look | Maker's page |
|---|---|---|---|
| **DreamShaper XL Lightning** | ★★★★☆ | The one to take, and the only one of the three on the approved list. Faces and groups come out right the most often | [Lykon/dreamshaper-xl-lightning](https://huggingface.co/Lykon/dreamshaper-xl-lightning) |
| **Juggernaut XL Lightning** | ★★★☆☆ | Natural portraits and the best hands of the three; faces at the back are soft | [RunDiffusion/Juggernaut-XL-Lightning](https://huggingface.co/RunDiffusion/Juggernaut-XL-Lightning) |
| **RealVisXL 5.0 Lightning** | ★★★☆☆ | Like a photo, sometimes dark | [SG161222/RealVisXL_V5.0_Lightning](https://huggingface.co/SG161222/RealVisXL_V5.0_Lightning) |

Writing is their weak point: of three signs that should say OPEN, none was right. Notes: [Stable Diffusion](../models/stable-diffusion.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `sdxl-lightning/DreamShaperXL_Lightning.safetensors` | The picture maker, both text encoders and the VAE, in one file | 6.9 GB | [Lykon/dreamshaper-xl-lightning](https://huggingface.co/Lykon/dreamshaper-xl-lightning/resolve/main/DreamShaperXL_Lightning.safetensors) |
| `sdxl-lightning/Juggernaut_RunDiffusionPhoto2_Lightning_4Steps.safetensors` | The same, for Juggernaut | 7.1 GB | [RunDiffusion/Juggernaut-XL-Lightning](https://huggingface.co/RunDiffusion/Juggernaut-XL-Lightning/resolve/main/Juggernaut_RunDiffusionPhoto2_Lightning_4Steps.safetensors) |
| `sdxl-lightning/RealVisXL_V5.0_Lightning_fp16.safetensors` | The same, for RealVisXL | 6.9 GB | [SG161222/RealVisXL_V5.0_Lightning](https://huggingface.co/SG161222/RealVisXL_V5.0_Lightning/resolve/main/RealVisXL_V5.0_Lightning_fp16.safetensors) |
| `clip_tokenizer.json` (in `models/`). The same file for every SDXL and Stable Diffusion model | Tokenizer for CLIP | 2.2 MB | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer.json) |

```
models/
  clip_tokenizer.json
  sdxl-lightning/
    DreamShaperXL_Lightning.safetensors
```

```
stingray image -m models/sdxl-lightning/DreamShaperXL_Lightning.safetensors -p "six friends laughing around a dinner table" -o out.png
```

Leave the steps, guidance and size out: a file with "Lightning" in its name gets 5 steps, guidance 2 and a light second pass, and the picture is 1024×1024.

## Stable Diffusion 3.5 Medium

**Stars:** ★★★☆☆. It has the best light on this list, but it is slow at 20 steps. The fingers of its test picture ran together a little. Maker's page: [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) (gated). The GGUF file comes from city96. Notes: [Stable Diffusion](../models/stable-diffusion.md).

The first two text encoders below come from Stability's SDXL-Turbo repository, which needs no login. Their sizes match Stability's copies of the same encoders in the gated Stable Diffusion 3.5 repository (`text_encoders/clip_l.safetensors` and `text_encoder_2/model.fp16.safetensors`). The first also has the same SHA-256 as the ungated `clip_l.safetensors` link in the FLUX.1-schnell section.

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `sd3.5_medium-Q4_K_M.gguf` (in `models/`) | The picture maker, GGUF Q4_K_M | 1.8 GB | [city96/stable-diffusion-3.5-medium-gguf](https://huggingface.co/city96/stable-diffusion-3.5-medium-gguf/resolve/main/sd3.5_medium-Q4_K_M.gguf) |
| `sd35-medium-aux/text_encoder/model.fp16.safetensors` | Text encoder 1 (CLIP-L). Same SHA-256 as `clip_l.safetensors` for FLUX.1-schnell | 246 MB | [stabilityai/sdxl-turbo](https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/text_encoder/model.fp16.safetensors) |
| `sd35-medium-aux/text_encoder_2/model.fp16.safetensors` | Text encoder 2 (CLIP-G) | 1.4 GB | [stabilityai/sdxl-turbo](https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/text_encoder_2/model.fp16.safetensors) |
| `sd35-medium-aux/vae/diffusion_pytorch_model.safetensors` | VAE. **Closest match, not the copy we tested**; see the note | 168 MB | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/resolve/main/vae/diffusion_pytorch_model.safetensors) (gated) |
| `clip_tokenizer.json` (in `models/`). Shared with FLUX.1-schnell | Tokenizer for CLIP | 2.2 MB | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer.json) |
| `t5xxl_fp8_e4m3fn.safetensors` (in `models/`). Optional. Shared with FLUX.1-schnell | Third text encoder, T5-XXL | 4.9 GB | [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors) |
| `tokenizer_2/tokenizer.json` (in `models/`). Optional. Shared with FLUX.1-schnell | Tokenizer for T5. **Closest match**; see the note | 2.4 MB | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/tokenizer_2/tokenizer.json) (gated) |

```
models/
  sd3.5_medium-Q4_K_M.gguf
  clip_tokenizer.json
  t5xxl_fp8_e4m3fn.safetensors
  tokenizer_2/
    tokenizer.json
  sd35-medium-aux/
    text_encoder/model.fp16.safetensors
    text_encoder_2/model.fp16.safetensors
    vae/diffusion_pytorch_model.safetensors
```

```
stingray image -m models/sd3.5_medium-Q4_K_M.gguf --clip-l models/sd35-medium-aux/text_encoder/model.fp16.safetensors --clip-g models/sd35-medium-aux/text_encoder_2/model.fp16.safetensors --vae models/sd35-medium-aux/vae/diffusion_pytorch_model.safetensors --clip-tokenizer models/clip_tokenizer.json --t5xxl models/t5xxl_fp8_e4m3fn.safetensors --t5-tokenizer models/tokenizer_2/tokenizer.json -p "a red fox in snow" -W 512 -H 512 --steps 20 -o out.png
```

To skip the optional T5 reader, leave out `--t5xxl` and `--t5-tokenizer` and their paths.

**VAE note.** We tested a 335 MB copy of this VAE. The public files we checked have no copy of that size under this name. The link above is the closest: the same VAE at half the size, from Stability's gated repository. It has not been run with this program, so treat it as unverified.

**Tokenizer note.** The T5 tokenizer we tested is 366 bytes smaller than the linked file, which comes from FLUX.1-schnell's gated repository. It has not been run with this link either.

## FLUX.1-schnell

**Stars:** ★★★☆☆. An earlier fast FLUX model. Its test picture had nothing that stood out. It is not on the approved list. Maker's page: [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) (gated). The GGUF file comes from city96. Notes: [FLUX](../models/flux.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `flux1-schnell-Q4_K_S.gguf` (in `models/`) | The picture maker, GGUF Q4_K_S | 6.8 GB | [city96/FLUX.1-schnell-gguf](https://huggingface.co/city96/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-Q4_K_S.gguf) |
| `ae.safetensors` (in `models/`) | VAE | 335 MB | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/ae.safetensors) (gated) |
| `clip_l.safetensors` (in `models/`) | Text encoder 1 (CLIP-L) | 246 MB | [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors) |
| `clip_tokenizer.json` (in `models/`). Shared with Stable Diffusion 3.5 Medium | Tokenizer for CLIP | 2.2 MB | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer.json) |
| `t5xxl_fp8_e4m3fn.safetensors` (in `models/`). Shared with Stable Diffusion 3.5 Medium | Text encoder 2 (T5-XXL) | 4.9 GB | [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors) |
| `tokenizer_2/tokenizer.json` (in `models/`). Shared with Stable Diffusion 3.5 Medium | Tokenizer for T5. **Closest match**; see the note | 2.4 MB | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/tokenizer_2/tokenizer.json) (gated) |

```
models/
  flux1-schnell-Q4_K_S.gguf
  ae.safetensors
  clip_l.safetensors
  clip_tokenizer.json
  t5xxl_fp8_e4m3fn.safetensors
  tokenizer_2/
    tokenizer.json
```

```
stingray image -m models/flux1-schnell-Q4_K_S.gguf --vae models/ae.safetensors --clip-l models/clip_l.safetensors --clip-tokenizer models/clip_tokenizer.json --t5xxl models/t5xxl_fp8_e4m3fn.safetensors --t5-tokenizer models/tokenizer_2/tokenizer.json -p "a red fox in snow" -W 512 -H 512 --steps 4 -o out.png
```

**Tokenizer note.** The T5 tokenizer we tested is 366 bytes smaller than the linked file. See the note under Stable Diffusion 3.5 Medium.

## SDXL base 1.0

**Stars:** ★★☆☆☆. Slow, and superseded by the models above. Maker's page: [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). Notes: [Stable Diffusion](../models/stable-diffusion.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `sdxl-base/sd_xl_base_1.0.safetensors` | The picture maker, both text encoders and the VAE, in one file | 6.9 GB | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors) |
| `sdxl-base/clip_tokenizer.json`. The same file for every SDXL and Stable Diffusion model | Tokenizer for CLIP | 2.2 MB | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer.json) |

```
models/
  sdxl-base/
    sd_xl_base_1.0.safetensors
    clip_tokenizer.json
```

```
stingray image -m models/sdxl-base/sd_xl_base_1.0.safetensors -p "a red fox in snow" -W 1024 -H 1024 --steps 20 -o out.png
```

## Stable Diffusion 1.5

**Stars:** ★☆☆☆☆. The simplest first test, and kept for that reason. Its sign said "OPEN REDM" in the test picture, and there was no boat. Maker's page: [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5). Notes: [Stable Diffusion](../models/stable-diffusion.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `v1-5-pruned-emaonly.safetensors` (in `models/`) | The picture maker, both text parts and the VAE, in one file | 4.3 GB | [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors) |
| `clip_tokenizer.json` (in `models/`). The same file for every SDXL and Stable Diffusion model | Tokenizer for CLIP | 2.2 MB | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer.json) |

```
models/
  v1-5-pruned-emaonly.safetensors
  clip_tokenizer.json
```

```
stingray image -m models/v1-5-pruned-emaonly.safetensors -p "a red fox in snow" -W 512 -H 512 --steps 20 -o out.png
```

## Realistic Vision 5.1

**Stars:** ★★☆☆☆. Stable Diffusion 1.5 trained further for photos. Clearly better than the original in the same time and little memory (4.3 GB), with good portraits; small faces, teeth, fingers and
writing still go wrong. With the [LCM add-on](#extras) it needs 4 steps and 11 to 12 s. Maker's page: [SG161222/Realistic_Vision_V5.1_noVAE](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE). Notes: [Stable Diffusion](../models/stable-diffusion.md).

| File (save it as) | What it is | Size | Download |
|---|---|---|---|
| `realistic-vision/Realistic_Vision_V5.1_fp16-no-ema.safetensors` | The picture maker and its text encoder | 2.1 GB | [SG161222/Realistic_Vision_V5.1_noVAE](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/resolve/main/Realistic_Vision_V5.1_fp16-no-ema.safetensors) |
| `realistic-vision/vae-ft-mse-840000-ema-pruned.safetensors` | The VAE its maker recommends | 335 MB | [stabilityai/sd-vae-ft-mse-original](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/resolve/main/vae-ft-mse-840000-ema-pruned.safetensors) |
| `clip_tokenizer.json` (in `models/`). The same file for every SDXL and Stable Diffusion model | Tokenizer for CLIP | 2.2 MB | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer.json) |

```
models/
  clip_tokenizer.json
  realistic-vision/
    Realistic_Vision_V5.1_fp16-no-ema.safetensors
    vae-ft-mse-840000-ema-pruned.safetensors
```

```
stingray image -m models/realistic-vision/Realistic_Vision_V5.1_fp16-no-ema.safetensors --vae models/realistic-vision/vae-ft-mse-840000-ema-pruned.safetensors --sampler dpm2m-karras -p "an old fisherman, harbour, morning light" -W 512 -H 512 --steps 20 -o out.png
```

## Extras

| File | What it is | Size | Download | Use |
|---|---|---|---|---|
| `RealESRGAN_x4plus.safetensors` (in `models/`) | Upscaler: makes the picture four times larger | 67 MB | [Comfy-Org/Real-ESRGAN](https://huggingface.co/Comfy-Org/Real-ESRGAN/resolve/main/RealESRGAN_x4plus.safetensors) | Add `--upscaler models/RealESRGAN_x4plus.safetensors` to a command above |
| `seedvr2/seedvr2_3b_fp16.safetensors` | [SeedVR2](../models/seedvr2.md), the recommended enlarger: twice as large and sharper | 6.8 GB | [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_fp16.safetensors) | Add `--upscaler models/seedvr2/seedvr2_3b_fp16.safetensors` to a command above |
| `seedvr2/seedvr2_ema_vae_fp16.safetensors` | SeedVR2's converter, which it needs | 501 MB | [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors) | Found beside SeedVR2 |
| `controlnet-sd15-canny/diffusion_pytorch_model.safetensors` | ControlNet Canny for Stable Diffusion 1.5: follows the edges of a picture you give it | 1.4 GB | [lllyasviel/sd-controlnet-canny](https://huggingface.co/lllyasviel/sd-controlnet-canny/resolve/main/diffusion_pytorch_model.safetensors) | `--control-net`, with `--control-image photo.jpg --canny` |
| `lora/lcm-lora-sdv1-5.safetensors` | Add-on for Stable Diffusion 1.5 and Realistic Vision: 4 to 8 steps in place of 20 | 135 MB | [latent-consistency/lcm-lora-sdv1-5](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/resolve/main/pytorch_lora_weights.safetensors) (rename it) | `--lora`, with `--sampler lcm --steps 4 --cfg-scale 1` |
| `lora/pixel-art-xl.safetensors` | Add-on for the SDXL models: pixel art | 171 MB | [nerijs/pixel-art-xl](https://huggingface.co/nerijs/pixel-art-xl/resolve/main/pixel-art-xl.safetensors) | `--lora`, and "pixel art" in the prompt |
| `lora/krea-2-softwatercolor.safetensors` | Add-on for Krea-2 Turbo: soft Art Deco watercolour | 469 MB | [krea/Krea-2-LoRA-softwatercolor](https://huggingface.co/krea/Krea-2-LoRA-softwatercolor/resolve/main/softwatercolor.safetensors) (rename it) | `--lora`, with `--steps 8` and "Art Deco watercolor style" in the prompt |
| `flux3-klein/flux-3-image-klein-base-Q4_K_M.gguf` | FLUX.3 Klein slow model, which the turbo add-on needs | 3.6 GB | [unsloth/flux-3-image-klein-base-GGUF](https://huggingface.co/unsloth/flux-3-image-klein-base-GGUF/resolve/main/flux-3-image-klein-base-Q4_K_M.gguf) | See the add-on command |
| `flux3-klein/Flux-3-Klein-turbo-pdd-4_8-steps-comfy.safetensors` | FLUX.3 Klein turbo add-on: 8 steps with the slow model. Not on the approved list | 704 MB | [NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps](https://huggingface.co/NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps/resolve/main/Flux-3-Klein-turbo-pdd-4_8-steps-comfy.safetensors) | See the add-on command |

SeedVR2 is the recommended enlarger (owner, 2026-12-25): skin, hair and cloth look real where Real-ESRGAN smooths them ([side by side](../diffusion-samples/README.md#seedvr2-makes-a-picture-larger)). Real-ESRGAN is a small download and makes the picture four times larger.
To enlarge a picture you have: `stingray image -m models/seedvr2/seedvr2_3b_fp16.safetensors -i photo.png --enlarge 2 -o large.png`.

Upscaler command, added to any command above:

```
stingray image -m models/flux3-klein/flux-3-image-klein-Q4_K_M.gguf --upscaler models/RealESRGAN_x4plus.safetensors -p "a red fox in snow" -W 512 -H 512 --steps 16 -o out.png
```

FLUX.3 Klein turbo add-on command. It uses the same text encoder and VAE as the quick model:

```
stingray image -m models/flux3-klein/flux-3-image-klein-base-Q4_K_M.gguf --turbo models/flux3-klein/Flux-3-Klein-turbo-pdd-4_8-steps-comfy.safetensors -p "a red fox in snow" -W 512 -H 512 --steps 8 -o out.png
```

Stable Diffusion 1.5 in 4 steps, with the LCM add-on:

```
stingray image -m models/v1-5-pruned-emaonly.safetensors --lora models/lora/lcm-lora-sdv1-5.safetensors --sampler lcm --steps 4 --cfg-scale 1 -p "a red fox in snow" -W 512 -H 512 -o out.png
```

The ControlNet and the add-ons work with Stable Diffusion 1.5 and Realistic Vision, add-ons made for SDXL with the SDXL models: [how to use it](images-and-video.md#more-things-to-do).

## How to download

**Shared files: download each once.**

- `krea-2-turbo/Qwen3-VL-4B-Instruct-Q4_K_M.gguf`: Krea-2 Turbo, FLUX.3 Klein (quick model), Mage-Flow Turbo, Mage-Flow Edit Turbo and MiniMax-H3-Image.
- `mage-flow/mage_flow_vae_bf16.safetensors`: both Mage-Flow models.
- `flux2-vae.safetensors`: FLUX.2 Klein 9B, FLUX.3 Klein (quick model), MOSS-Image and Ideogram 4.6.
- `qwen3-vl-8b-gguf/Qwen3VL-8B-Instruct-Q8_0.gguf`: Qwen-Image 2.1 and Ideogram 4.6.
- `clip_tokenizer.json`, `t5xxl_fp8_e4m3fn.safetensors`, `tokenizer_2/tokenizer.json` and `clip_l.safetensors`: FLUX.1-schnell and Stable Diffusion 3.5 Medium. Chroma1 uses the second and third of these, and FLUX.1-schnell's `ae.safetensors`. The CLIP-L that Stable Diffusion 3.5 uses has the same SHA-256 as `clip_l.safetensors`, so you can copy one file to the other's path.

**1. Click.** Open a link and press the download button on the file's page. Save the file at the path in the section's layout. Make the folder first if it does not exist.

**2. Gated links.** Sign in to Hugging Face with a free account, open the repository page, and accept its terms once. After that the link works. Ungated links need nothing.

**3. Command line, which can resume.** In PowerShell, call `curl.exe`. Plain `curl` there is a different command. `-L` follows the redirect, `-o` sets the file name, and `-C -` resumes a download that stopped.

```
New-Item -ItemType Directory -Force -Path models\krea-2-turbo
curl.exe -L -C - -o models/krea-2-turbo/Krea-2-Turbo-Q4_K_M.gguf "https://huggingface.co/realrebelai/KREA-2_GGUFs/resolve/main/TURBO/Krea-2-Turbo-Q4_K_M.gguf"
```

**4. `stingray pull`, where it fits.** `stingray pull` fetches a GGUF file that sits at the top of its Hugging Face repository. Give the exact file name with `-q`. It checks the SHA-256 when Hugging Face publishes one. Run these from the folder that contains `models/`:

| File | Command |
|---|---|
| `flux-2-klein-9b-Q4_K_M.gguf` | `stingray pull -r unsloth/FLUX.2-klein-9B-GGUF -q flux-2-klein-9b-Q4_K_M.gguf -o models/flux2-klein-9b` |
| `Qwen3-8B-Q4_K_M.gguf` | `stingray pull -r Qwen/Qwen3-8B-GGUF -q Qwen3-8B-Q4_K_M.gguf -o models/flux2-klein-9b` |
| `flux-3-image-klein-Q4_K_M.gguf` | `stingray pull -r unsloth/flux-3-image-klein-GGUF -q flux-3-image-klein-Q4_K_M.gguf -o models/flux3-klein` |
| `flux-3-image-klein-base-Q4_K_M.gguf` | `stingray pull -r unsloth/flux-3-image-klein-base-GGUF -q flux-3-image-klein-base-Q4_K_M.gguf -o models/flux3-klein` |
| `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` (shared) | `stingray pull -r unsloth/Qwen3-VL-4B-Instruct-GGUF -q Qwen3-VL-4B-Instruct-Q4_K_M.gguf -o models/krea-2-turbo` |
| `qwen-image-2.1-turbo-Q5_K_M.gguf` | `stingray pull -r unsloth/Qwen-Image-2.1-Turbo-GGUF -q qwen-image-2.1-turbo-Q5_K_M.gguf -o models/qwen-image-2.1-turbo-gguf` |
| `Qwen3VL-8B-Instruct-Q8_0.gguf` | `stingray pull -r Qwen/Qwen3-VL-8B-Instruct-GGUF -q Qwen3VL-8B-Instruct-Q8_0.gguf -o models/qwen3-vl-8b-gguf` |
| `z_image_turbo-Q4_0.gguf` | `stingray pull -r leejet/Z-Image-Turbo-GGUF -q z_image_turbo-Q4_0.gguf -o models` |
| `Qwen3-4B-Q4_K_M.gguf` | `stingray pull -r Qwen/Qwen3-4B-GGUF -q Qwen3-4B-Q4_K_M.gguf -o models/qwen3-4b-gguf` |
| `sd3.5_medium-Q4_K_M.gguf` | `stingray pull -r city96/stable-diffusion-3.5-medium-gguf -q sd3.5_medium-Q4_K_M.gguf -o models` |
| `flux1-schnell-Q4_K_S.gguf` | `stingray pull -r city96/FLUX.1-schnell-gguf -q flux1-schnell-Q4_K_S.gguf -o models` |

`pull` does not fetch safetensors files, VAEs, tokenizers, or the Krea-2 file (it sits in a `TURBO/` folder). Use the links for those.

**5. Check the SHA-256 (Windows).** Run this in PowerShell:

```
Get-FileHash -Algorithm SHA256 models\krea-2-turbo\Krea-2-Turbo-Q4_K_M.gguf
```

Compare the `Hash` value with the SHA256 shown on the file's page on Hugging Face. They must match exactly. `stingray pull` makes this check for you.

For video models, see [Wan video](../models/wan-video.md).
