# ACE-Step 1.5 Turbo

Stingray supports ACE-Step 1.5 Turbo music generation through `stingray audio`. The route accepts a style prompt and optional lyrics. Empty lyrics select instrumental generation. The Turbo schedule is fixed at eight steps. `--shift` accepts 1, 2, or 3.

## Files

The CLI needs the Turbo transformer, the ACE-Step VAE, and the Qwen3-Embedding 0.6B GGUF. It looks for the VAE beside the transformer at `vae.safetensors`, `vae/diffusion_pytorch_model.safetensors`, or `vae/ace_1.5_vae.safetensors`. It searches the model directory and its parents for `Qwen3-Embedding-0.6B-Q8_0.gguf` or `embed/Qwen3-Embedding-0.6B-Q8_0.gguf`. Use `--text-encoder` to specify another location.

Example layout

```text
F:/_models/audio/acestep-v15/
  turbo.safetensors
  vae/diffusion_pytorch_model.safetensors
F:/_models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf
```

## Instrumental

```powershell
stingray audio -m F:/_models/audio/acestep-v15/turbo.safetensors `
  -p "warm, intimate acoustic folk with soft guitar and brushed percussion" `
  --duration 5 --seed 42 --backend cpu -o ace-step-instrumental.wav
```

## Lyrics

```powershell
stingray audio -m F:/_models/audio/acestep-v15/turbo.safetensors `
  -p "bright indie pop, clear lead vocal, steady drums" `
  --lyrics "[verse]`nMorning light is on the street`n[chorus]`nWe can hear a steady beat" `
  --duration 8 --seed 42 --shift 2 --backend cpu -o ace-step-song.wav
```

`--steps` may be omitted or set to 8. Other values are rejected because Turbo uses its fixed eight-step schedule. Lyrics can also be read from `--lyrics-file`. The CLI does not use the optional planner language model, and it does not provide planner-generated lyric-to-code conditioning.

## Host check

On the Ryzen 7 5700G system with integrated Radeon graphics, a 2-second instrumental sample took 27.5 seconds on CPU including load. A 2-second short-lyrics sample took 31.8 seconds. Both outputs are linked in the [audio sample index](../audio-samples/README.md). A first attempted CPU run exposed that the pipeline's default backend resolver could still select Vulkan when the CLI passed no backend; the CLI now sets the CPU override for the duration of ACE-Step generation, and the successful CPU runs report `DiT(GPU=False)`. These are short route checks, not a quality comparison or full-song performance claim.

The local Qwen embedding file used in the current test setup is `F:/_models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf`; the Turbo transformer is `F:/_models/audio/acestep-v15/turbo.safetensors`, and its VAE is `F:/_models/audio/acestep-v15/vae/diffusion_pytorch_model.safetensors`.

## License

The upstream model repository advertises MIT, but the checked weights repository does not include a license file. Review the exact weight and dependency terms before redistribution or paid service use. See the [upstream VAE directory](https://huggingface.co/ACE-Music/Ace-Step1.5/tree/main/vae).
