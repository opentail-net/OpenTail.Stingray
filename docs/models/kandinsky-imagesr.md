# Kandinsky ImageSR 2.0 Flash

The experimental command-line route runs the official Flash Q8_0 GGUF with the matching FLUX VAE. Download the transformer and VAE from the [Flash release](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash).

```sh
stingray image -m Kandinsky-ImageSR-2.0-Flash-Q8_0.gguf \
  --vae vae/diffusion_pytorch_model.safetensors \
  --init-image input.png --enlarge 2 --backend vulkan --verbose -o enlarged.png
```

`--enlarge 1` enhances at the input size. `--enlarge 2` and `--enlarge 4` multiply each side. The route uses the checkpoint's default timestep for each factor and takes one input image. Vulkan accelerates the VAE. The transformer runs on the CPU.

On the Ryzen 7 5700G, a 256×256 image enlarged to 512×512 in 34.5 seconds, including model load and PNG export. The 47 transformer blocks took about 28.5 seconds. This is one measured run on one input.
