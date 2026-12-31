namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    public sealed class Settings : CommandSettings
    {
        [CommandOption("-m|--model")]
        [Description("Path to diffusion model GGUF or safetensors directory (FLUX.1, Z-Image-Turbo, …)")]
        public string? ModelPath { get; init; }

        [CommandOption("-p|--prompt")]
        [Description("Text prompt describing the image to generate")]
        public string? Prompt { get; init; }

        [CommandOption("--negative-prompt")]
        [Description("Negative prompt — what to avoid in the generated image")]
        public string? NegativePrompt { get; init; }

        [CommandOption("--vae")]
        [Description("Path to VAE safetensors file or directory (ae.safetensors or vae/ dir)")]
        public string? VaePath { get; init; }

        // ── Z-Image options ───────────────────────────────────────────────

        [CommandOption("--qwen-encoder")]
        [Description("(Z-Image) Path to Qwen3-4B GGUF text encoder (from Qwen/Qwen3-4B-GGUF)")]
        public string? QwenEncoderPath { get; init; }

        [CommandOption("--qwen-eye <PATH>")]
        [Description("(Qwen-Image 2.1 with --init-image) Path to the mmproj GGUF of the Qwen3-VL text encoder; default: the mmproj file beside --qwen-encoder")]
        public string? QwenEyePath { get; init; }

        [CommandOption("--qwen-tokenizer")]
        [Description("(Z-Image) Path to Qwen3 tokenizer.json")]
        public string? QwenTokenizerPath { get; init; }

        // ── Wan options ──────────────────────────────────────────────────

        [CommandOption("--umt5-encoder")]
        [Description("(Wan) Path to the real UMT5-XXL text encoder safetensors (converted from Wan-AI/Wan2.1-T2V-1.3B's models_t5_umt5-xxl-enc-bf16.pth)")]
        public string? Umt5EncoderPath { get; init; }

        [CommandOption("--umt5-tokenizer")]
        [Description("(Wan) Path to the real UMT5 tokenizer.json (Wan-AI/Wan2.1-T2V-1.3B's google/umt5-xxl/tokenizer.json)")]
        public string? Umt5TokenizerPath { get; init; }

        [CommandOption("--high-noise-model <PATH>")]
        [Description("(Wan A14B) High-noise GGUF expert; -m supplies the low-noise expert")]
        public string? HighNoiseModelPath { get; init; }

        [CommandOption("--low-noise-lora <PATH>")]
        [Description("(Wan A14B) LoRA for the low-noise expert; repeatable, pair with --high-noise-lora")]
        public string[]? LowNoiseLoras { get; init; }

        [CommandOption("--high-noise-lora <PATH>")]
        [Description("(Wan A14B) LoRA for the high-noise expert; repeatable, pair with --low-noise-lora")]
        public string[]? HighNoiseLoras { get; init; }

        [CommandOption("--high-noise-boundary <VALUE>")]
        [Description("(Wan A14B) Noise-level boundary for high/low expert handoff (default: 0.5)")]
        [DefaultValue(0.5f)]
        public float HighNoiseBoundary { get; init; } = 0.5f;

        [CommandOption("--ngl|--n-gpu-layers|--gpu-layers|-g")]
        [Description("(Z-Image) GPU acceleration: -1 = auto (CUDA→Vulkan→CPU, default), 0 = CPU only")]
        [DefaultValue(-1)]
        public int NGpuLayers { get; init; }

        [CommandOption("--device")]
        [Description("(Z-Image) GPU to use: auto (default), none/cpu, an index (0, 1), or a named device (CUDA0, Vulkan1)")]
        public string? Device { get; init; }

        [CommandOption("--backend")]
        [Description("Compute backend: auto (default), cuda, vulkan, cpu. FLUX.2 dev runs on the CPU unless told vulkan")]
        public string? Backend { get; init; }

        // ── FLUX options ──────────────────────────────────────────────────

        [CommandOption("--clip-l")]
        [Description("(FLUX) Path to CLIP-L encoder safetensors")]
        public string? ClipLPath { get; init; }

        [CommandOption("--clip-g")]
        [Description("(SD3/3.5) Path to OpenCLIP-bigG encoder safetensors -- when given together with --clip-l and --vae, -m is read as the standalone MMDiT transformer safetensors (the standard diffusers multi-file layout) instead of a single combined checkpoint")]
        public string? ClipGPath { get; init; }

        [CommandOption("--clip-tokenizer")]
        [Description("(FLUX) Path to CLIP tokenizer.json")]
        public string? ClipTokenizerPath { get; init; }

        [CommandOption("--t5xxl")]
        [Description("(FLUX, SD3/3.5, Chroma) Path to T5-XXL encoder safetensors; optional for SD3/3.5")]
        public string? T5XXLPath { get; init; }

        [CommandOption("--t5-tokenizer")]
        [Description("(FLUX, SD3/3.5, Chroma) Path to T5 tokenizer.json")]
        public string? T5TokenizerPath { get; init; }

        // ── Common options ────────────────────────────────────────────────

        [CommandOption("-W|--width")]
        [Description("Output image width in pixels — must be divisible by 16 (default: 512)")]
        [DefaultValue(512)]
        public int Width { get; init; }

        [CommandOption("-H|--height")]
        [Description("Output image height in pixels — must be divisible by 16 (default: 512)")]
        [DefaultValue(512)]
        public int Height { get; init; }

        [CommandOption("--steps")]
        [Description("Denoising steps (default: 4 for Z-Image-Turbo, 4 for FLUX schnell, 20 for dev)")]
        [DefaultValue(0)]
        public int Steps { get; init; }

        [CommandOption("--cfg-scale")]
        [Description("Guidance scale — not used for Z-Image (distilled), 1.0 for FLUX schnell, 3.5 for FLUX dev (default: auto)")]
        [DefaultValue(-1f)]
        public float CfgScale { get; init; }

        [CommandOption("--clip-skip")]
        [Description("(SDXL) Number of final CLIP blocks to skip (1 = current/default penultimate hidden state, 2 = one block earlier)")]
        [DefaultValue(1)]
        public int ClipSkip { get; init; } = 1;

        [CommandOption("-s|--seed")]
        [Description("RNG seed (-1 = random, default: -1)")]
        [DefaultValue(-1)]
        public int Seed { get; init; }

        [CommandOption("-o|--output")]
        [Description("Output PNG file path (default: output.png)")]
        public string? OutputPath { get; init; }

        [CommandOption("--upscaler")]
        [Description("Makes the finished picture larger, with the weights at this path (.safetensors): ESRGAN or Real-ESRGAN by their own ×2 or ×4, or SeedVR2 by --enlarge, with its converter beside it")]
        public string? Upscaler { get; init; }

        /// <summary>The upscaler that works inside the picture models' own pipelines: ESRGAN's kind.</summary>
        internal string? UpscalerPath => SeedVr2Path is null ? Upscaler : null;

        /// <summary>SeedVR2 as the upscaler. It runs once the picture is finished and its model is out of memory.</summary>
        internal string? SeedVr2Path => Upscaler is { } path && IsSeedVr2(path) ? path : null;

        [CommandOption("--upscale-blend")]
        [Description("Blend factor for the upscaled result (0.0–1.0). 1.0 = full RRDB (sharpest), <1.0 softens by blending with bicubic. Default 1.0.")]
        [DefaultValue(1.0f)]
        public float UpscaleBlend { get; init; } = 1.0f;

        [CommandOption("--enlarge <FACTOR>")]
        [Description("Enlarge each side by this factor (default: 2). Kandinsky Flash takes 1, 2 or 4. SeedVR2 takes 1 to 4 as the model or --upscaler. A factor of 1 keeps the size")]
        public float? Enlarge { get; init; }

        [CommandOption("--check")]
        [Description("Count in the finished picture what the prompt asks a number of (three bottles, two cats) and say where it differs. A Qwen3-VL looks at it: the model's own prompt reader, --qwen-encoder, or one in the folders beside the model, with its mmproj file")]
        [DefaultValue(false)]
        public bool Check { get; init; }

        [CommandOption("--redraw-with <MODEL>")]
        [Description("With --check, which it switches on: when a number is wrong, this picture model draws the prompt again, with its own defaults. The first picture is kept beside the new one as <name>-first-try")]
        public string? RedrawWith { get; init; }

        internal bool Checks => Check || RedrawWith is not null;

        /// <summary>These settings for the model of <c>--redraw-with</c>: what belongs to the picture, not what belongs to the first model.</summary>
        internal Settings ForOtherModel(string modelPath) => new()
        {
            ModelPath = modelPath, Prompt = Prompt, NegativePrompt = NegativePrompt, Width = Width, Height = Height, Seed = Seed, OutputPath = OutputPath,
            Upscaler = Upscaler, UpscaleBlend = UpscaleBlend, Enlarge = Enlarge, Backend = Backend, Device = Device, NGpuLayers = NGpuLayers, Verbose = Verbose,
            CfgScale = -1, Strength = Strength, ControlStrength = ControlStrength, VideoFrames = 1,
        };

        [CommandOption("-v|--verbose")]
        [Description("Show per-step timing and progress")]
        [DefaultValue(false)]
        public bool Verbose { get; init; }

        [CommandOption("-i|--init-image|--init-img")]
        [Description("Path to a picture (PNG or JPEG) to start from, image-to-image (img2img): Stable Diffusion 1.5, SDXL and HunyuanVideo; Wan 2.2 5B makes a clip that begins with it; FLUX.2 Klein, Qwen-Image 2.1, Mage-Flow Edit and MiniMax-H3-Image change the picture as the prompt asks, and take several: repeat the option. The first picture decides the size")]
        public string[]? InitImagePaths { get; init; }

        /// <summary>The first <c>--init-image</c>, or null: what the families that take one picture start from.</summary>
        internal string? InitImagePath => InitImagePaths is [var first, ..] ? first : null;

        [CommandOption("--mask-image|--mask-img|--mask")]
        [Description("Path to a black and white picture (PNG or JPEG) of the size of --init-image: only its white part is drawn anew, the rest stays as it is. Stable Diffusion 1.5 and SDXL. To replace something altogether, add --strength 1")]
        public string? MaskImagePath { get; init; }

        [CommandOption("--strength")]
        [Description("Strength for img2img generation (0.0 to 1.0, default: 0.75). Higher values add more variation from the initial image.")]
        [DefaultValue(0.75f)]
        public float Strength { get; init; } = 0.75f;

        [CommandOption("--second-pass <FACTOR>")]
        [Description("Draw the finished picture again, lightly, this many times larger on each side (above 1, up to 4; 1 = off): repairs small faces. SDXL and Stable Diffusion 1.5. Default: 2 for SDXL pictures from words up to 512x512, which come out at 1024x1024; otherwise off")]
        public float? SecondPassFactor { get; init; }

        [CommandOption("--second-pass-strength")]
        [Description("How much the second pass draws anew (above 0, up to 1; default: 0.25, SDXL Lightning models 0.2). From about 0.5 the scene changes too")]
        public float? SecondPassStrength { get; init; }

        /// <summary>The second pass that was asked for, or null. <see cref="SecondPassForSdxl"/> adds SDXL's default.</summary>
        internal Diffusion.SecondPass? SecondPass =>
            SecondPassFactor is { } factor and not 1f ? new Diffusion.SecondPass(factor, SecondPassStrength ?? Diffusion.SecondPass.DefaultStrength) : null;

        /// <summary>The second pass of an SDXL picture: the one asked for, else the default. A picture to start with, or an upscaler, already says how large the result is.</summary>
        internal Diffusion.SecondPass? SecondPassForSdxl(string modelPath, int width, int height) => SdxlPasses(modelPath, width, height).SecondPass;

        /// <summary>The size the first pass of an SDXL picture is drawn at, and its second pass: as <see cref="SecondPassForSdxl"/>, with full SDXL models' own first-pass size.</summary>
        internal (int Width, int Height, Diffusion.SecondPass? SecondPass) SdxlPasses(string modelPath, int width, int height, bool masked = false)
        {
            // A mask needs the picture at the size that was asked for, so the defaults do not apply to it.
            if (masked || SecondPassFactor is not null || InitImagePath is not null || Upscaler is not null)
            {
                var asked = SecondPass;
                return (width, height, asked is null ? null : asked with { Strength = SecondPassStrength ?? Diffusion.SDXL.SdxlCheckpoint.DefaultsFor(modelPath).SecondPassStrength });
            }
            var (drawWidth, drawHeight, pass) = Diffusion.SDXL.SdxlCheckpoint.DefaultPasses(modelPath, width, height);
            return (drawWidth, drawHeight, pass is null ? null : pass with { Strength = SecondPassStrength ?? Diffusion.SDXL.SdxlCheckpoint.DefaultsFor(modelPath).SecondPassStrength });
        }

        [CommandOption("--sampler")]
        [Description("Diffusion scheduler algorithm: euler (default), euler-a (default for Turbo), ddim, dpm2m, dpm2m-karras, dpm-sde and dpm-sde-karras (two passes a step), lcm")]
        public string? Sampler { get; init; }

        [CommandOption("--control-net|--controlnet")]
        [Description("Path to a ControlNet (.safetensors or .gguf), which makes the picture follow --control-image. Stable Diffusion 1.5 only")]
        public string? ControlNetPath { get; init; }

        [CommandOption("--control-image|--control-img")]
        [Description("Path to the picture (PNG or JPEG) that the ControlNet follows: an edge drawing, a depth map or a pose, as the ControlNet was made for; with --canny, any photo")]
        public string? ControlImagePath { get; init; }

        [CommandOption("--lora <PATH>")]
        [Description("Add-on file (LoRA, .safetensors) for a style, a subject or fewer steps, made for the same model family. Stable Diffusion 1.5, SDXL, Krea-2, MOSS-Image, Ideogram and Qwen-Image 2.1. Its strength may follow after a colon (style.safetensors:0.8). Repeatable")]
        public string[]? Loras { get; init; }

        [CommandOption("--canny")]
        [Description("Make the edge drawing for a Canny ControlNet from --control-image")]
        public bool Canny { get; init; }

        [CommandOption("--control-strength")]
        [Description("ControlNet conditioning scale/strength (default: 1.0)")]
        [DefaultValue(1.0f)]
        public float ControlStrength { get; init; } = 1.0f;

        [CommandOption("--video-frames|--frames")]
        [Description("(Wan) Pictures in the clip: 4 n + 1, such as 49 or 121; Wan 2.2 5B shows 24 a second, the others 16. With more than one, -o clip.mp4 or .gif gives one file, .png a file for each (default: 1)")]
        [DefaultValue(1)]
        public int VideoFrames { get; init; } = 1;

        // ── sd-cli fallback ───────────────────────────────────────────────

        [CommandOption("--use-sdcpp")]
        [Description("Delegate to stable-diffusion.cpp sd-cli instead of native pipeline (for comparison)")]
        [DefaultValue(false)]
        public bool UseSdCpp { get; init; }

        [CommandOption("--sd-cli")]
        [Description("Path to sd-cli executable used when --use-sdcpp is set (overrides STINGRAY_SDCPP env var)")]
        public string? SdCliPath { get; init; }

        [CommandOption("--text-encoder")]
        [Description("Path to the LLM-style text encoder GGUF (FLUX.2: Mistral-Small; also used by sd-cli mode)")]
        public string? TextEncoderPath { get; init; }

        [CommandOption("--flux-tokenizer <PATH>")]
        [Description("FLUX.2 Klein tokenizer directory, when stored separately from the checkpoint")]
        public string? FluxTokenizerPath { get; init; }

        [CommandOption("--turbo")]
        [Description("An add-on that draws in few steps without guidance: FLUX.3 Klein's slow model with Flux-3-Klein-turbo-pdd-4_8-steps-comfy.safetensors (8 or 4 steps), MOSS-Image (8 steps) and Ideogram 4.6 (2, 3 or 4 steps, as the file's name says)")]
        public string? TurboPath { get; init; }
    }
}
