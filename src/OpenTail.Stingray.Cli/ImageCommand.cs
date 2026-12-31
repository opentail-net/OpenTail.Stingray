using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Cli;

/// <summary>
/// Image generation command. Supports two native pipelines:
///
///   Z-Image-Turbo (auto-detected when model path contains "z_image" or "zimage"):
///     opentail-llm image -m models/z_image_turbo-Q5_K_M.gguf --vae vae/
///                  --qwen-encoder Z-Image-AbliteratedV1.Q5_K_M.gguf
///                  --qwen-tokenizer tokenizer.json -p "a cat" -W 1024 -H 1024 -o out.png
///
///   Recommended models (jayn7/Z-Image-Turbo-GGUF  +  BennyDaBall abliterated encoder):
///     DiT Q5_K_M: z_image_turbo-Q5_K_M.gguf  (5.52 GB, highest quality)
///     DiT Q4_K_M: z_image_turbo-Q4_K_M.gguf  (4.50 GB, good quality, faster)
///     Encoder:    Z-Image-AbliteratedV1.Q5_K_M.gguf  (2.89 GB, uncensored)
///
///   FLUX.1-schnell / FLUX.1-dev:
///     opentail-llm image -m flux1-schnell-q4_k.gguf --vae ae.safetensors
///                  --clip-l clip_l.safetensors --clip-tokenizer tokenizer_clip.json
///                  --t5xxl t5xxl_fp16.safetensors --t5-tokenizer tokenizer_t5.json
///                  -p "a cinematic photograph of a cat" -W 512 -H 512 -o out.png
///
/// Model downloads:
///   Z-Image-Turbo GGUF (Q5_K_M + Q4_K_M): https://huggingface.co/jayn7/Z-Image-Turbo-GGUF
///   Z-Image-Turbo full:                    https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
///   Text encoder (uncensored Q4/Q5):       https://huggingface.co/BennyDaBall/Qwen3-4b-Z-Image-Turbo-AbliteratedV1
///   Qwen3-4B GGUF:                         https://huggingface.co/Qwen/Qwen3-4B-GGUF
///   FLUX.1-schnell GGUF:                   https://huggingface.co/city96/FLUX.1-schnell-gguf
///   VAE + CLIP + T5:                       https://huggingface.co/comfyanonymous/flux_text_encoders
/// </summary>
public sealed partial class ImageCommand : Command<ImageCommand.Settings>
{

    protected override int Execute(Settings settings, CancellationToken cancellation)
    {
        if (settings.UseSdCpp)
            return RunSdCpp(settings);

        return RunNative(settings);
    }

    // ── Native pipeline ───────────────────────────────────────────────────

    private static int RunNative(Settings s)
    {
        var modelPath = ResolveModelPath(s.ModelPath);
        if (modelPath is null)
        {
            AnsiConsole.ErrorLine("[red]Error:[/] No diffusion model found. Use [yellow]-m <path>[/]");
            PrintModelDownloadHint();
            return 1;
        }

        if (string.IsNullOrWhiteSpace(s.Prompt) && !IsSeedVr2(modelPath) && !IsKandinskyFlash(modelPath))
        {
            AnsiConsole.ErrorLine("[red]Error:[/] Prompt required. Use [yellow]-p \"your prompt\"[/]");
            return 1;
        }

        if (!string.IsNullOrWhiteSpace(s.TurboPath) && !IsFlux3(modelPath) && !IsMossImage(modelPath) && !IsIdeogram(modelPath))
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] --turbo is only for FLUX.3 Klein's slow model, MOSS-Image and Ideogram 4.6, not for {Markup.Escape(Path.GetFileName(modelPath))}.");
            return 1;
        }

        int deviceIndex;
        bool deviceNone;
        try { deviceIndex = GpuDevice.Resolve(s.Device, out deviceNone); }
        catch (InvalidOperationException ex)
        {
            return Fail(ex.Message);
        }

        if (!string.IsNullOrWhiteSpace(s.InitImagePath) && !ReadsInitImage(modelPath))
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] --init-image works with Stable Diffusion 1.5, SDXL, FLUX.2 Klein, Qwen-Image 2.1, Mage-Flow Edit, MiniMax-H3-Image, HunyuanVideo, Wan 2.2 5B, and Wan 2.2 A14B I2V, not with {Markup.Escape(Path.GetFileName(modelPath))}.");
            return 1;
        }

        string? problem = s.SecondPass is not null && !DrawsTwice(modelPath) ? $"--second-pass works with Stable Diffusion 1.5 and SDXL, not with {Path.GetFileName(modelPath)}."
            : (s.SecondPass ?? new Diffusion.SecondPass(2f, s.SecondPassStrength ?? Diffusion.SecondPass.DefaultStrength)).Problem;
        if (problem is not null)
        {
            return Fail(problem);
        }

        if (UnusableOptions(s, modelPath) is { } unusable)
        {
            return Fail(unusable);
        }

        int result = DrawWith(s, modelPath, deviceIndex, deviceNone);
        if (result == 0 && s.Checks) result = CheckDrawn(s, modelPath, deviceIndex, deviceNone);
        return result == 0 && s.SeedVr2Path is { } enlarger ? EnlargeDrawn(s, enlarger, deviceIndex, deviceNone) : result;
    }

    /// <summary>Picks the family by the model file's name and draws.</summary>
    private static int DrawWith(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        if (IsSeedVr2(modelPath))
            return RunSeedVr2(s, modelPath, deviceIndex, deviceNone);
        if (IsKandinskyFlash(modelPath))
            return RunKandinskyFlash(s, modelPath, deviceIndex, deviceNone);
        if (IsFlux3(modelPath))
            return RunFlux3(s, modelPath, deviceIndex, deviceNone);
        if (IsFlux2(modelPath))
            return RunFlux2(s, modelPath, deviceIndex, deviceNone);
        if (IsKrea2(modelPath))
            return RunKrea2(s, modelPath, deviceIndex, deviceNone);
        if (IsMageFlow(modelPath))
            return RunMageFlow(s, modelPath, deviceIndex, deviceNone);
        if (IsH3Image(modelPath))
            return RunH3Image(s, modelPath, deviceIndex, deviceNone);
        if (IsMossImage(modelPath))
            return RunMossImage(s, modelPath, deviceIndex, deviceNone);
        if (IsIdeogram(modelPath))
            return RunIdeogram(s, modelPath, deviceIndex, deviceNone);
        if (IsQwenImage21(modelPath))
            return RunQwenImage21(s, modelPath, deviceIndex, deviceNone);
        if (IsQwenImage(modelPath))
            return RunQwenImage(s, modelPath, deviceIndex, deviceNone);
        if (IsZImage(modelPath))
            return RunZImage(s, modelPath, deviceIndex, deviceNone);
        if (IsSd3(modelPath))
            return RunSd3(s, modelPath, deviceIndex, deviceNone);
        if (IsSdxl(modelPath))
            return RunSdxl(s, modelPath, deviceIndex, deviceNone);
        if (IsWan(modelPath))
            return RunWan(s, modelPath, deviceIndex, deviceNone);
        if (IsHunyuanVideo(modelPath))
            return RunHunyuanVideo(s, modelPath, deviceIndex, deviceNone);
        if (IsLtxVideo(modelPath))
            return RunLtxVideo(s, modelPath, deviceIndex, deviceNone);
        // Late, as it may have to open the file: the makers' Radiance is told by its tensors, not by its name.
        if (IsChroma(modelPath))
            return RunChroma(s, modelPath, deviceIndex, deviceNone);
        if (IsStableDiffusion(modelPath))
            return RunStableDiffusion(s, modelPath, deviceIndex, deviceNone);
        return RunFlux(s, modelPath, deviceIndex, deviceNone);
    }

    /// <summary>Whether the family that <see cref="RunNative"/> picks for this file, in the same order, starts from <c>--init-image</c>.</summary>
    internal static bool ReadsInitImage(string modelPath)
    {
        if (IsSeedVr2(modelPath) || IsKandinskyFlash(modelPath)) return true;
        if (IsFlux3(modelPath)) return false;
        if (IsFlux2(modelPath)) return IsKlein(modelPath);
        if (IsMageFlow(modelPath)) return Diffusion.MageFlow.MageFlowPipeline.IsEditFile(modelPath);
        if (IsH3Image(modelPath)) return true;
        if (IsMossImage(modelPath)) return false;
        if (IsIdeogram(modelPath)) return true;
        if (IsQwenImage21(modelPath)) return true;
        if (IsKrea2(modelPath) || IsQwenImage(modelPath) || IsZImage(modelPath) || IsSd3(modelPath)) return false;
        if (IsSdxl(modelPath)) return true;
        if (IsWan(modelPath)) return IsWan5B(modelPath) || IsWanA14BI2V(modelPath);
        if (IsHunyuanVideo(modelPath)) return true;
        return !IsLtxVideo(modelPath) && !IsChroma(modelPath) && IsStableDiffusion(modelPath);
    }

    /// <summary>Whether the family that <see cref="RunNative"/> picks for this file takes <c>--second-pass</c>: those that start from a picture and draw one.</summary>
    internal static bool DrawsTwice(string modelPath) => ReadsInitImage(modelPath) && !IsSeedVr2(modelPath) && !IsKandinskyFlash(modelPath) && !IsFlux2(modelPath) && !IsMageFlow(modelPath) && !IsH3Image(modelPath) && !IsIdeogram(modelPath) && !IsQwenImage21(modelPath) && !IsWan(modelPath) && (IsSdxl(modelPath) || !IsHunyuanVideo(modelPath));

    /// <summary>Whether the family that <see cref="RunNative"/> picks for this file takes several <c>--init-image</c> pictures in one edit.</summary>
    internal static bool TakesSeveralPictures(string modelPath) => ReadsInitImage(modelPath) && (IsFlux2(modelPath) || IsMageFlow(modelPath) || IsH3Image(modelPath) || IsIdeogram(modelPath) || IsQwenImage21(modelPath));

    internal static bool IsWanA14BI2V(string modelPath)
    {
        string name = Path.GetFileName(modelPath);
        return name.Contains("wan", StringComparison.OrdinalIgnoreCase)
            && name.Contains("a14b", StringComparison.OrdinalIgnoreCase)
            && name.Contains("i2v", StringComparison.OrdinalIgnoreCase);
    }

    private static Diffusion.LoraFile[] LorasOf(Settings s) => [.. (s.Loras ?? []).Select(Diffusion.LoraFile.Parse)];

    private static void DescribeLoras(Settings s)
    {
        foreach (var lora in LorasOf(s))
            AnsiConsole.MarkupLine($"[dim]LoRA:[/]     {Markup.Escape(lora.Path)} (strength={lora.Strength:F2})");
    }

    /// <summary>What is wrong with the add-on, mask and ControlNet options for this model, or null. The last two were read and then ignored until 2026-12-24.</summary>
    internal static string? UnusableOptions(Settings s, string modelPath)
    {
        string name = Path.GetFileName(modelPath);
        bool hasWanLora = s.LowNoiseLoras is [_, ..] || s.HighNoiseLoras is [_, ..];
        if (s.HighNoiseModelPath is not null || hasWanLora || s.HighNoiseBoundary != 0.5f)
        {
            if (!IsWan(modelPath)) return "--high-noise-model and the Wan expert options work only with Wan models.";
            if (s.HighNoiseModelPath is { } high && !File.Exists(high)) return $"High-noise Wan model not found: {high}";
            if (s.HighNoiseBoundary != 0.5f && s.HighNoiseModelPath is null) return "--high-noise-boundary needs --high-noise-model.";
            if (hasWanLora && s.HighNoiseModelPath is null) return "Wan expert LoRAs need --high-noise-model so each adapter can be applied to its matching expert.";
            if ((s.LowNoiseLoras is [_, ..]) != (s.HighNoiseLoras is [_, ..])) return "Provide both --low-noise-lora and --high-noise-lora; these adapters are an expert pair.";
            if ((s.LowNoiseLoras?.Length ?? 0) != (s.HighNoiseLoras?.Length ?? 0)) return "Provide the same number of --low-noise-lora and --high-noise-lora values so every adapter has a matching expert pair.";
            foreach (string path in (s.LowNoiseLoras ?? []).Concat(s.HighNoiseLoras ?? []))
                if (!File.Exists(Diffusion.LoraFile.Parse(path).Path)) return $"Wan LoRA not found: {Diffusion.LoraFile.Parse(path).Path}";
        }
        if (IsWanA14BI2V(modelPath) && string.IsNullOrWhiteSpace(s.InitImagePath)) return "Wan A14B I2V needs --init-image <path>.";
        if (s.Enlarge is not null && !IsSeedVr2(modelPath) && !IsKandinskyFlash(modelPath) && s.SeedVr2Path is null) return $"--enlarge works with Kandinsky Flash, SeedVR2 as the model, or SeedVR2 as the --upscaler. {name} alone does not support it.";
        if (UnusableEnlarger(s, modelPath) is { } reason) return reason;
        if (UnusableCheck(s, modelPath) is { } uncheckable) return uncheckable;
        if (s.InitImagePaths is [_, _, ..] && !TakesSeveralPictures(modelPath)) return $"Only FLUX.2 Klein, Qwen-Image 2.1, Mage-Flow Edit and MiniMax-H3-Image take several pictures; {name} starts from one --init-image.";
        if (s.Loras is [_, ..])
        {
            if (IsWan(modelPath)) return "Use the paired --low-noise-lora and --high-noise-lora options for Wan A14B; --lora is not supported for Wan.";
            if (!DrawsTwice(modelPath) && !IsKrea2(modelPath) && !IsMossImage(modelPath) && !IsIdeogram(modelPath) && !IsQwenImage21(modelPath))
                return $"--lora works with Stable Diffusion 1.5, SDXL, Krea-2, MOSS-Image, Ideogram and Qwen-Image 2.1, not with {name}.";
            if (LorasOf(s).FirstOrDefault(l => !File.Exists(l.Path)) is { } missing) return $"LoRA not found: {missing.Path}";
        }
        if (!string.IsNullOrWhiteSpace(s.MaskImagePath))
        {
            if (!DrawsTwice(modelPath)) return $"--mask works with Stable Diffusion 1.5 and SDXL, not with {name}.";
            if (string.IsNullOrWhiteSpace(s.InitImagePath)) return "--mask needs the picture to change: --init-image <path>.";
            if (s.SecondPass is not null) return "--second-pass does not go with --mask: it would draw the kept part again.";
        }
        bool net = !string.IsNullOrWhiteSpace(s.ControlNetPath), hint = !string.IsNullOrWhiteSpace(s.ControlImagePath);
        if (!net && !hint) return s.Canny ? "--canny needs --control-net <path> and --control-image <path>." : null;
        if (!DrawsTwice(modelPath) || IsSdxl(modelPath)) return $"--control-net works with Stable Diffusion 1.5, not with {name}.";
        if (!net || !hint) return "A ControlNet needs both --control-net <path> and --control-image <path>.";
        if (!File.Exists(s.ControlNetPath)) return $"ControlNet not found: {s.ControlNetPath}";
        return s.SecondPass is not null ? "--second-pass does not go with --control-net." : null;
    }

    /// <summary>The size of a run, and of its second pass.</summary>
    private static string DescribeSize(Diffusion.SecondPass? secondPass, int width, int height, bool asked = true)
    {
        if (secondPass is null) return $"{width}×{height}";
        var (w, h) = secondPass.SizeFor(width, height);
        return $"{width}×{height}, then {w}×{h} at strength {secondPass.Strength:F2}{(asked ? "" : " (--second-pass 1 leaves that out)")}";
    }

    private static bool IsKlein(string modelPath) => Path.GetFileName(modelPath).Contains("klein", StringComparison.OrdinalIgnoreCase);

    // ── Helpers ───────────────────────────────────────────────────────────

    /// <summary>
    /// The graphics card a picture runs on, or null for the processor: what <c>--backend</c>, <c>--device</c> or <c>-g 0</c> says, else CUDA,
    /// else Vulkan, else none. An integrated chip shares the processor's memory and can be the slower of the two;
    /// <paramref name="slowOnIntegrated"/> says that it was measured so for this family, and then only an explicit choice uses it.
    /// </summary>
    private static IComputeBackend? PickBackend(Settings s, int deviceIndex, bool deviceNone, bool slowOnIntegrated = false)
    {
        string choice = (s.Backend ?? "auto").ToLowerInvariant();
        if (deviceNone && (choice is "cuda" or "vulkan"))
            AnsiConsole.MarkupLine("[yellow]Note:[/] --device none overrides --backend; running on CPU.");
        if (deviceNone || s.NGpuLayers == 0 || choice == "cpu") return null;
        if (choice == "cuda" || choice != "vulkan" && CudaBackend.IsAvailable()) return CudaBackend.Create();
        try
        {
            var vulkan = new VulkanBackend(deviceIndex);
            if (slowOnIntegrated && vulkan.IsIntegratedGpu && choice != "vulkan" && deviceIndex < 0)
            {
                AnsiConsole.MarkupLine($"[dim]{Markup.Escape(vulkan.Name)} is slower than the processor for this model; --backend vulkan uses it anyway.[/]");
                vulkan.Dispose();
                return null;
            }
            vulkan.PrintDeviceInfo();
            return vulkan;
        }
        // Only the automatic choice falls back to the processor: a device that was asked for reports its error.
        catch when (deviceIndex < 0 && choice != "vulkan") { return null; }
    }

    /// <summary>
    /// For the families that stay on the processor unless a card is asked for with <c>--backend vulkan</c> or <c>--device</c>: FLUX.2 dev and HunyuanVideo
    /// (not measured since the shared speed work). They used to look at <c>--device</c> alone, so <c>--backend vulkan</c> drew on the processor without a word (2026-12-23).
    /// <paramref name="byDefault"/> is for FLUX.2 Klein, FLUX.3 Klein, Krea-2, Qwen-Image (first and 2.1), Wan, and the other families that take the card unasked.
    /// </summary>
    private static VulkanBackend? VulkanIfAsked(Settings s, int deviceIndex, bool deviceNone, bool byDefault = false)
    {
        string choice = (s.Backend ?? "auto").ToLowerInvariant();
        if (choice == "cuda" || deviceNone && choice == "vulkan")
            AnsiConsole.MarkupLine(choice == "cuda" ? "[yellow]Note:[/] This model runs on a graphics card through Vulkan only (--backend vulkan); running on CPU."
                : "[yellow]Note:[/] --device none overrides --backend; running on CPU.");
        bool asked = choice == "vulkan" || deviceIndex >= 0;
        if (deviceNone || s.NGpuLayers == 0 || choice is "cpu" or "cuda" || !asked && !byDefault) return null;
        try
        {
            var vulkan = new VulkanBackend(deviceIndex);
            vulkan.PrintDeviceInfo();
            return vulkan;
        }
        catch when (!asked) { return null; }
    }

    /// <summary>
    /// Reports each denoising step: in the status line, which only a real console shows, and with <c>--verbose</c> as a line of its own, which is all a
    /// program that starts this command can follow (Bullshark's Local Studio reads "step 3/8").
    /// </summary>
    private static Action<int, int> StepReport(StatusContext ctx, Settings s, string? target = null)
    {
        var sw = Stopwatch.StartNew();
        return (step, total) =>
        {
            ctx.Status($"Denoising step {step}/{total}{(target is null ? "" : $" on {Markup.Escape(target)}")}…");
            if (s.Verbose) AnsiConsole.MarkupLine($"[dim]step {step}/{total} at {sw.Elapsed.TotalSeconds:F1}s[/]");
        };
    }

    /// <summary>Draws under the progress display, and says where the picture is and how long it took.</summary>
    private static int Draw(Settings s, Stopwatch sw, string output, Action<Action<int, int>, Action<string>> draw)
    {
        AnsiConsole.Status()
            .Spinner(Spinner.Known.Dots)
            .SpinnerStyle(Style.Parse("blue"))
            .Start("Loading…", ctx => draw(
                (step, total) =>
                {
                    ctx.Status($"Denoising step {step}/{total}…");
                    if (s.Verbose) AnsiConsole.MarkupLine($"[dim]step {step}/{total} at {sw.Elapsed.TotalSeconds:F1}s[/]");
                },
                text =>
                {
                    ctx.Status($"{Markup.Escape(text)}…");
                    if (s.Verbose) AnsiConsole.MarkupLine($"[dim]{Markup.Escape(text)} at {sw.Elapsed.TotalSeconds:F1}s[/]");
                }));
        AnsiConsole.MarkupLine($"[green]✓[/] Image saved: [cyan]{Markup.Escape(Path.GetFullPath(output))}[/] in [yellow]{sw.Elapsed.TotalSeconds:F1}s[/]");
        return 0;
    }

    private static bool RequireFile(string? path, string flag, string example)
    {
        if (!string.IsNullOrWhiteSpace(path) && File.Exists(path)) return true;
        AnsiConsole.ErrorLine($"[red]Error:[/] Missing [yellow]{flag} <path>[/] (e.g. [cyan]{example}[/])");
        return false;
    }

    private static bool RequirePathExists(string? path, string flag, string example)
    {
        if (!string.IsNullOrWhiteSpace(path) && (File.Exists(path) || Directory.Exists(path))) return true;
        AnsiConsole.ErrorLine($"[red]Error:[/] Missing [yellow]{flag} <path>[/] (e.g. [cyan]{example}[/])");
        return false;
    }

    private static string? ResolveModelPath(string? given)
    {
        if (given is not null) return (File.Exists(given) || Directory.Exists(given)) ? given : null;
        foreach (var c in new[] {
            "models/z_image_turbo-Q5_K_M.gguf", "models/z_image_turbo-Q4_K_M.gguf", "models/z_image_turbo-Q8_0.gguf",
            "models/flux1-schnell/flux1-schnell-Q4_K_S.gguf",
            "models/flux1-schnell/flux1-schnell-q4_k.gguf",
            "models/flux1-schnell-q4_k.gguf",   "models/flux1-dev-q4_k.gguf" })
            if (File.Exists(c)) return c;
        return null;
    }

    private static void PrintModelDownloadHint()
    {
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("Z-Image-Turbo GGUF (Q5_K_M + Q4_K_M):");
        AnsiConsole.MarkupLine("  [link]https://huggingface.co/jayn7/Z-Image-Turbo-GGUF[/]");
        AnsiConsole.MarkupLine("  z_image_turbo-Q5_K_M.gguf  (5.52 GB, best quality)");
        AnsiConsole.MarkupLine("  z_image_turbo-Q4_K_M.gguf  (4.50 GB, good quality, faster dequant)");
        AnsiConsole.MarkupLine("Text encoder (uncensored):");
        AnsiConsole.MarkupLine("  [link]https://huggingface.co/BennyDaBall/Qwen3-4b-Z-Image-Turbo-AbliteratedV1[/]");
        AnsiConsole.MarkupLine("  Z-Image-AbliteratedV1.Q5_K_M.gguf or Q4_K_M.gguf");
        AnsiConsole.MarkupLine("FLUX.1-schnell GGUF: [link]https://huggingface.co/city96/FLUX.1-schnell-gguf[/]");
    }



    private static bool IsHunyuanVideo(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("hunyuan") || n.Contains("hyvideo");
    }

    private static bool IsWan(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("wan") || n.Contains("wan2");
    }

    private static bool IsFlux2(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("flux2") || n.Contains("flux.2") || n.Contains("flux-2");
    }

    private static bool IsQwenImage(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return (n.Contains("qwen") && (n.Contains("image") || n.Contains("img"))) ||
               n.Contains("qwen_image") || n.Contains("qwen-image");
    }

    private static bool IsSd3(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("sd3") || n.Contains("sd35") || n.Contains("sd-3") || n.Contains("sd_3") || n.Contains("mmdit");
    }
    internal static bool IsSdxl(string path) => OpenTail.Stingray.Diffusion.SDXL.SdxlCheckpoint.IsSdxl(path);

    private static bool IsLtxVideo(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("ltx") || n.Contains("ltxv");
    }

    private static bool IsStableDiffusion(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        if (n.Contains("v1-5") || n.Contains("sd-v1") || n.Contains("sd15") || n.Contains("stable-diffusion") || 
            n.Contains("v1_5") || n.Contains("v1.5") || n.Contains("sd1.5") || n.Contains("realistic") || 
            n.Contains("dreamshaper") || n.Contains("cyberrealistic") || n.Contains("epicrealism") || 
            n.Contains("deliberate") || n.Contains("revanimated") || n.Contains("chillout") || 
            n.Contains("counterfeit") || n.Contains("meina") || n.Contains("anything") || n.Contains("abyss"))
            return true;

        if (File.Exists(path) && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            try
            {
                using var loader = SafetensorsLoader.Open(path);
                if (loader.Contains("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight") ||
                    loader.Contains("diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight") ||
                    loader.Contains("cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.k_proj.weight"))
                    return true;
            }
            catch { }
        }

        return !IsSdxl(path) && !IsSd3(path) && !IsFlowMatching(path) && !IsZImage(path) && !path.ToLowerInvariant().Contains("wan") && !IsHunyuanVideo(path) && !IsLtxVideo(path);
    }
    private static bool IsZImage(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        if (n.Contains("z_image") || n.Contains("zimage") || n.Contains("z-image")) return true;
        // Also check if it's a directory named "transformer" with z-image sibling vae
        if (Directory.Exists(path))
        {
            string parent = Path.GetDirectoryName(Path.GetFullPath(path)) ?? "";
            string lp     = parent.ToLowerInvariant();
            return lp.Contains("z_image") || lp.Contains("zimage") || lp.Contains("z-image");
        }
        return false;
    }

    private static bool IsDistilled(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("schnell") || n.Contains("turbo") || n.Contains("lcm");
    }

    private static bool IsFlowMatching(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("flux") || n.Contains("z_image") || n.Contains("z-image");
    }

    /// <summary>
    /// The sampler asked for, or <paramref name="byDefault"/> when none is given.
    /// </summary>
    private static DiffusionSchedulerType ParseScheduler(string? sampler, DiffusionSchedulerType byDefault)
    {
        if (string.IsNullOrWhiteSpace(sampler)) return byDefault;
        string s = sampler.Trim().ToLowerInvariant().Replace("_", "").Replace("-", "").Replace("+", "plus");
        return s switch
        {
            "eulera" or "eulerancestral" => DiffusionSchedulerType.EulerAncestral,
            "ddim" => DiffusionSchedulerType.Ddim,
            "dpm2m" or "dpmplusplus2m" or "dpmpp2m" => DiffusionSchedulerType.DpmPlusPlus2M,
            "dpm2mkarras" or "dpmplusplus2mkarras" or "dpmpp2mkarras" or "karras" => DiffusionSchedulerType.DpmPlusPlus2MKarras,
            "dpmsde" or "dpmplusplussde" or "dpmppsde" => DiffusionSchedulerType.DpmPlusPlusSde,
            "dpmsdekarras" or "dpmplusplussdekarras" or "dpmppsdekarras" => DiffusionSchedulerType.DpmPlusPlusSdeKarras,
            "lcm" => DiffusionSchedulerType.Lcm,
            _ => DiffusionSchedulerType.Euler
        };
    }

    /// <summary>
    /// Reads <c>--init-image</c> as planar RGB (0..1); true with a null picture when the option is not given. A picture of another
    /// size than asked for is handled as the server's image edits do (<see cref="Vision.EditPicture"/>): the picture decides,
    /// scaled and trimmed to the model's blocks, and <paramref name="width"/>/<paramref name="height"/> become its size.
    /// False, with the error printed, when the file is missing or unreadable or the picture cannot be fitted.
    /// </summary>
    internal static bool TryLoadInitImage(string? path, ref int width, ref int height, out float[]? planar, bool note = true)
    {
        planar = null;
        if (string.IsNullOrWhiteSpace(path)) return true;
        if (!TryReadPicture(path, out byte[] rgb, out int w, out int h)) return false;

        if (w != width || h != height)
        {
            if (!Vision.EditPicture.TryFit(rgb, w, h, out rgb, out int newWidth, out int newHeight, out string? error))
                return InitImageError($"{error} ({path})");
            if (note && (newWidth != width || newHeight != height))
                AnsiConsole.MarkupLine($"[yellow]Note:[/] the init image is {w}x{h}, so the picture is drawn at {newWidth}x{newHeight}, not {width}x{height}.");
            (width, height) = (newWidth, newHeight);
        }

        planar = Planar(rgb, width * height);
        return true;
    }

    /// <summary>Reads every <c>--init-image</c>: the first as <see cref="TryLoadInitImage"/> does, which decides the size, the others scaled to that size with their proportions kept and trimmed evenly at the edges. Empty when none is given.</summary>
    internal static bool TryLoadPictures(Settings s, ref int width, ref int height, out float[][] pictures)
    {
        pictures = [];
        var paths = s.InitImagePaths;
        if (paths is not [var first, ..]) return true;
        if (!TryLoadInitImage(first, ref width, ref height, out float[]? planar)) return false;
        if (planar is null) return paths.Length == 1 || InitImageError("An empty --init-image cannot come before others: give each --init-image a picture file."); // alone, a blank path is no picture, as before
        var all = new List<float[]> { planar };
        foreach (string path in paths[1..])
        {
            if (!TryReadPicture(path, out byte[] rgb, out int w, out int h)) return false;
            if ((long)w * height != (long)h * width)
                AnsiConsole.MarkupLine($"[yellow]Note:[/] {Markup.Escape(Path.GetFileName(path))} is {w}x{h}: its edges are trimmed to fit {width}x{height}.");
            all.Add(Planar(Vision.EditPicture.Cover(rgb, w, h, width, height), width * height));
        }
        pictures = [.. all];
        return true;
    }

    /// <summary>Reads <c>--mask</c> for a picture that <see cref="TryLoadInitImage"/> fitted to this size: the mask is scaled and trimmed in the same way.</summary>
    internal static bool TryLoadMask(Settings s, int width, int height, out Diffusion.InpaintMask? mask)
    {
        mask = null;
        if (string.IsNullOrWhiteSpace(s.MaskImagePath)) return true;
        int w = s.Width, h = s.Height;
        if (!TryLoadInitImage(s.MaskImagePath, ref w, ref h, out float[]? rgb, note: false)) return false;
        if (w != width || h != height) return InitImageError($"The mask must have the size of the picture it belongs to: {s.MaskImagePath}");
        try { mask = new Diffusion.InpaintMask(rgb!, w, h); }
        catch (ArgumentException ex) { return InitImageError(ex.Message); }
        return true;
    }

    /// <summary>Reads <c>--control-image</c> as planar RGB at the size of the result, or its edges with <c>--canny</c>; true with null when it is not given.</summary>
    internal static bool TryLoadControlImage(Settings s, int width, int height, out float[]? hint)
    {
        hint = null;
        if (string.IsNullOrWhiteSpace(s.ControlImagePath)) return true;
        if (!TryReadPicture(s.ControlImagePath, out byte[] rgb, out int w, out int h)) return false;
        hint = Planar(Vision.EditPicture.Cover(rgb, w, h, width, height), width * height);
        if (s.Canny) hint = Diffusion.ControlNet.CannyEdges.Draw(hint, width, height);
        return true;
    }

    private static bool TryReadPicture(string path, out byte[] rgb, out int width, out int height)
    {
        (rgb, width, height) = ([], 0, 0);
        if (!File.Exists(path)) return InitImageError($"Picture not found: {path}");
        try { rgb = Vision.ImageIO.LoadRgb(path, out width, out height); }
        catch (Exception ex) { return InitImageError($"The picture could not be read: {path} ({ex.Message})"); }
        return true;
    }

    private static float[] Planar(byte[] rgb, int area)
    {
        var planar = new float[3 * area];
        for (int i = 0; i < area; i++)
            for (int c = 0; c < 3; c++) planar[c * area + i] = rgb[i * 3 + c] / 255.0f;
        return planar;
    }

    private static bool InitImageError(string message)
    {
        AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(message)}");
        return false;
    }
}


















