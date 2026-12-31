using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.TextEncoders;
using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    private static int RunHunyuanVideo(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        int steps = s.Steps > 0 ? s.Steps : 20;
        float guidance = s.CfgScale >= 0 ? s.CfgScale : 6.0f;
        int frames = s.VideoFrames > 0 ? s.VideoFrames : 1;
        int width = s.Width, height = s.Height;
        if (!TryLoadInitImage(s.InitImagePath, ref width, ref height, out float[]? initImage)) return 1;

        // Vulkan by default (2026-12-31): one picture at 256 x 256, 4 steps, seed 42: Vulkan 79 s against CPU 132 s on a busy PC, the same picture (mean
        // difference 0.15 of 255). The picture itself is saturated noise on both backends with these settings; that is an open output question, not a backend one.
        IComputeBackend? gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: true);

        AnsiConsole.MarkupLine("[bold]HunyuanVideo Video Diffusion (DiT + Dual Text Conditioning)[/]");
        AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
        AnsiConsole.MarkupLine($"[dim]Size:[/]     {width}×{height} (frames={frames})  steps={steps}  guidance={guidance}  seed={s.Seed}");
        if (initImage is not null)
            AnsiConsole.MarkupLine($"[dim]Init Image:[/] {Markup.Escape(s.InitImagePath!)} (I2V mode)");
        if (s.UpscalerPath is not null)
            AnsiConsole.MarkupLine($"[dim]Upscaler:[/] {Markup.Escape(s.UpscalerPath)}");
        AnsiConsole.MarkupLine($"[dim]Output:[/]   {Markup.Escape(output)}");
        AnsiConsole.WriteLine();

        try
        {
            var sw = Stopwatch.StartNew();
            RRDBNet? upscaler = null;
            if (s.UpscalerPath is not null)
                upscaler = RRDBNet.Load(s.UpscalerPath, gpu);

            using var pipeline = OpenTail.Stingray.Diffusion.HunyuanVideo.HunyuanVideoPipeline.Load(modelPath, s.VaePath, gpu);

            string target = gpu is not null ? gpu.Name : "CPU";
            AnsiConsole.Status()
                .Spinner(Spinner.Known.Dots)
                .SpinnerStyle(Style.Parse("blue"))
                .Start($"Denoising ({steps} steps on {target})…", ctx =>
                {
                    pipeline.Generate(
                        prompt: s.Prompt!,
                        negativePrompt: s.NegativePrompt,
                        width: width,
                        height: height,
                        numFrames: frames,
                        steps: steps,
                        guidance: guidance,
                        flowShift: 7.0f,
                        seed: s.Seed,
                        outputPath: output,
                        progress: StepReport(ctx, s, target),
                        upscaler: upscaler,
                        upscaleBlend: s.UpscaleBlend,
                        initImageRgb: initImage);
                });

            sw.Stop();
            AnsiConsole.MarkupLine($"[green]✓[/] Output saved: [cyan]{Markup.Escape(Path.GetFullPath(output))}[/] in [yellow]{sw.Elapsed.TotalSeconds:F1}s[/]");
            return 0;
        }
        catch (Exception ex)
        {
            return Fail(ex.Message);
        }
        finally
        {
            gpu?.Dispose();
        }
    }

    private static int RunWan(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? (s.VideoFrames > 1 ? "output.mp4" : "output.png");
        int width = s.Width, height = s.Height;
        float[]? start = null;
        if (!string.IsNullOrWhiteSpace(s.InitImagePath))
        {
            if (!TryReadPicture(s.InitImagePath, out byte[] rgb, out int w, out int h)) return 1;
            (width, height) = SizeOfClip(w, h, s.Width, s.Height);
            if ((width, height) != (s.Width, s.Height)) AnsiConsole.MarkupLine($"[yellow]Note:[/] the start picture is {w}x{h}, so the clip has its shape: {width}x{height}, not {s.Width}x{s.Height}.");
            start = Planar(Vision.EditPicture.Cover(rgb, w, h, width, height), width * height);
        }

        // Vulkan by default for the 1.3B only (2026-12-31): one picture at 256 x 256, 20 steps, seed 42: Vulkan 1 min 10 s against CPU 1 min 41 s on a busy PC,
        // the same picture (mean difference 0.28 of 255). Wan 2.2 5B was faster on the processor (43 s against 31 s, same smeared picture on both), and the 14B
        // is not measured, so both stay on the processor by default. The add-on (LoRA) route stays on the processor below.
        bool vulkanByDefault = Path.GetFileName(modelPath).Contains("1.3b", StringComparison.OrdinalIgnoreCase);
        IComputeBackend? gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: vulkanByDefault);
        if (gpu is not null && (s.LowNoiseLoras is [_, ..] || s.HighNoiseLoras is [_, ..]))
        {
            gpu.Dispose();
            return Fail("Wan LoRAs currently run on the processor only; use --backend cpu or --device none.");
        }
        try
        {
            var sw = Stopwatch.StartNew();
            string? modelDir = Path.GetDirectoryName(Path.GetFullPath(modelPath));
            using var pipeline = WanPipeline.Load(modelPath, s.VaePath ?? FindForWan(modelDir, "wan2.2_vae.safetensors", "Wan2.1_VAE.safetensors"), gpu,
                highNoiseModelPath: s.HighNoiseModelPath,
                lowNoiseLoras: ParseWanLoras(s.LowNoiseLoras),
                highNoiseLoras: ParseWanLoras(s.HighNoiseLoras),
                highNoiseBoundary: s.HighNoiseBoundary);
            pipeline.Log = line => AnsiConsole.MarkupLine($"[dim]{Markup.Escape(line)}[/]");
            var defaults = pipeline.Defaults;
            int steps = s.Steps > 0 ? s.Steps : defaults.Steps;
            float guidance = s.CfgScale >= 0 ? s.CfgScale : defaults.Guidance;
            int frames = Math.Max(1, s.VideoFrames), whole = (frames + 1) / 4 * 4 + 1;
            if (frames != whole) AnsiConsole.MarkupLine($"[yellow]Note:[/] a clip has 4 n + 1 pictures, so {whole} instead of {frames}.");

            AnsiConsole.MarkupLine($"[bold]Wan {(pipeline.Is5B ? "2.2 5B" : pipeline.HasHighNoiseTransformer ? "2.2 A14B paired experts" : "2.1 / 2.2")}{(pipeline.FewSteps == WanFewSteps.None ? "" : ", " + pipeline.FewSteps)}[/]");
            AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
            if (s.HighNoiseModelPath is not null)
                AnsiConsole.MarkupLine($"[dim]High-noise expert:[/] {Markup.Escape(s.HighNoiseModelPath)} (boundary={s.HighNoiseBoundary:0.###})");
            AnsiConsole.MarkupLine($"[dim]Size:[/]     {width}×{height}, {whole} pictures ({(whole - 1f) / pipeline.PicturesPerSecond:0.#} s)  steps={steps}  guidance={guidance}  seed={s.Seed}");
            if (start is not null) AnsiConsole.MarkupLine($"[dim]Starts from:[/] {Markup.Escape(s.InitImagePath!)}");

            // The Wan 2.2 folder's own file (Hugging Face names, which the encoder maps; 2026-12-31) is found beside the model as well.
            string? encoderPath = s.Umt5EncoderPath ?? FindForWan(modelDir, "models_t5_umt5-xxl-enc-bf16.safetensors", "umt5-xxl-bf16-renamed.safetensors");
            string? tokenizerPath = s.Umt5TokenizerPath ?? FindForWan(modelDir, "umt5-tokenizer.json");
            if (encoderPath is null || tokenizerPath is null)
                return Fail("Wan needs its text encoder: --umt5-encoder models_t5_umt5-xxl-enc-bf16.safetensors and --umt5-tokenizer umt5-tokenizer.json, or both beside the model.");
            AnsiConsole.MarkupLine($"[dim]Text:[/]     {Markup.Escape(encoderPath)}");
            AnsiConsole.WriteLine();
            var (text, negative) = EncodeForWan(encoderPath, tokenizerPath, s.Prompt!, guidance > 1f ? s.NegativePrompt ?? "" : null, gpu);
            AnsiConsole.MarkupLine($"[dim]Prompt read: {sw.Elapsed.TotalSeconds:F1} s[/]");

            var upscaler = s.UpscalerPath is null ? null : RRDBNet.Load(s.UpscalerPath, gpu);
            string target = gpu is not null ? gpu.Name : "CPU";
            AnsiConsole.Status()
                .Spinner(Spinner.Known.Dots)
                .SpinnerStyle(Style.Parse("blue"))
                .Start($"Denoising ({steps} steps on {target})…", ctx => pipeline.Generate(
                    s.Prompt!, width: width, height: height, numFrames: whole, steps: steps, guidance: guidance, flowShift: defaults.Shift, seed: s.Seed, outputPath: output,
                    progress: StepReport(ctx, s, target), upscaler: upscaler, upscaleBlend: s.UpscaleBlend, textContext: text, negativeTextContext: negative, initImageRgb: start));

            bool oneFile = whole == 1 || output.EndsWith(".mp4", StringComparison.OrdinalIgnoreCase) || output.EndsWith(".gif", StringComparison.OrdinalIgnoreCase);
            AnsiConsole.MarkupLine($"[green]✓[/] Output saved: [cyan]{Markup.Escape(Path.GetFullPath(output))}[/]{(oneFile ? "" : $" as {whole} numbered pictures")} in [yellow]{sw.Elapsed.TotalSeconds:F1}s[/]");
            return 0;
        }
        catch (Exception ex)
        {
            return Fail(ex.Message);
        }
        finally
        {
            gpu?.Dispose();
        }
    }

    private static Diffusion.LoraFile[]? ParseWanLoras(string[]? values) => values is [_, ..]
        ? [.. values.Select(Diffusion.LoraFile.Parse)]
        : null;

    /// <summary>Told by the makers' name for it, TI2V, or by its size. The file itself decides once it is open.</summary>
    internal static bool IsWan5B(string modelPath)
    {
        string name = Path.GetFileName(modelPath);
        return name.Contains("ti2v", StringComparison.OrdinalIgnoreCase) || name.Contains("5b", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>A clip's size: as many points as asked for in the start picture's shape, both sides divisible by 32.</summary>
    internal static (int Width, int Height) SizeOfClip(int pictureWidth, int pictureHeight, int width, int height)
    {
        double shape = (double)pictureWidth / pictureHeight, points = (double)width * height;
        static int Whole(double side) => Math.Max(32, (int)Math.Round(side / 32) * 32);
        return (Whole(Math.Sqrt(points * shape)), Whole(Math.Sqrt(points / shape)));
    }

    /// <summary>The text encoder's rows for the prompt and, where there is guidance, for the negative one. It reads the words alone; the rows after them are zeros, as the makers and the reference have it.</summary>
    private static (float[] Text, float[]? Negative) EncodeForWan(string encoderPath, string tokenizerPath, string prompt, string? negativePrompt, IComputeBackend? gpu)
    {
        var tokenizer = T5Tokenizer.FromFile(tokenizerPath, maxLen: WanPipeline.TextRows);
        using var encoder = new UMT5Encoder(encoderPath);
        static float[] Pad(float[] rows)
        {
            Array.Resize(ref rows, WanPipeline.TextRows * WanModel.TextDim);
            return rows;
        }
        int[] words = tokenizer.Tokenize(prompt);
        if (negativePrompt is null) return (Pad(gpu is IVisionOpsBackend one ? encoder.EncodeGpu(words, one) : encoder.Encode(words)), null);
        int[] others = tokenizer.Tokenize(negativePrompt);
        if (gpu is not IVisionOpsBackend device) return (Pad(encoder.Encode(words)), Pad(encoder.Encode(others)));
        var (text, negative) = encoder.EncodePairGpu(words, others, device); // one pass over the layers for both
        return (Pad(text), Pad(negative));
    }

    /// <summary>A file of Wan's: beside the model, in a folder wan2.1 there, or in one of the usual model folders.</summary>
    private static string? FindForWan(string? modelDir, params string[] names)
    {
        string dir = modelDir ?? ".";
        string[] folders = [dir, Path.Combine(dir, "wan2.1"), "models/wan2.1", Path.Combine(dir, "..", "..", "diffusion", "wan2.1")];
        return folders.SelectMany(folder => names.Select(name => Path.Combine(folder, name))).FirstOrDefault(File.Exists);
    }

    private static int RunLtxVideo(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "ltx_video_output.png";
        int width = s.Width > 0 ? s.Width : 768;
        int height = s.Height > 0 ? s.Height : 512;
        int steps = s.Steps > 0 ? s.Steps : 25;
        float cfgScale = s.CfgScale >= 0 ? s.CfgScale : 3.0f;
        int videoFrames = s.VideoFrames > 0 ? s.VideoFrames : 25;

        AnsiConsole.MarkupLine("[bold]LTX-Video[/] (Lightricks Video DiT)");
        AnsiConsole.MarkupLine($"[dim]Model:[/]   {Markup.Escape(modelPath)}");
        AnsiConsole.MarkupLine($"[dim]Prompt:[/]  \"{Markup.Escape(s.Prompt!)}\"");
        AnsiConsole.MarkupLine($"[dim]Size:[/]    {width}x{height}, {videoFrames} frames, {steps} steps, CFG {cfgScale:F1}");

        // Auto-detect a `<models>/ltx-t5/text_encoder` + `tokenizer/tokenizer.json` pair sitting
        // alongside the model directory (this project's own local download convention -- see
        // docs/done/055-ltx-video-implementation-plan.md step 6) for real T5-v1.1-XXL text conditioning;
        // falls back to placeholder conditioning if absent.
        string? modelsDir = Path.GetDirectoryName(Path.GetFullPath(modelPath));
        string? textEncoderDir = modelsDir is null ? null : Path.Combine(modelsDir, "ltx-t5", "text_encoder");
        string? tokenizerJsonPath = modelsDir is null ? null : Path.Combine(modelsDir, "ltx-t5", "tokenizer", "tokenizer.json");
        if (textEncoderDir is not null && !Directory.Exists(textEncoderDir)) textEncoderDir = null;
        if (tokenizerJsonPath is not null && !File.Exists(tokenizerJsonPath)) tokenizerJsonPath = null;

        var sw = System.Diagnostics.Stopwatch.StartNew();
        // Vulkan by default (2026-12-31). This route used to pass no backend at all, so --backend vulkan was ignored and the picture always ran on the processor.
        using var gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: true);
        AnsiConsole.MarkupLine($"[dim]Compute:[/] {Markup.Escape(gpu?.Name ?? "CPU")}");
        using var pipeline = OpenTail.Stingray.Diffusion.LTXVideo.LtxVideoPipeline.Load(
            modelPath, backend: gpu, textEncoderDir: textEncoderDir, tokenizerJsonPath: tokenizerJsonPath);

        var req = new OpenTail.Stingray.Diffusion.ImageGenerationRequest
        {
            Prompt = s.Prompt!,
            Width = width,
            Height = height,
            Steps = steps,
            Guidance = cfgScale,
            Seed = s.Seed,
            OutputPath = output
        };

        pipeline.Generate(req);
        sw.Stop();

        AnsiConsole.MarkupLine($"[green]✓[/] Primary frame saved: [cyan]{Markup.Escape(Path.GetFullPath(output))}[/] in [yellow]{sw.Elapsed.TotalSeconds:F1}s[/]");
        return 0;
    }
}
