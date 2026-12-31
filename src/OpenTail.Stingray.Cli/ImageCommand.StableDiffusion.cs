using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.StableDiffusion;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Diffusion.SD3;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    private static int RunStableDiffusion(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        int steps = s.Steps > 0 ? s.Steps : 20;
        float guidance = s.CfgScale >= 0f ? s.CfgScale : StableDiffusionPipeline.DefaultGuidance;

        int width = s.Width, height = s.Height;
        if (!TryLoadInitImage(s.InitImagePath, ref width, ref height, out float[]? initImage)) return 1;
        if (!TryLoadMask(s, width, height, out var mask) || !TryLoadControlImage(s, width, height, out float[]? controlImage)) return 1;

        IComputeBackend? gpu = PickBackend(s, deviceIndex, deviceNone);
        AnsiConsole.MarkupLine($"[dim]Compute:[/]  [green]{(gpu is null ? "CPU SIMD" : Markup.Escape(gpu.Name))}[/]");

        var schedulerType = ParseScheduler(s.Sampler, IsDistilled(modelPath) ? DiffusionSchedulerType.EulerAncestral : DiffusionSchedulerType.Euler);
        // SD-Turbo's own scheduler_config.json sets timestep_spacing="trailing" too (same real
        // diffusers config as SDXL-Turbo) -- reuse the existing turbo/schnell/lcm heuristic.
        var timestepSpacing = IsDistilled(modelPath) || schedulerType == DiffusionSchedulerType.Lcm ? TimestepSpacing.Trailing : TimestepSpacing.Linspace;

        AnsiConsole.MarkupLine("[bold]Stable Diffusion 1.5[/]");
        AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
        AnsiConsole.MarkupLine($"[dim]Size:[/]     {DescribeSize(s.SecondPass, width, height)}  steps={steps}  guidance={guidance}  seed={s.Seed}  sampler={schedulerType}");
        if (initImage is not null)
            AnsiConsole.MarkupLine($"[dim]Init Image:[/] {Markup.Escape(s.InitImagePath!)} (strength={s.Strength:F2}){(mask is null ? "" : ", only the white part of " + Markup.Escape(s.MaskImagePath!))}");
        DescribeLoras(s);
        if (controlImage is not null)
            AnsiConsole.MarkupLine($"[dim]Follows:[/]  {(s.Canny ? "the edges of " : "")}{Markup.Escape(s.ControlImagePath!)} (ControlNet, strength={s.ControlStrength:F2})");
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

            using var pipeline = StableDiffusionPipeline.Load(modelPath, s.ClipTokenizerPath, gpu, s.VaePath, LorasOf(s));
            using var controlNet = controlImage is null ? null : Diffusion.ControlNet.ControlNetModel.Load(s.ControlNetPath!, gpu);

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
                        steps: steps,
                        guidance: guidance,
                        seed: s.Seed,
                        schedulerType: schedulerType,
                        outputPath: output,
                        progress: StepReport(ctx, s, target),
                        upscaler: upscaler,
                        upscaleBlend: s.UpscaleBlend,
                        initImageRgb: initImage,
                        strength: s.Strength,
                        controlNet: controlNet,
                        controlHintRgb: controlImage,
                        controlStrength: s.ControlStrength,
                        timestepSpacing: timestepSpacing,
                        secondPass: s.SecondPass,
                        mask: mask);
                });

            sw.Stop();
            AnsiConsole.MarkupLine($"[green]✓[/] Image saved: [cyan]{Markup.Escape(Path.GetFullPath(output))}[/] in [yellow]{sw.Elapsed.TotalSeconds:F1}s[/]");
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

    private static int RunSd3(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        int steps = s.Steps > 0 ? s.Steps : 20;
        float guidance = s.CfgScale >= 0f ? s.CfgScale : 4.5f;

        IComputeBackend? gpu = PickBackend(s, deviceIndex, deviceNone);

        int width = s.Width > 0 ? s.Width : 1024;
        int height = s.Height > 0 ? s.Height : 1024;

        AnsiConsole.MarkupLine("[bold]Stable Diffusion 3 / 3.5 (MMDiT)[/]");
        AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
        AnsiConsole.MarkupLine($"[dim]Size:[/]     {width}×{height}  steps={steps}  guidance={guidance}  seed={s.Seed}");
        if (gpu is not null)
            AnsiConsole.MarkupLine($"[dim]Compute:[/]  [green]{Markup.Escape(gpu.Name)}[/]");
        else
            AnsiConsole.MarkupLine("[dim]Compute:[/]  [yellow]CPU SIMD[/]");
        if (!File.Exists(s.T5XXLPath) || !File.Exists(s.T5TokenizerPath))
            AnsiConsole.MarkupLine("[yellow]Note:[/] drawing without the T5 prompt reader; --t5xxl and --t5-tokenizer add it.");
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

            // Real bug found and fixed 2026-09-21 (SD3.5 composition-bug investigation): this call
            // never passed --t5xxl/--t5-tokenizer even though both flags exist (wired for FLUX
            // only) -- every SD3/3.5 `stingray image` invocation silently ran with T5 conditioning
            // entirely zero-filled, a real and severe conditioning gap distinct from any of this
            // investigation's other findings. Threaded through to match Sd3BaselineTests' own
            // already-correct xunit-test wiring.
            using var pipeline = s.ClipGPath is not null && s.ClipLPath is not null && s.VaePath is not null
                ? Sd3Pipeline.LoadSeparate(s.ClipLPath, s.ClipGPath, modelPath, s.VaePath, s.ClipTokenizerPath, gpu,
                    t5EncoderPath: s.T5XXLPath, t5TokenizerPath: s.T5TokenizerPath)
                : Sd3Pipeline.Load(modelPath, s.ClipTokenizerPath, gpu);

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
                        steps: steps,
                        guidance: guidance,
                        seed: s.Seed,
                        outputPath: output,
                        progress: StepReport(ctx, s, target),
                        upscaler: upscaler,
                        upscaleBlend: s.UpscaleBlend);
                });

            sw.Stop();
            AnsiConsole.MarkupLine($"[green]✓[/] Image saved: [cyan]{Markup.Escape(Path.GetFullPath(output))}[/] in [yellow]{sw.Elapsed.TotalSeconds:F1}s[/]");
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

    private static int RunSdxl(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        var defaults = SdxlCheckpoint.DefaultsFor(modelPath);
        int steps = s.Steps > 0 ? s.Steps : defaults.Steps;
        float guidance = s.CfgScale >= 0f ? s.CfgScale : defaults.Guidance;
        var schedulerType = ParseScheduler(s.Sampler, defaults.Sampler);

        int width = s.Width > 0 ? s.Width : 1024;
        int height = s.Height > 0 ? s.Height : 1024;
        if (s.ClipSkip < 1 || s.ClipSkip > 11)
            return Fail("--clip-skip must be from 1 to 11 for SDXL.");
        if (!TryLoadInitImage(s.InitImagePath, ref width, ref height, out float[]? initImage) || !TryLoadMask(s, width, height, out var mask)) return 1;
        var (drawWidth, drawHeight, secondPass) = s.SdxlPasses(modelPath, width, height, masked: mask is not null);

        IComputeBackend? gpu = PickBackend(s, deviceIndex, deviceNone);

        AnsiConsole.MarkupLine("[bold]Stable Diffusion XL (SDXL)[/]");
        AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
        AnsiConsole.MarkupLine($"[dim]Size:[/]     {DescribeSize(secondPass, drawWidth, drawHeight, asked: s.SecondPassFactor is not null)}  steps={steps}  guidance={guidance}  seed={s.Seed}  sampler={schedulerType}");
        if (gpu is not null)
            AnsiConsole.MarkupLine($"[dim]Compute:[/]  [green]{Markup.Escape(gpu.Name)}[/]");
        else
            AnsiConsole.MarkupLine("[dim]Compute:[/]  [yellow]CPU SIMD[/]");
        if (s.UpscalerPath is not null)
            AnsiConsole.MarkupLine($"[dim]Upscaler:[/] {Markup.Escape(s.UpscalerPath)}");
        DescribeLoras(s);
        AnsiConsole.MarkupLine($"[dim]Output:[/]   {Markup.Escape(output)}");
        AnsiConsole.WriteLine();

        try
        {
            var sw = Stopwatch.StartNew();
            RRDBNet? upscaler = null;
            if (s.UpscalerPath is not null)
                upscaler = RRDBNet.Load(s.UpscalerPath, gpu);

            using var pipeline = SdxlPipeline.Load(modelPath, s.ClipTokenizerPath, gpu, LorasOf(s));

            string target = gpu is not null ? gpu.Name : "CPU";
            if (gpu is VulkanBackend) VulkanBackend.ResetGpuProfile();
            AnsiConsole.Status()
                .Spinner(Spinner.Known.Dots)
                .SpinnerStyle(Style.Parse("blue"))
                .Start($"Denoising ({steps} steps on {target})…", ctx =>
                {
                    pipeline.Generate(
                        prompt: s.Prompt!,
                        negativePrompt: s.NegativePrompt,
                        width: drawWidth,
                        height: drawHeight,
                        steps: steps,
                        guidance: guidance,
                        seed: s.Seed,
                        schedulerType: schedulerType,
                        outputPath: output,
                        progress: (step, total) => ctx.Status($"Denoising step {step}/{total} on {target}…"),
                        upscaler: upscaler,
                        upscaleBlend: s.UpscaleBlend,
                        initImageRgb: initImage,
                        strength: s.Strength,
                        timestepSpacing: schedulerType == DiffusionSchedulerType.Lcm ? TimestepSpacing.Trailing : defaults.Spacing,
                        log: s.Verbose ? msg => AnsiConsole.MarkupLine($"[dim]{Markup.Escape(msg)}[/]") : null,
                        secondPass: secondPass,
                        mask: mask,
                        clipSkip: s.ClipSkip,
                        stepsOffset: defaults.StepsOffset);
                });
            if (gpu is VulkanBackend)
            {
                VulkanBackend.PrintGpuProfile("SDXL full run");
                VulkanBackend.PrintGpuMemoryProfile("SDXL full run");
            }
            SafetensorsLoader.PrintWeightReadProfile("SDXL full run");

            sw.Stop();
            AnsiConsole.MarkupLine($"[green]✓[/] Image saved: [cyan]{Markup.Escape(Path.GetFullPath(output))}[/] in [yellow]{sw.Elapsed.TotalSeconds:F1}s[/]");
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
}
