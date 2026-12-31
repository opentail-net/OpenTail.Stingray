using System.Text.Json;
using System.Text.Json.Serialization;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Cli;

public sealed record StudioRequest(string Prompt, int Width, int Height, int Steps, int Seed, string Output, string? InitImage);
public sealed record StudioReply(string State, string? Detail = null, int Step = 0, int Total = 0);

[JsonSerializable(typeof(StudioRequest))]
[JsonSerializable(typeof(StudioReply))]
internal partial class StudioJson : JsonSerializerContext;

/// <summary>One process owns one image pipeline. Standard output is reserved for protocol messages.</summary>
public sealed class StudioWorkerCommand : Command<StudioWorkerCommand.Settings>
{
    public sealed class Settings : CommandSettings
    {
        [CommandOption("--family <FAMILY>")]
        [Description("Image pipeline for the local Studio worker: sdxl or flux2.")]
        public string Family { get; init; } = "";
        [CommandOption("--model <PATH>")]
        [Description("Checkpoint loaded by the worker.")]
        public string Model { get; init; } = "";
        [CommandOption("--text-encoder <PATH>")]
        [Description("FLUX.2 Klein text encoder file or directory.")]
        public string? TextEncoder { get; init; }
        [CommandOption("--tokenizer <PATH>")]
        [Description("Tokenizer file for SDXL or directory for FLUX.2 Klein.")]
        public string? Tokenizer { get; init; }
        [CommandOption("--vae <PATH>")]
        [Description("FLUX.2 Klein VAE checkpoint.")]
        public string? Vae { get; init; }
        [CommandOption("--backend <BACKEND>")]
        [Description("Compute backend for the local worker: auto, vulkan or cpu.")]
        public string Backend { get; init; } = "auto";
    }

    protected override int Execute(Settings settings, CancellationToken cancellation)
    {
        var protocol = Console.Out;
        Console.SetOut(Console.Error);
        void Reply(StudioReply reply)
        {
            protocol.WriteLine(JsonSerializer.Serialize(reply, StudioJson.Default.StudioReply));
            protocol.Flush();
        }
        try
        {
            if (settings.Family is not ("sdxl" or "flux2") || settings.Backend is not ("auto" or "cpu" or "vulkan"))
                throw new ArgumentException("Choose sdxl or flux2 and a valid backend.");
            using VulkanBackend? gpu = OpenBackend(settings);
            using IDisposable pipeline = settings.Family == "sdxl"
                ? SdxlPipeline.Load(settings.Model, settings.Tokenizer, gpu)
                : Flux2Pipeline.LoadKlein(settings.Model, settings.TextEncoder ?? throw new ArgumentException("Text encoder required."),
                    settings.Tokenizer ?? "", settings.Vae ?? throw new ArgumentException("VAE required."), gpu);
            Reply(new("ready"));
            while (!cancellation.IsCancellationRequested && Console.ReadLine() is { } line)
            {
                if (line == "quit") break;
                try
                {
                    var request = JsonSerializer.Deserialize(line, StudioJson.Default.StudioRequest) ?? throw new ArgumentException("Empty request.");
                    if (string.IsNullOrWhiteSpace(request.Prompt) || request.Width is < 256 or > 1536 || request.Height is < 256 or > 1536 ||
                        request.Width % 16 != 0 || request.Height % 16 != 0 || request.Steps is < 1 or > 100 || request.Seed < 0)
                        throw new ArgumentException("Invalid generation parameters.");
                    int width = request.Width, height = request.Height;
                    if (!ImageCommand.TryLoadInitImage(request.InitImage, ref width, ref height, out var image))
                        throw new ArgumentException("Cannot read the input image.");
                    void Progress(int step, int total) => Reply(new("progress", Step: step, Total: total));
                    if (pipeline is SdxlPipeline sdxl)
                    {
                        var defaults = SdxlCheckpoint.DefaultsFor(settings.Model);
                        (int Width, int Height, OpenTail.Stingray.Diffusion.SecondPass? SecondPass) passes = image is null
                            ? SdxlCheckpoint.DefaultPasses(settings.Model, width, height) : (width, height, null);
                        sdxl.Generate(request.Prompt, width: passes.Width, height: passes.Height, steps: request.Steps, guidance: defaults.Guidance,
                            seed: request.Seed, schedulerType: defaults.Sampler, outputPath: request.Output, progress: Progress,
                            initImageRgb: image, timestepSpacing: defaults.Spacing, stepsOffset: defaults.StepsOffset,
                            secondPass: passes.SecondPass);
                    }
                    else ((Flux2Pipeline)pipeline).Generate(new Flux2GenerationRequest
                    {
                        Prompt = request.Prompt, Width = width, Height = height, Steps = request.Steps, Guidance = 1,
                        Seed = request.Seed, OutputPath = request.Output, Progress = Progress,
                        ReferenceImagesRgb = image is null ? null : [image],
                    });
                    Reply(new("done"));
                }
                catch (Exception ex) { Reply(new("error", ex.Message)); }
            }
            return 0;
        }
        catch (Exception ex) { Reply(new("error", ex.Message)); return 1; }
    }

    private static VulkanBackend? OpenBackend(Settings settings)
    {
        if (settings.Backend == "cpu") return null;
        try
        {
            var gpu = new VulkanBackend();
            if (settings.Backend != "auto" || (ulong)new FileInfo(settings.Model).Length + 2_000_000_000 <= gpu.VramBytes) return gpu;
            gpu.Dispose();
            return null;
        }
        catch when (settings.Backend == "auto") { return null; }
    }
}
