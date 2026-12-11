using System.Runtime.CompilerServices;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Server;

/// <summary>
/// Image generation for <c>POST /v1/images/generations</c>, next to whatever chat model the server runs: the diffusion
/// checkpoint at <see cref="OpenTailStingrayServerOptions.ImageModelPath"/> (<c>STINGRAY_IMAGE_MODEL</c>) is loaded on the
/// first request and kept, and images are made one at a time (each one uses every CPU thread). The same pipeline and
/// defaults as <c>stingray image</c>: SDXL-family checkpoints, distilled ones (turbo/lcm in the file name) at 4 steps with
/// guidance off, the others at 20 steps and guidance 7.5. Other families answer as not supported here yet.
/// </summary>
public sealed class ServerImageGenerator : IDisposable
{
    private readonly string? _modelPath;
    private readonly SemaphoreSlim _gate = new(1, 1);
    // Held as IDisposable, and every SDXL call sits in a NoInlining method: the diffusion assembly then loads only when an
    // image is actually made, so a server (or test host) without an image model never needs it.
    private IDisposable? _pipeline;

    public ServerImageGenerator(string? modelPath) => _modelPath = string.IsNullOrWhiteSpace(modelPath) ? null : modelPath;

    /// <summary>True when an image model is configured.</summary>
    public bool Configured => _modelPath is not null;

    /// <summary>Null when the configured checkpoint is one this server can run; otherwise why not.</summary>
    public string? Unsupported()
    {
        if (_modelPath is null) return "No image model is configured (set STINGRAY_IMAGE_MODEL).";
        if (!File.Exists(_modelPath)) return $"The image model '{_modelPath}' does not exist.";
        return IsSdxlFamily(_modelPath) ? null
            : "The server's image route runs SDXL-family checkpoints so far (SDXL, SDXL-Turbo, RealVisXL and similar); "
              + "other families run with `stingray image`.";
    }

    /// <summary>
    /// One PNG per seed. <paramref name="steps"/> and <paramref name="guidance"/> below zero take the model's defaults.
    /// </summary>
    public async Task<List<byte[]>> GenerateAsync(string prompt, string? negativePrompt, int width, int height, int count,
        int seed, int steps, float guidance, CancellationToken ct)
    {
        if (Unsupported() is { } why) throw new InvalidOperationException(why);
        await _gate.WaitAsync(ct);
        try
        {
            _pipeline ??= LoadSdxl(_modelPath!);
            bool distilled = IsDistilled(_modelPath!);
            int s = steps > 0 ? steps : distilled ? 4 : 20;
            float g = guidance >= 0f ? guidance : distilled ? 0f : 7.5f;
            int baseSeed = seed >= 0 ? seed : Random.Shared.Next(int.MaxValue / 2);
            var images = new List<byte[]>(count);
            for (int i = 0; i < count; i++)
            {
                ct.ThrowIfCancellationRequested();
                string file = Path.Combine(Path.GetTempPath(), $"stingray-image-{Guid.NewGuid():N}.png");
                try
                {
                    var pipeline = _pipeline;
                    int imageSeed = baseSeed + i;
                    await Task.Run(() => GenerateSdxl(pipeline, prompt, negativePrompt, width, height, s, g, imageSeed, file, distilled), ct);
                    images.Add(await File.ReadAllBytesAsync(file, ct));
                }
                finally
                {
                    try { File.Delete(file); } catch (IOException) { } catch (UnauthorizedAccessException) { }
                }
            }
            return images;
        }
        finally
        {
            _gate.Release();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static IDisposable LoadSdxl(string path) => SdxlPipeline.Load(path);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void GenerateSdxl(IDisposable pipeline, string prompt, string? negativePrompt, int width, int height,
        int steps, float guidance, int seed, string file, bool distilled) =>
        ((SdxlPipeline)pipeline).Generate(prompt, negativePrompt, width, height, steps, guidance, seed, outputPath: file,
            timestepSpacing: distilled ? TimestepSpacing.Trailing : TimestepSpacing.Linspace);

    // The CLI's own name heuristics (ImageCommand.IsSdxl / IsDistilled), kept identical so both pick the same defaults.
    internal static bool IsSdxlFamily(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("sdxl") || n.Contains("sd_xl") || n.Contains("sd-xl") || n.Contains("ssd-1b") || n.Contains("ssd1b")
            || n.Contains("segmind") || n.Contains("ponyxl") || n.Contains("animagine") || n.Contains("juggernautxl") || n.Contains("realvisxl");
    }

    internal static bool IsDistilled(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("schnell") || n.Contains("turbo") || n.Contains("lcm");
    }

    public void Dispose()
    {
        _pipeline?.Dispose();
        _gate.Dispose();
    }
}
