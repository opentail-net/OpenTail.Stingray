using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Diffusion.SDXL;

/// <summary>How to run a checkpoint when the user gives no steps, guidance or sampler. A guidance of 1 or less runs the network once a step.</summary>
public readonly record struct SdxlDefaults(int Steps, float Guidance, DiffusionSchedulerType Sampler, TimestepSpacing Spacing);

/// <summary>Tells SDXL checkpoints from others, and what each kind of them wants. The command line and the server both ask here.</summary>
public static class SdxlCheckpoint
{
    // SDXL's second text encoder. Stable Diffusion 1.5 has the same names in its network, so those tell nothing.
    private const string SecondTextEncoder = "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight";

    private static readonly string[] Names =
        ["sdxl", "sd_xl", "sd-xl", "ssd-1b", "ssd1b", "segmind", "ponyxl", "animagine", "juggernautxl", "juggernaut-xl", "realvisxl", "dreamshaperxl", "dreamshaper-xl"];

    /// <summary>By the file's name, and for a .safetensors file that is there also by what is in it: many community models do not say SDXL in their names.</summary>
    public static bool IsSdxl(string path) => IsNamedSdxl(path) || HasSecondTextEncoder(path);

    /// <summary>By the name alone, without opening the file.</summary>
    public static bool IsNamedSdxl(string path)
    {
        string name = NameOf(path);
        return Names.Any(n => name.Contains(n, StringComparison.Ordinal));
    }

    public static SdxlDefaults DefaultsFor(string path)
    {
        string name = NameOf(path);
        // Four steps from the last timestep down, no guidance, and the ancestral sampler as in stable-diffusion.cpp: plain Euler leaves hard outlines and a
        // painted look in so few steps (compared on SDXL-Turbo, 2026-12-22).
        if (name.Contains("turbo", StringComparison.Ordinal) || name.Contains("lcm", StringComparison.Ordinal))
            return new(4, 0f, DiffusionSchedulerType.EulerAncestral, TimestepSpacing.Trailing);
        if (name.Contains("lightning", StringComparison.Ordinal))
            return new(5, 1f, DiffusionSchedulerType.EulerAncestral, TimestepSpacing.Trailing);
        return new(20, 7.5f, DiffusionSchedulerType.Euler, TimestepSpacing.Linspace);
    }

    /// <summary>
    /// The second pass of a picture drawn from words when nothing is said about one: twice the size, where that gives at most 1024 x 1024 pixels, the size SDXL was
    /// made for (owner, 2026-12-24). A picture that is larger to begin with is drawn once: its faces have more pixels, and 2048 x 2048 would take minutes.
    /// </summary>
    public static SecondPass? DefaultSecondPass(int width, int height) => 4L * width * height <= 1024L * 1024 ? new SecondPass(2f) : null;

    /// <summary>Whether this is Stability's SDXL-Turbo, which was trained at 512 x 512; the other SDXL checkpoints were trained at 1024 x 1024.</summary>
    public static bool IsSdxlTurbo(string path) => NameOf(path) is var name && (name.Contains("sd_xl_turbo", StringComparison.Ordinal)
        || name.Contains("sdxl-turbo", StringComparison.Ordinal) || name.Contains("sdxl_turbo", StringComparison.Ordinal));

    private static string NameOf(string path) => Path.GetFileNameWithoutExtension(path).ToLowerInvariant();

    private static bool HasSecondTextEncoder(string path)
    {
        if (!path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || !File.Exists(path)) return false;
        try
        {
            using var file = SafetensorsLoader.Open(path);
            return file.Contains(SecondTextEncoder);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidDataException or System.Text.Json.JsonException) { return false; }
    }
}
