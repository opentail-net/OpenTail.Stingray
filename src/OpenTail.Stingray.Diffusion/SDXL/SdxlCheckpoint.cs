using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Diffusion.SDXL;

/// <summary>
/// How to run a checkpoint when the user gives no steps, guidance or sampler. A guidance of 1 or less runs the network once a step.
/// <paramref name="SecondPassStrength"/> is how much a second pass draws anew.
/// </summary>
public readonly record struct SdxlDefaults(int Steps, float Guidance, DiffusionSchedulerType Sampler, TimestepSpacing Spacing,
    float SecondPassStrength = SecondPass.DefaultStrength, int StepsOffset = 0);

/// <summary>Tells SDXL checkpoints from others, and what each kind of them wants. The command line and the server both ask here.</summary>
public static class SdxlCheckpoint
{
    // SDXL's second text encoder. Stable Diffusion 1.5 has the same names in its network, so those tell nothing.
    private const string SecondTextEncoder = "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight";

    private static readonly string[] Names =
        ["sdxl", "sd_xl", "sd-xl", "ssd-1b", "ssd1b", "segmind", "ponyxl", "ponydiffusionv6xl", "animagine", "juggernautxl", "juggernaut-xl", "realvisxl", "dreamshaperxl", "dreamshaper-xl", "noobai-xl"];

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
        // NoobAI XL 1.1's pinned scheduler config uses leading spacing and offset 1.
        if (name.Contains("noobai-xl-v1.1", StringComparison.Ordinal))
            return new(25, 5.5f, DiffusionSchedulerType.EulerAncestral, TimestepSpacing.Leading, StepsOffset: 1);
        // Four steps from the last timestep down, no guidance, and the ancestral sampler as in stable-diffusion.cpp: plain Euler leaves hard outlines and a
        // painted look in so few steps (compared on SDXL-Turbo, 2026-12-22).
        if (name.Contains("turbo", StringComparison.Ordinal) || name.Contains("lcm", StringComparison.Ordinal))
            return new(4, 0f, DiffusionSchedulerType.EulerAncestral, TimestepSpacing.Trailing);
        // Guidance 2, as their makers say: at 1 the pictures are soft and hazy. A fifth of five steps is one step, half the time of the two that a quarter takes, and
        // as good by eye; the makers' DPM++ SDE takes longer and is no better (DreamShaper, Juggernaut and RealVisXL on four prompts, 2026-12-24).
        if (IsLightning(name))
            return new(5, 2f, DiffusionSchedulerType.EulerAncestral, TimestepSpacing.Trailing, SecondPassStrength: 0.2f);
        return new(20, SdxlPipeline.DefaultGuidance, DiffusionSchedulerType.Euler, TimestepSpacing.Linspace);
    }

    /// <summary>
    /// The second pass of a picture drawn from words when nothing is said about one: twice the size, where that gives at most 1024 x 1024 pixels, the size SDXL was
    /// made for (owner, 2026-12-24). A picture that is larger to begin with is drawn once: its faces have more pixels, and 2048 x 2048 would take minutes.
    /// </summary>
    public static SecondPass? DefaultSecondPass(string path, int width, int height) =>
        4L * width * height <= 1024L * 1024 ? new SecondPass(2f, DefaultsFor(path).SecondPassStrength) : null;

    /// <summary>
    /// Whether 1024 x 1024 comes out sooner, and no worse, from 512 x 512 and a second pass than at once: Stability's SDXL-Turbo, which was trained at 512 x 512, and the
    /// Lightning models, which hold their composition there.
    /// </summary>
    public static bool PrefersTwoPasses(string path) => NameOf(path) is var name && (IsLightning(name) || name.Contains("sd_xl_turbo", StringComparison.Ordinal)
        || name.Contains("sdxl-turbo", StringComparison.Ordinal) || name.Contains("sdxl_turbo", StringComparison.Ordinal));

    private static bool IsLightning(string name) => name.Contains("lightning", StringComparison.Ordinal);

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
