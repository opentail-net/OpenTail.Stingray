using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.SeedVr2;

/// <summary>
/// SeedVR2 3B for single pictures: enlarges a picture and makes the details it lacks, in one step, on the processor or with the transformer's blocks and the converter on a graphics
/// device. It takes no prompt.
/// </summary>
public sealed class SeedVr2Pipeline
{
    public const float DefaultFactor = 2f, LargestFactor = 4f;

    /// <summary>The converter halves a picture's sides three times, and a token is 2x2 places.</summary>
    private const int PixelsPerToken = 2 * SeedVr2Converter.PixelsPerPlace;

    /// <summary>The largest picture that comes out, in pixels: 2048x2048, or another shape of that area.</summary>
    private const long LargestArea = 2048 * 2048;

    private const string ConverterFile = "seedvr2_ema_vae_fp16.safetensors";

    private readonly string _transformerPath, _converterPath;
    private readonly IComputeBackend? _device;

    private SeedVr2Pipeline(string transformerPath, string converterPath, IComputeBackend? device) => (_transformerPath, _converterPath, _device) = (transformerPath, converterPath, device);

    /// <summary>SeedVR2's transformer by its file name.</summary>
    public static bool IsSeedVr2File(string path)
    {
        string name = Path.GetFileName(path);
        return name.Contains("seedvr2", StringComparison.OrdinalIgnoreCase) && !name.Contains("vae", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>The converter this model needs, found beside it. A null path is missing.</summary>
    public static (string Needed, string? Path) Converter(string modelPath)
    {
        string beside = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(modelPath)) ?? ".", ConverterFile);
        return (ConverterFile, File.Exists(beside) ? beside : null);
    }

    public static SeedVr2Pipeline Load(string transformerPath, string converterPath, IComputeBackend? device = null)
    {
        foreach (var path in new[] { transformerPath, converterPath })
            if (!File.Exists(path)) throw new FileNotFoundException($"SeedVR2: file not found: {path}", path);
        return new SeedVr2Pipeline(transformerPath, converterPath, device);
    }

    /// <summary>The size a picture comes out at, or why it is refused.</summary>
    public static (int Width, int Height, string? Error) SizeFor(int width, int height, float factor)
    {
        if (!(factor >= 1f && factor <= LargestFactor)) return (0, 0, $"SeedVR2 enlarges by 1 to {LargestFactor:0} (got {factor}). 1 keeps the size and only makes details.");
        int w = (int)MathF.Round(width * factor), h = (int)MathF.Round(height * factor);
        return (w, h, w < 64 || h < 64 ? $"The picture must come out at 64x64 or more (got {w}x{h})."
            : (long)w * h > LargestArea ? $"SeedVR2 makes pictures of up to 2048x2048 or that area here; {width}x{height} times {factor} would be {w}x{h}." : null);
    }

    /// <summary>The wanted factor, or the largest one that a picture of this size can be enlarged by.</summary>
    public static float LargestFactorFor(int width, int height, float wanted)
    {
        float factor = MathF.Min(wanted, MathF.Sqrt(LargestArea / ((float)width * height)));
        while (factor > 1f && SizeFor(width, height, factor).Error is not null) factor -= 0.001f;   // rounding to whole pixels can go over by a little
        return MathF.Max(factor, 1f);
    }

    /// <param name="picture">Red, green, blue in 0..1 [3, height, width].</param>
    /// <returns>[3, height, width] of <see cref="SizeFor"/>, from 0 to 1.</returns>
    public float[] Enlarge(float[] picture, int width, int height, float factor = DefaultFactor, int seed = 42, Action<string>? status = null)
    {
        var (w, h, error) = SizeFor(width, height, factor);
        if (error is not null) throw new ArgumentException(error);
        if (picture.Length != 3 * width * height) throw new ArgumentException($"The picture has {picture.Length} values, expected 3 x {height} x {width}.", nameof(picture));
        var plain = w == width && h == height ? picture : DiffusionOps.UpsampleBicubic(picture, 3, height, width, h, w);

        // Black is added on the right and below until whole tokens fill the picture.
        int columns = (w + PixelsPerToken - 1) / PixelsPerToken * 2, rows = (h + PixelsPerToken - 1) / PixelsPerToken * 2;
        int wide = columns * SeedVr2Converter.PixelsPerPlace, high = rows * SeedVr2Converter.PixelsPerPlace;
        using var ahead = ModelReadAhead.Start((_converterPath, null), (_transformerPath, null));

        status?.Invoke("Preparing the picture");
        float[] given;
        using (var file = SafetensorsLoader.Open(_converterPath))
            given = SeedVr2Converter.Encode(file, Resized(plain, w, h, wide, high), high, wide, _device);

        status?.Invoke("Loading the transformer");
        float[] latent;
        using (var weights = SafetensorsLoader.Open(_transformerPath))
        using (var model = new SeedVr2Model(weights, _device))
        {
            latent = EulerFlowScheduler.SampleNoise(given.Length, seed);
            status?.Invoke(model.RunsOnDevice ? $"Making details on {_device!.Name}" : "Making details on the processor");
            // One step takes all of the noise away.
            System.Numerics.Tensors.TensorPrimitives.Subtract(latent, model.Forward(latent, given, rows, columns, sigma: 1f), latent);
        }

        status?.Invoke("Decoding");
        using (var file = SafetensorsLoader.Open(_converterPath))
            return PictureColours.Match(Resized(SeedVr2Converter.Decode(file, latent, rows, columns, _device), wide, high, w, h), plain, h, w);
    }

    /// <summary>The picture with black added, or pixels taken away, on the right and below.</summary>
    internal static float[] Resized(float[] picture, int width, int height, int newWidth, int newHeight)
    {
        if (width == newWidth && height == newHeight) return picture;
        var result = new float[3 * newWidth * newHeight];
        int columns = Math.Min(width, newWidth), rows = Math.Min(height, newHeight);
        for (int channel = 0; channel < 3; channel++)
            for (int y = 0; y < rows; y++)
                picture.AsSpan((channel * height + y) * width, columns).CopyTo(result.AsSpan((channel * newHeight + y) * newWidth));
        return result;
    }
}
