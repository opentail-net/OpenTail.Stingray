using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>Experimental one-step Flash GGUF image enhancement with the matching FLUX VAE.</summary>
public static class KandinskyFlashPipeline
{
    public const int DefaultFactor = 2;

    public static bool IsFlashGguf(string path) =>
        Path.GetExtension(path).Equals(".gguf", StringComparison.OrdinalIgnoreCase) &&
        Path.GetFileName(path).Contains("kandinsky-imagesr", StringComparison.OrdinalIgnoreCase);

    private static float DefaultTimestep(int factor) => factor switch
    {
        1 => .05f,
        2 => .15f,
        4 => .244f,
        _ => throw new ArgumentOutOfRangeException(nameof(factor), "Kandinsky Flash supports enlargement by 1, 2 or 4.")
    };

    /// <summary>Enhances planar RGB in [0, 1]. The image size is multiplied by <paramref name="factor"/>.</summary>
    public static float[] Enlarge(string modelPath, string vaePath, float[] rgb, int width, int height,
        int factor = DefaultFactor, IComputeBackend? vaeBackend = null, Action<string>? status = null)
    {
        const int vaeTileSide = 1024;
        const double vaeOverlap = .25;
        float timestep = DefaultTimestep(factor);
        var (reference, outputHeight, outputWidth) = KandinskyFlashImagePreparation.Resize(rgb, height, width, factor);
        var (padded, paddedHeight, paddedWidth) = KandinskyFlashImagePreparation.Pad(reference, outputHeight, outputWidth);
        using var reader = new KandinskyFlashBlockGgufReader(modelPath);
        using var vaeWeights = SafetensorsLoader.Open(vaePath);
        using var encoder = new VaeEncoder(vaeWeights, vaeBackend);
        using var decoder = new VaeDecoder(vaeWeights, vaeBackend, ownsLoader: false);
        float[] decoded = KandinskyFlashTilePipeline.InferPadded(encoder, decoder,
            reader.LoadPatchEmbedding(), reader.LoadStreamingTransformer(), padded, paddedHeight, paddedWidth,
            vaeTileSide, vaeOverlap, timestep, status);
        return KandinskyFlashImagePreparation.CropAndCorrect(decoded, paddedHeight, paddedWidth,
            reference, outputHeight, outputWidth);
    }
}
