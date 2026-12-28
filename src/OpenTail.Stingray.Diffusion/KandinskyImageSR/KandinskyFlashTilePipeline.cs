namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>
/// Runs the Flash prediction on a padded, already resized RGB image. The caller owns
/// resizing, padding, cropping and low-frequency correction.
/// </summary>
internal static class KandinskyFlashTilePipeline
{
    private const int LatentChannels = 16;
    private const int PatchSide = 2;
    private const int VaeStride = 8;

    internal static float[] InferPadded(VaeEncoder encoder, VaeDecoder decoder,
        KandinskyFlashPatchEmbedding embedding, KandinskyFlashTransformer transformer,
        float[] rgb, int height, int width, int vaeTileSide, double vaeOverlap, float timestep, Action<string>? status = null)
    {
        ValidateTimestep(timestep);
        status?.Invoke("Encoding with the FLUX VAE");
        float[] lowQuality = KandinskyFlashVae.Encode(encoder, rgb, height, width, vaeTileSide, vaeOverlap);
        int latentHeight = height / VaeStride, latentWidth = width / VaeStride;
        status?.Invoke("Running the Flash transformer on CPU");
        float[] corrected = PredictLatents(lowQuality, latentHeight, latentWidth, timestep,
            (values, h, w) => embedding.Forward(values, h, w),
            (tokens, h, w, t) => transformer.Forward(tokens, h, w, t,
                (block, total) => status?.Invoke($"Flash transformer block {block}/{total}")));
        status?.Invoke("Decoding with the FLUX VAE");
        return KandinskyFlashVae.Decode(decoder, corrected, latentHeight, latentWidth, vaeTileSide, vaeOverlap);
    }

    /// <summary>
    /// The VAE uses planar latents while Flash uses channel-last patches. Upstream
    /// predicts a flow and subtracts timestep * prediction from the encoded latents.
    /// </summary>
    internal static float[] PredictLatents(float[] lowQuality, int height, int width, float timestep,
        Func<float[], int, int, float[]> embed,
        Func<float[], int, int, float, KandinskyFlashGrid> forward)
    {
        ValidateTimestep(timestep);
        if (height <= 0 || width <= 0 || height % PatchSide != 0 || width % PatchSide != 0)
            throw new ArgumentOutOfRangeException(nameof(height), "Latent dimensions must be positive multiples of two.");
        int plane = checked(height * width);
        int length = checked(LatentChannels * plane);
        if (lowQuality.Length != length)
            throw new ArgumentException("Expected 16 planar latent channels.", nameof(lowQuality));

        var channelLast = new float[length];
        for (int i = 0; i < plane; i++)
        for (int c = 0; c < LatentChannels; c++)
            channelLast[i * LatentChannels + c] = lowQuality[c * plane + i];

        float[] tokens = embed(channelLast, height, width);
        KandinskyFlashGrid prediction = forward(tokens, height / PatchSide, width / PatchSide, timestep * 1000f);
        if (prediction.Duration != 1 || prediction.Height != height || prediction.Width != width ||
            prediction.Channels != LatentChannels || prediction.Values.Length != length)
            throw new InvalidDataException("Kandinsky prediction shape does not match the encoded latents.");

        var corrected = new float[length];
        for (int i = 0; i < plane; i++)
        for (int c = 0; c < LatentChannels; c++)
            corrected[c * plane + i] = lowQuality[c * plane + i] - timestep * prediction.Values[i * LatentChannels + c];
        return corrected;
    }

    private static void ValidateTimestep(float timestep)
    {
        if (!float.IsFinite(timestep) || timestep <= 0 || timestep >= 1)
            throw new ArgumentOutOfRangeException(nameof(timestep), "The flow timestep must lie in (0, 1).");
    }
}
