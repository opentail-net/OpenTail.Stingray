namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>Spatial preparation around the Flash padded-image pass, following upstream run_flash.</summary>
internal static class KandinskyFlashImagePreparation
{
    private const int MinimumSide = 496;
    private const int Alignment = 16;
    private const int Channels = 3;

    /// <summary>
    /// Pads the bottom and right by replicating edge pixels. Input is already resized,
    /// planar RGB in [0, 1]. The original dimensions are retained for cropping.
    /// </summary>
    internal static (float[] Pixels, int Height, int Width) Pad(float[] rgb, int height, int width)
    {
        ValidateImage(rgb, height, width);
        int paddedHeight = PaddedSide(height), paddedWidth = PaddedSide(width);
        if (height == paddedHeight && width == paddedWidth) return (rgb, height, width);

        var padded = new float[checked(Channels * paddedHeight * paddedWidth)];
        for (int c = 0; c < Channels; c++)
        for (int y = 0; y < paddedHeight; y++)
        {
            int source = (c * height + Math.Min(y, height - 1)) * width;
            int target = (c * paddedHeight + y) * paddedWidth;
            Array.Copy(rgb, source, padded, target, width);
            Array.Fill(padded, rgb[source + width - 1], target + width, paddedWidth - width);
        }
        return (padded, paddedHeight, paddedWidth);
    }

    /// <summary>Crops the decoded padded image and applies upstream's low-frequency correction.</summary>
    internal static float[] CropAndCorrect(float[] decoded, int paddedHeight, int paddedWidth,
        float[] reference, int height, int width)
    {
        ValidateImage(decoded, paddedHeight, paddedWidth);
        ValidateImage(reference, height, width);
        if (height > paddedHeight || width > paddedWidth)
            throw new ArgumentException("The reference must fit inside the decoded padded image.");

        var cropped = new float[checked(Channels * height * width)];
        for (int c = 0; c < Channels; c++)
        for (int y = 0; y < height; y++)
            Array.Copy(decoded, (c * paddedHeight + y) * paddedWidth,
                cropped, (c * height + y) * width, width);

        return KandinskyImageSrTiling.CorrectLowFrequencies(cropped, reference, height, width);
    }

    private static int PaddedSide(int side) =>
        Math.Max(MinimumSide, checked((side + Alignment - 1) / Alignment * Alignment));

    private static void ValidateImage(float[] pixels, int height, int width)
    {
        if (height <= 0 || width <= 0)
            throw new ArgumentOutOfRangeException(nameof(height), "Image dimensions must be positive.");
        if (pixels.Length != checked(Channels * height * width))
            throw new ArgumentException("Expected three planar RGB channels.", nameof(pixels));
    }
}
