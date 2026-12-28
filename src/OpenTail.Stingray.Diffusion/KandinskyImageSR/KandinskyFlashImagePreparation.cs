namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>Spatial preparation around the Flash padded-image pass, following upstream run_flash.</summary>
internal static class KandinskyFlashImagePreparation
{
    private const int MinimumSide = 496;
    private const int Alignment = 16;
    private const int Channels = 3;

    /// <summary>
    /// Resizes planar RGB as upstream Flash does with PyTorch bicubic interpolation,
    /// align_corners=false and no antialiasing. The interpolated reference is clamped to [0, 1].
    /// </summary>
    internal static (float[] Pixels, int Height, int Width) Resize(float[] rgb, int height, int width, int factor)
    {
        ValidateImage(rgb, height, width);
        if (factor is not (1 or 2 or 4))
            throw new ArgumentOutOfRangeException(nameof(factor), "Flash supports factors 1, 2 and 4.");
        if (factor == 1) return (rgb, height, width);

        int outHeight = checked(height * factor), outWidth = checked(width * factor);
        var result = new float[checked(Channels * outHeight * outWidth)];
        var rows = Samples(height, outHeight, factor);
        var columns = Samples(width, outWidth, factor);
        for (int c = 0; c < Channels; c++)
        for (int y = 0; y < outHeight; y++)
        for (int x = 0; x < outWidth; x++)
        {
            var sy = rows[y];
            var sx = columns[x];
            int plane = c * height * width;
            float value = 0;
            for (int j = 0; j < 4; j++)
            {
                int row = plane + sy.Indices[j] * width;
                float horizontal = 0;
                for (int i = 0; i < 4; i++)
                    horizontal += rgb[row + sx.Indices[i]] * sx.Weights[i];
                value += horizontal * sy.Weights[j];
            }
            result[(c * outHeight + y) * outWidth + x] = Math.Clamp(value, 0f, 1f);
        }
        return (result, outHeight, outWidth);
    }

    private sealed record Sample(int[] Indices, float[] Weights);

    private static Sample[] Samples(int inputSide, int outputSide, int factor)
    {
        var samples = new Sample[outputSide];
        for (int i = 0; i < outputSide; i++)
        {
            float source = (i + 0.5f) / factor - 0.5f;
            int start = (int)MathF.Floor(source);
            float t = source - start;
            // PyTorch's cubic convolution coefficient is -0.75.
            static float Near(float x) => ((1.25f * x - 2.25f) * x) * x + 1f;
            static float Far(float x) => ((-0.75f * x + 3.75f) * x - 6f) * x + 3f;
            samples[i] = new Sample(
                [Math.Clamp(start - 1, 0, inputSide - 1), Math.Clamp(start, 0, inputSide - 1),
                 Math.Clamp(start + 1, 0, inputSide - 1), Math.Clamp(start + 2, 0, inputSide - 1)],
                [Far(t + 1), Near(t), Near(1 - t), Far(2 - t)]);
        }
        return samples;
    }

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
