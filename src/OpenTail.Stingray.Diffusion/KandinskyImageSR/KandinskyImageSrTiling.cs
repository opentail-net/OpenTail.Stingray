namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>VAE input-space tile positions and the side of each square tile.</summary>
internal sealed record KandinskyVaeGrid(int[] Positions, int TileLength);

/// <summary>
/// Image tiling and low-frequency correction used by Kandinsky ImageSR Flash. These helpers
/// mirror the upstream Python fallback in <c>kandinsky_image_sr/fast.py</c> and <c>tiling.py</c>.
/// </summary>
internal static class KandinskyImageSrTiling
{
    /// <summary>
    /// Resolves the VAE tile starts and tile length with 16-pixel-aligned overlap, matching the
    /// upstream <c>vae_grid</c> calculation. Positions are ordered from the leading edge to the
    /// trailing edge and rounded to the upstream 16-pixel grid.
    /// </summary>
    public static KandinskyVaeGrid ResolveGrid(int length, int side, double overlap)
    {
        if (length <= 0) throw new ArgumentOutOfRangeException(nameof(length), "Image length must be positive.");
        if (side <= 0) throw new ArgumentOutOfRangeException(nameof(side), "VAE tile side must be positive.");
        if (!double.IsFinite(overlap) || overlap < 0 || overlap >= 1)
            throw new ArgumentOutOfRangeException(nameof(overlap), "VAE tile overlap must be finite and in [0, 1).");

        if (length <= side) return new KandinskyVaeGrid([0], length);

        int count = checked(1 + (int)Math.Ceiling((length - side) / (side * (1.0 - overlap))));
        int tileLength = Math.Min(side, checked((int)Math.Ceiling(
            (length + (count - 1) * side * overlap) / count / 16.0) * 16));
        int[] positions = new int[count];
        for (int i = 0; i < count; i++)
        {
            double aligned = i * (length - tileLength) / (double)(count - 1) / 16.0;
            positions[i] = checked((int)Math.Round(aligned, MidpointRounding.ToEven) * 16);
        }

        return new KandinskyVaeGrid(positions, tileLength);
    }

    /// <summary>
    /// Builds the separable periodic Hann blend window used by the VAE tiler. The half-window
    /// that touches an image boundary is raised to one so the outer image edge is not attenuated.
    /// Values are row-major and are meant to multiply tile pixels before weighted accumulation.
    /// </summary>
    public static float[] CreateBoundaryAwareWindow(
        int height,
        int width,
        bool top,
        bool bottom,
        bool left,
        bool right)
    {
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height), "Window height must be positive.");
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width), "Window width must be positive.");

        float[] y = CreateHannAxis(height);
        float[] x = CreateHannAxis(width);
        if (top) Array.Fill(y, 1f, 0, height / 2);
        if (bottom) Array.Fill(y, 1f, height / 2, height - height / 2);
        if (left) Array.Fill(x, 1f, 0, width / 2);
        if (right) Array.Fill(x, 1f, width / 2, width - width / 2);

        var window = new float[checked(height * width)];
        for (int row = 0; row < height; row++)
        for (int column = 0; column < width; column++)
            window[row * width + column] = y[row] * x[column];
        return window;
    }

    /// <summary>
    /// Adds the five-level undecimated binomial low-pass of <paramref name="reference"/> minus
    /// <paramref name="superResolved"/> back to the super-resolved image and clamps RGB to [0,1].
    /// Input arrays use planar RGB layout (R plane, G plane, B plane), each plane row-major.
    /// </summary>
    public static float[] CorrectLowFrequencies(
        ReadOnlySpan<float> superResolved,
        ReadOnlySpan<float> reference,
        int height,
        int width)
    {
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height), "Image height must be positive.");
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width), "Image width must be positive.");
        int planeSize = checked(height * width);
        int expectedLength = checked(planeSize * 3);
        if (superResolved.Length != expectedLength)
            throw new ArgumentException($"Expected {expectedLength} planar RGB values.", nameof(superResolved));
        if (reference.Length != expectedLength)
            throw new ArgumentException($"Expected {expectedLength} planar RGB values.", nameof(reference));

        var delta = new float[expectedLength];
        for (int i = 0; i < expectedLength; i++) delta[i] = reference[i] - superResolved[i];

        var scratch = new float[expectedLength];
        for (int dilation = 1; dilation <= 16; dilation *= 2)
        {
            for (int channel = 0; channel < 3; channel++)
            {
                int plane = channel * planeSize;
                for (int row = 0; row < height; row++)
                {
                    int top = Math.Max(0, row - dilation);
                    int middle = row;
                    int bottom = Math.Min(height - 1, row + dilation);
                    for (int column = 0; column < width; column++)
                    {
                        int left = Math.Max(0, column - dilation);
                        int center = column;
                        int right = Math.Min(width - 1, column + dilation);
                        float topLeft = delta[plane + top * width + left];
                        float topCenter = delta[plane + top * width + center];
                        float topRight = delta[plane + top * width + right];
                        float middleLeft = delta[plane + middle * width + left];
                        float middleCenter = delta[plane + middle * width + center];
                        float middleRight = delta[plane + middle * width + right];
                        float bottomLeft = delta[plane + bottom * width + left];
                        float bottomCenter = delta[plane + bottom * width + center];
                        float bottomRight = delta[plane + bottom * width + right];

                        float filtered =
                            topLeft * 0.0625f + topCenter * 0.125f + topRight * 0.0625f +
                            middleLeft * 0.125f + middleCenter * 0.25f + middleRight * 0.125f +
                            bottomLeft * 0.0625f + bottomCenter * 0.125f + bottomRight * 0.0625f;
                        scratch[plane + row * width + column] = filtered;
                    }
                }
            }

            (delta, scratch) = (scratch, delta);
        }

        var corrected = new float[expectedLength];
        for (int i = 0; i < expectedLength; i++)
            corrected[i] = Math.Clamp(superResolved[i] + delta[i], 0f, 1f);
        return corrected;
    }

    private static float[] CreateHannAxis(int length)
    {
        var values = new float[length];
        for (int i = 0; i < length; i++)
            values[i] = 0.5f - 0.5f * MathF.Cos(2f * MathF.PI * i / length);
        return values;
    }
}
