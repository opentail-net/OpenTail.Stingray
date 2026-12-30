namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>Builds the constant mask and encoded-picture part of an A14B I2V patch input.</summary>
internal static class WanA14BConditioning
{
    /// <summary>Constructs the signed planar clip for the causal VAE: the first picture followed by zero-valued pixels.</summary>
    public static float[] Pixels(float[] rgb, int frames, int height, int width)
    {
        if (frames < 1 || (frames - 1) % 4 != 0 || height < 1 || width < 1)
            throw new ArgumentException("A conditioning clip needs 4n+1 frames and positive dimensions.");
        int area = checked(height * width);
        if (rgb.Length != checked(3 * area)) throw new ArgumentException("Expected one planar RGB picture.", nameof(rgb));
        var clip = new float[checked(3 * frames * area)];
        for (int c = 0; c < 3; c++)
            for (int p = 0; p < area; p++) clip[c * frames * area + p] = rgb[c * area + p] * 2f - 1f;
        return clip;
    }

    /// <param name="imageLatent">VAE encoding of the full conditioning clip, planar [16, frames, height, width].</param>
    public static float[] Pack(float[] imageLatent, int frames, int height, int width)
    {
        if (frames < 1 || height < 2 || width < 2 || height % 2 != 0 || width % 2 != 0)
            throw new ArgumentException("The latent grid must contain frames and even spatial dimensions.");
        int area = checked(height * width);
        if (imageLatent.Length != checked(16 * frames * area))
            throw new ArgumentException("Expected 16 channels of encoded conditioning video.", nameof(imageLatent));

        // The first pixel frame is known. Its four temporal mask slots are one;
        // subsequent latent frames have zero masks. The VAE output is not zeroed.
        var conditioning = new float[checked(20 * frames * area)];
        for (int c = 0; c < 4; c++) conditioning.AsSpan(c * frames * area, area).Fill(1f);
        imageLatent.CopyTo(conditioning, 4 * frames * area);
        return WanModel.PackLatents(conditioning, frames, height, width, 20);
    }

    /// <summary>Concatenates each noisy patch with its constant conditioning patch, not the full arrays.</summary>
    public static float[] Join(float[] noisyPatches, float[] conditioningPatches)
    {
        const int noiseWidth = 16 * 4, conditionWidth = 20 * 4;
        if (noisyPatches.Length % noiseWidth != 0 || conditioningPatches.Length != (long)noisyPatches.Length / noiseWidth * conditionWidth)
            throw new ArgumentException("Noise and conditioning must contain the same number of patches.");
        int tokens = noisyPatches.Length / noiseWidth;
        var joined = new float[checked(tokens * (noiseWidth + conditionWidth))];
        for (int i = 0; i < tokens; i++)
        {
            int dest = i * (noiseWidth + conditionWidth);
            noisyPatches.AsSpan(i * noiseWidth, noiseWidth).CopyTo(joined.AsSpan(dest));
            conditioningPatches.AsSpan(i * conditionWidth, conditionWidth).CopyTo(joined.AsSpan(dest + noiseWidth));
        }
        return joined;
    }
}
