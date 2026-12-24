namespace OpenTail.Stingray.Diffusion;

/// <summary>The end of a picture pipeline: enlarging when asked, and the file.</summary>
internal static class PictureOutput
{
    /// <param name="pixels">[3, height, width], from 0 to 1.</param>
    /// <param name="upscaleBlend">1 keeps the upscaler's picture as it is; lower mixes in that much of a plain enlargement.</param>
    public static void Save(string path, float[] pixels, int width, int height, RRDBNet? upscaler, float upscaleBlend)
    {
        if (upscaler is null)
        {
            PngWriter.Write(path, pixels, width, height);
            return;
        }
        var (large, largeWidth, largeHeight) = upscaler.Upscale(pixels, width, height);
        if (upscaleBlend < 1f)
            large = DiffusionOps.BlendRgb(large, DiffusionOps.UpsampleBicubic(pixels, 3, height, width, largeHeight, largeWidth), upscaleBlend);
        PngWriter.Write(path, large, largeWidth, largeHeight);
    }
}
