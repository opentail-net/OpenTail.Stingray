using OpenTail.Stingray.Vision.Classification;

namespace OpenTail.Stingray.Vision;

/// <summary>
/// Brings a picture to a size the image model can edit. The model draws in blocks of 64 pixels, which hardly any photo matches, so refusing
/// every other size (the rule until 2026-12-22) refused nearly every attached photo. Shared by the server's image edits and
/// the CLI's <c>--init-image</c>.
/// </summary>
internal static class EditPicture
{
    private const int Block = 64;
    private const int MinSide = 256;
    private const int MaxSide = 1536;

    /// <summary>Longest side a picture is scaled down to. More is much slower and beyond what the SDXL family was trained on.</summary>
    private const int ScaledSide = 1024;

    /// <summary>The smallest side worth enlarging.</summary>
    private const int SmallestInput = 64;

    /// <summary>
    /// A picture whose sides are already multiples of 64 from 256 to 1536 comes back as it is. Any other is scaled to at most 1024 pixels on
    /// its longer side, keeping its proportions; what does not fit the 64-pixel blocks is cut off evenly at the edges. False when the picture
    /// is too small or too narrow for that, with <paramref name="error"/> saying so.
    /// </summary>
    public static bool TryFit(byte[] rgb, int width, int height, out byte[] fitted, out int newWidth, out int newHeight, out string? error)
    {
        (fitted, newWidth, newHeight, error) = (rgb, width, height, null);
        if (IsAllowed(width) && IsAllowed(height)) return true;

        double scale = Math.Min(1.0, (double)ScaledSide / Math.Max(width, height));
        scale = Math.Max(scale, (double)MinSide / Math.Max(1, Math.Min(width, height)));
        if (Math.Min(width, height) < SmallestInput || Math.Max(width, height) * scale > MaxSide)
        {
            error = $"The picture is too small or too narrow to edit ({width}x{height}): each side must be at least {SmallestInput} pixels, "
                    + $"and the picture must fit {MinSide} to {MaxSide} pixels a side without changing its proportions.";
            return false;
        }

        newWidth = ToBlock(width * scale);
        newHeight = ToBlock(height * scale);
        fitted = Cover(rgb, width, height, newWidth, newHeight);
        return true;
    }

    /// <summary>The picture at another size, its proportions kept: what does not fit is cut off evenly at the edges.</summary>
    public static byte[] Cover(byte[] rgb, int width, int height, int newWidth, int newHeight)
    {
        if (width == newWidth && height == newHeight) return rgb;
        return ImageClassificationPreprocessor.Resize(Part(rgb, width, height, newWidth, newHeight, out int partWidth, out int partHeight), partWidth, partHeight, newWidth, newHeight);
    }

    /// <summary>The largest centred part of the picture with the new proportions.</summary>
    private static byte[] Part(byte[] rgb, int width, int height, int newWidth, int newHeight, out int partWidth, out int partHeight)
    {
        partWidth = Math.Clamp((int)Math.Round((double)height * newWidth / newHeight), 1, width);
        partHeight = Math.Clamp((int)Math.Round((double)width * newHeight / newWidth), 1, height);
        if (partWidth == width && partHeight == height) return rgb;
        int left = (width - partWidth) / 2, top = (height - partHeight) / 2;
        var part = new byte[partWidth * partHeight * 3];
        for (int y = 0; y < partHeight; y++)
            Buffer.BlockCopy(rgb, ((top + y) * width + left) * 3, part, y * partWidth * 3, partWidth * 3);
        return part;
    }

    private static bool IsAllowed(int side) => side is >= MinSide and <= MaxSide && side % Block == 0;

    private static int ToBlock(double side) => Math.Clamp((int)Math.Round(side / Block) * Block, MinSide, MaxSide);
}
