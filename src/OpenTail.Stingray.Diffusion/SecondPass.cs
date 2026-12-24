namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// Draws the finished picture again at a larger size, lightly, with the same model and prompt: the network gets several times the pixels for a face that was a few
/// dozen wide. With SDXL-Turbo at 512 x 512 it repairs the faces of a group (2026-12-24); it does little for hands.
/// </summary>
/// <param name="Factor">How much larger each side gets, above 1.</param>
/// <param name="Strength">How much is drawn anew, from 0 to 1. A quarter keeps the scene as it was; from about a half, things move.</param>
public sealed record SecondPass(float Factor, float Strength = SecondPass.DefaultStrength)
{
    public const float DefaultStrength = 0.25f;
    public const float LargestFactor = 4f;

    /// <summary>What is wrong with these values, or null.</summary>
    public string? Problem =>
        Factor is not (> 1f and <= LargestFactor) ? $"The second pass needs a factor above 1 and up to {LargestFactor} (got {Factor})."
        : Strength is not (> 0f and <= 1f) ? $"The second pass needs a strength above 0 and up to 1 (got {Strength})."
        : null;

    /// <summary>The size of the second picture: sides that the Stable Diffusion converters take, in multiples of 8.</summary>
    public (int Width, int Height) SizeFor(int width, int height)
    {
        int Side(int side) => (int)MathF.Round(side * Factor / 8f) * 8;
        return (Side(width), Side(height));
    }

    internal (float[] Rgb, int Width, int Height) Enlarge(float[] rgb, int width, int height)
    {
        if (Problem is { } problem) throw new ArgumentException(problem);
        var (newWidth, newHeight) = SizeFor(width, height);
        return (DiffusionOps.UpsampleBicubic(rgb, 3, height, width, newHeight, newWidth), newWidth, newHeight);
    }
}
