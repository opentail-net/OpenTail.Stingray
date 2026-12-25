namespace OpenTail.Stingray.Diffusion.SeedVr2;

/// <summary>
/// How SeedVR2 cuts a picture into windows: three along each side at the size it was trained on, of the same number of tokens in larger pictures. Every other block shifts them by
/// half a window. A token attends to its window and to the prompt. Reference: ComfyUI ldm/seedvr/model.py (make_720Pwindows_bysize and its shifted twin).
/// </summary>
internal sealed class SeedVr2Windows
{
    /// <summary>The tokens of the picture size the model was trained on, 1280x720.</summary>
    private const double TrainedTokens = 1280 * 720 / 256.0;

    private const int WindowsPerSide = 3;

    /// <summary>The tokens of each window, numbered row by row over the whole picture.</summary>
    public int[][] Tokens { get; }

    /// <summary>Each token's row and column within its window.</summary>
    public (int Row, int Column)[] Places { get; }

    /// <param name="height">Tokens down the picture.</param>
    /// <param name="width">Tokens across it.</param>
    public SeedVr2Windows(int height, int width, bool shifted)
    {
        double scale = Math.Sqrt(TrainedTokens / (height * (double)width));
        int Size(int side) => (int)Math.Ceiling(Math.Round(side * scale, MidpointRounding.ToEven) / WindowsPerSide);
        (int From, int To)[] down = Stretches(height, Size(height), shifted), across = Stretches(width, Size(width), shifted);

        Places = new (int, int)[height * width];
        var windows = new List<int[]>();
        foreach (var (left, right) in across)
            foreach (var (top, bottom) in down)
            {
                var tokens = new List<int>((bottom - top) * (right - left));
                for (int row = top; row < bottom; row++)
                    for (int column = left; column < right; column++)
                    {
                        tokens.Add(row * width + column);
                        Places[row * width + column] = (row - top, column - left);
                    }
                windows.Add([.. tokens]);
            }
        Tokens = [.. windows];
    }

    /// <summary>One side cut into stretches of a size, the first of half that size when shifted. A side no longer than one stretch is not shifted.</summary>
    internal static (int From, int To)[] Stretches(int side, int size, bool shifted)
    {
        int first = shifted && size < side ? size / 2 : size;
        var result = new List<(int, int)>();
        // The reference cuts at (i - 0.5) * size, rounded down, so an odd size makes stretches of that size too, but for the first.
        for (int from = 0, i = 0; from < side; i++)
        {
            int to = first == size ? (i + 1) * size : (int)((i + 0.5) * size);
            if (to > from) result.Add((from, Math.Min(side, to)));
            from = Math.Max(from, to);
        }
        return [.. result];
    }
}
