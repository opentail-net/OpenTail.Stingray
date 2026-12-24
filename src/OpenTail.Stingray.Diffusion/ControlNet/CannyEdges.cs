namespace OpenTail.Stingray.Diffusion.ControlNet;

/// <summary>
/// The edge drawing that a Canny ControlNet follows, made from an ordinary picture: white lines, one pixel wide, on black. The steps and the thresholds are those
/// of OpenCV's <c>Canny(image, 100, 200)</c>, which the ControlNet makers used: Sobel 3x3 on the strongest colour, |x| + |y|, no blur.
/// </summary>
public static class CannyEdges
{
    private const int Low = 100, High = 200;

    /// <param name="rgb">Red, green, blue in 0..1 [3, height, width].</param>
    public static float[] Draw(float[] rgb, int width, int height)
    {
        int area = width * height;
        if (rgb.Length != 3 * area) throw new ArgumentException($"The picture must be {width}x{height}.", nameof(rgb));
        var pixels = Array.ConvertAll(rgb, v => (int)MathF.Round(Math.Clamp(v, 0f, 1f) * 255f));
        var across = new int[area];
        var down = new int[area];
        var strength = new int[area];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int c = 0; c < 3; c++)
                {
                    int left = Math.Max(x - 1, 0), right = Math.Min(x + 1, width - 1), above = Math.Max(y - 1, 0), below = Math.Min(y + 1, height - 1);
                    int At(int column, int row) => pixels[c * area + row * width + column];
                    int gx = At(right, above) - At(left, above) + 2 * (At(right, y) - At(left, y)) + At(right, below) - At(left, below);
                    int gy = At(left, below) - At(left, above) + 2 * (At(x, below) - At(x, above)) + At(right, below) - At(right, above);
                    int i = y * width + x;
                    if (Math.Abs(gx) + Math.Abs(gy) > strength[i]) (across[i], down[i], strength[i]) = (gx, gy, Math.Abs(gx) + Math.Abs(gy));
                }

        // Only the ridge of each slope stays: a pixel that is stronger than its two neighbours across the edge.
        var ridge = new bool[area];
        var edges = new bool[area];
        var open = new Stack<int>();
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int i = y * width + x, s = strength[i];
                if (s <= Low) continue;
                // The slope in one of four directions, from the tangent of 22.5 degrees (0.41421) in 15 binary digits, as OpenCV has it.
                int gx = Math.Abs(across[i]), gy = Math.Abs(down[i]) << 15, flat = gx * 13573;
                int Strength(int column, int row) => column < 0 || column >= width || row < 0 || row >= height ? 0 : strength[row * width + column];
                bool isRidge;
                if (gy < flat) isRidge = s > Strength(x - 1, y) && s >= Strength(x + 1, y);
                else if (gy > flat + (gx << 16)) isRidge = s > Strength(x, y - 1) && s >= Strength(x, y + 1);
                else
                {
                    int side = (across[i] ^ down[i]) < 0 ? -1 : 1;
                    isRidge = s > Strength(x - side, y - 1) && s > Strength(x + side, y + 1);
                }
                ridge[i] = isRidge;
                if (!isRidge || s <= High) continue;
                edges[i] = true;
                open.Push(i);
            }

        // A weaker ridge counts where it goes on from a strong one.
        while (open.TryPop(out int i))
            for (int y = Math.Max(i / width - 1, 0); y <= Math.Min(i / width + 1, height - 1); y++)
                for (int x = Math.Max(i % width - 1, 0); x <= Math.Min(i % width + 1, width - 1); x++)
                {
                    int next = y * width + x;
                    if (!ridge[next] || edges[next]) continue;
                    edges[next] = true;
                    open.Push(next);
                }

        var drawing = new float[3 * area];
        for (int i = 0; i < drawing.Length; i++) drawing[i] = edges[i % area] ? 1f : 0f;
        return drawing;
    }
}
