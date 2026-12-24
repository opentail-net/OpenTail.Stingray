namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// The part of a given picture to draw anew. The kept part is held in the model's own space during the steps, so that the new part fits to it (as
/// stable-diffusion.cpp does), and is put back into the finished picture pixel by pixel.
/// </summary>
public sealed class InpaintMask
{
    /// <summary>Over how many pixels, inside the new part, the finished picture goes over from the old to the new.</summary>
    private const int Seam = 8;

    private readonly bool[] _anew;

    public int Width { get; }
    public int Height { get; }

    /// <param name="rgb">Red, green, blue in 0..1 [3, height, width]: what is lighter than middle grey is drawn anew.</param>
    public InpaintMask(float[] rgb, int width, int height)
    {
        int area = width * height;
        if (rgb.Length != 3 * area) throw new ArgumentException($"The mask must be {width}x{height}.", nameof(rgb));
        (Width, Height) = (width, height);
        _anew = new bool[area];
        for (int i = 0; i < area; i++) _anew[i] = rgb[i] + rgb[area + i] + rgb[2 * area + i] > 1.5f;
        if (!_anew.Contains(true)) throw new ArgumentException("The mask has no white part, so nothing would be drawn anew.", nameof(rgb));
    }

    /// <summary>Whether each 8x8 cell has a pixel to draw anew.</summary>
    internal bool[] Cells()
    {
        int across = Width / 8;
        var cells = new bool[across * (Height / 8)];
        for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
                cells[y / 8 * across + x / 8] |= _anew[y * Width + x];
        return cells;
    }

    /// <summary>For <see cref="StableDiffusion.EulerDiscreteScheduler.Denoise"/>: outside the new part, the predicted noise becomes the one that leads to
    /// <paramref name="clean"/>, the given picture's latent.</summary>
    internal Action<float[], float[], float> Hold(float[] clean)
    {
        var cells = Cells();
        return (x, noise, sigma) =>
        {
            for (int i = 0; i < noise.Length; i++)
                if (!cells[i % cells.Length]) noise[i] = (x[i] - clean[i]) / sigma;
        };
    }

    /// <summary>The given picture with only its new part taken from <paramref name="drawn"/>, both [3, height, width].</summary>
    internal float[] Join(float[] given, float[] drawn)
    {
        // The distance to the nearest kept pixel, counted in steps to any of the eight neighbours: once from the top left and once from the bottom right.
        var distance = Array.ConvertAll(_anew, anew => anew ? Seam : 0);
        for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
                Lower(x, y, -1);
        for (int y = Height - 1; y >= 0; y--)
            for (int x = Width - 1; x >= 0; x--)
                Lower(x, y, 1);

        var joined = (float[])given.Clone();
        for (int i = 0; i < joined.Length; i++)
        {
            float share = distance[i % distance.Length] / (float)Seam;
            joined[i] += share * (drawn[i] - given[i]);
        }
        return joined;

        void Lower(int x, int y, int side)
        {
            ref int at = ref distance[y * Width + x];
            foreach (var (dx, dy) in ((int, int)[])[(side, 0), (-1, side), (0, side), (1, side)])
                if (x + dx >= 0 && x + dx < Width && y + dy >= 0 && y + dy < Height)
                    at = Math.Min(at, distance[(y + dy) * Width + x + dx] + 1);
        }
    }
}
