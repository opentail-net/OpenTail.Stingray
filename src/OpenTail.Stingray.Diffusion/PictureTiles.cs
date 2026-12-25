namespace OpenTail.Stingray.Diffusion;

/// <summary>Cuts a picture that a converter cannot take whole into tiles that overlap, and puts the results together without seams.</summary>
internal static class PictureTiles
{
    private const float Overlap = 0.25f;

    /// <summary>One stretch of cells, and how many it shares with the one before and the one after.</summary>
    public readonly record struct Tile(int Start, int Before, int After);

    /// <summary>Tiles of one size along a side, about a quarter of which overlap, and never three at one place.</summary>
    public static Tile[] Along(int side, int size)
    {
        if (size >= side) return [new(0, 0, 0)];
        int extent = side - size;
        float target = extent / ((1f - Overlap) * size);
        int fewest = 1 + (extent - 1) / (size - 1), most = Math.Max(1, 2 * extent / size);
        int lower = Math.Clamp((int)MathF.Floor(target), fewest, most), upper = Math.Clamp((int)MathF.Ceiling(target), fewest, most);
        float Error(int count) => MathF.Abs(1f / count - 1f / target);
        int steps = Error(upper) < Error(lower) ? upper : lower;
        int Start(int i) => i * extent / steps;
        return [.. Enumerable.Range(0, steps + 1).Select(i => new Tile(Start(i), i > 0 ? Start(i - 1) + size - Start(i) : 0, i < steps ? Start(i) + size - Start(i + 1) : 0))];
    }

    /// <summary>How much of a tile counts at each pixel along a side: it fades in and out smoothly where another one overlaps it.</summary>
    public static float[] Fade(int size, int before, int after)
    {
        var weights = new float[size];
        for (int i = 0; i < size; i++)
        {
            float t = i < before ? (float)i / before : 1f;
            if (i >= size - after) t = (float)(size - i) / after;
            weights[i] = t * t * t * (t * (6f * t - 15f) + 10f);
        }
        return weights;
    }

    /// <summary>One tile of a whole. Sizes are in cells, of <paramref name="cell"/> values along a side.</summary>
    public static float[] Cut(float[] whole, int planes, int cell, int width, int top, int left, int rows, int columns)
    {
        int high = rows * cell, across = columns * cell, wide = width * cell, plane = whole.Length / planes;
        var tile = new float[planes * high * across];
        for (int i = 0; i < planes * high; i++) whole.AsSpan(i / high * plane + (top * cell + i % high) * wide + left * cell, across).CopyTo(tile.AsSpan(i * across));
        return tile;
    }

    /// <summary>Adds a tile to a whole of as many planes, faded where others overlap it.</summary>
    /// <param name="cell">How many values along a side make up one cell; the other sizes are in cells.</param>
    public static void Blend(float[] tile, int planes, int cell, int tileHeight, int tileWidth, float[] whole, int width, Tile down, Tile across)
    {
        int rows = tileHeight * cell, columns = tileWidth * cell, wide = width * cell, plane = whole.Length / planes;
        float[] fadeDown = Fade(rows, down.Before * cell, down.After * cell), fadeAcross = Fade(columns, across.Before * cell, across.After * cell);
        DiffusionParallel.For(0, planes * rows, i =>
        {
            int row = i % rows;
            var from = tile.AsSpan(i * columns, columns);
            var to = whole.AsSpan(i / rows * plane + (down.Start * cell + row) * wide + across.Start * cell, columns);
            for (int x = 0; x < columns; x++) to[x] += from[x] * fadeDown[row] * fadeAcross[x];
        });
    }
}
