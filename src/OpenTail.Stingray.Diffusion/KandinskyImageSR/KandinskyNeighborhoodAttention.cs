namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>
/// Describes one bounded query tile and the smallest rectangular key region containing every
/// query's shifted local window. The mask is row-major by query, then by key.
/// </summary>
internal readonly record struct KandinskyNeighborhoodTile(
    int ImageHeight,
    int ImageWidth,
    int WindowSize,
    int QueryTop,
    int QueryLeft,
    int QueryHeight,
    int QueryWidth,
    int KeyTop,
    int KeyLeft,
    int KeyHeight,
    int KeyWidth)
{
    /// <summary>Number of queries in this tile.</summary>
    public int QueryCount => checked(QueryHeight * QueryWidth);

    /// <summary>Number of keys in this tile's rectangular key region.</summary>
    public int KeyCount => checked(KeyHeight * KeyWidth);

    /// <summary>
    /// Builds the non-causal attention mask for this tile. Each query row contains one bool per
    /// key in row-major order. True means the key is in that query's edge-shifted square window.
    /// </summary>
    public bool[] CreateMask()
    {
        var mask = new bool[checked(QueryCount * KeyCount)];
        int radius = WindowSize / 2;
        int lastTop = ImageHeight - WindowSize;
        int lastLeft = ImageWidth - WindowSize;

        for (int queryRow = 0; queryRow < QueryHeight; queryRow++)
        {
            int imageRow = QueryTop + queryRow;
            int windowTop = Math.Clamp(imageRow - radius, 0, lastTop);
            for (int queryColumn = 0; queryColumn < QueryWidth; queryColumn++)
            {
                int imageColumn = QueryLeft + queryColumn;
                int windowLeft = Math.Clamp(imageColumn - radius, 0, lastLeft);
                int queryIndex = queryRow * QueryWidth + queryColumn;
                int maskOffset = queryIndex * KeyCount;

                for (int keyRow = 0; keyRow < KeyHeight; keyRow++)
                {
                    int imageKeyRow = KeyTop + keyRow;
                    if (imageKeyRow < windowTop || imageKeyRow >= windowTop + WindowSize) continue;
                    for (int keyColumn = 0; keyColumn < KeyWidth; keyColumn++)
                    {
                        int imageKeyColumn = KeyLeft + keyColumn;
                        if (imageKeyColumn >= windowLeft && imageKeyColumn < windowLeft + WindowSize)
                            mask[maskOffset + keyRow * KeyWidth + keyColumn] = true;
                    }
                }
            }
        }

        return mask;
    }
}

/// <summary>
/// Exact window geometry used by Kandinsky ImageSR Flash's 31×31 non-causal spatial attention.
/// Queries are emitted in bounded 16×16 row-major tiles. At each image edge, a full-size window
/// shifts inward instead of shrinking, matching Kandinsky Lab's PyTorch fallback.
/// </summary>
internal static class KandinskyNeighborhoodAttention
{
    /// <summary>The largest supported neighborhood width in either spatial dimension.</summary>
    public const int MaximumWindowSize = 31;

    /// <summary>Maximum query-tile side used by the upstream bounded SDPA fallback.</summary>
    public const int QueryTileSide = 16;

    /// <summary>
    /// Resolves the largest odd neighborhood that fits both dimensions, capped at 31.
    /// </summary>
    public static int ResolveWindowSize(int imageHeight, int imageWidth)
    {
        if (imageHeight <= 0) throw new ArgumentOutOfRangeException(nameof(imageHeight), "Image height must be positive.");
        if (imageWidth <= 0) throw new ArgumentOutOfRangeException(nameof(imageWidth), "Image width must be positive.");
        int size = Math.Min(MaximumWindowSize, Math.Min(imageHeight, imageWidth));
        return size % 2 == 0 ? size - 1 : size;
    }

    /// <summary>
    /// Enumerates all query tiles in row-major order. Every query belongs to exactly one tile.
    /// For each axis, the key region is the union of the full shifted windows for the tile's
    /// queries, matching the upstream <c>span()</c> key bounds.
    /// </summary>
    public static IEnumerable<KandinskyNeighborhoodTile> QueryTiles(int imageHeight, int imageWidth)
    {
        int window = ResolveWindowSize(imageHeight, imageWidth);
        int radius = window / 2;

        for (int queryTop = 0; queryTop < imageHeight; queryTop += QueryTileSide)
        {
            int queryHeight = Math.Min(QueryTileSide, imageHeight - queryTop);
            AxisRegion rows = KeyRegion(queryTop, queryHeight, imageHeight, radius, window);
            for (int queryLeft = 0; queryLeft < imageWidth; queryLeft += QueryTileSide)
            {
                int queryWidth = Math.Min(QueryTileSide, imageWidth - queryLeft);
                AxisRegion columns = KeyRegion(queryLeft, queryWidth, imageWidth, radius, window);
                yield return new KandinskyNeighborhoodTile(
                    imageHeight,
                    imageWidth,
                    window,
                    queryTop,
                    queryLeft,
                    queryHeight,
                    queryWidth,
                    rows.Start,
                    columns.Start,
                    rows.Length,
                    columns.Length);
            }
        }
    }

    private static AxisRegion KeyRegion(int queryStart, int queryLength, int imageLength, int radius, int window)
    {
        int queryEnd = queryStart + queryLength;
        int start = Math.Max(0, Math.Min(queryStart - radius, imageLength - window));
        int end = Math.Max(window, Math.Min(queryEnd + radius, imageLength));
        return new AxisRegion(start, end - start);
    }

    private readonly record struct AxisRegion(int Start, int Length);
}
