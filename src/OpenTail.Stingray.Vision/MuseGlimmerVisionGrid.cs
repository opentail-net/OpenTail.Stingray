// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
// Adapted from TensorSharp's MuseGlimmerVisionGrid under BSD-3-Clause.
// See third_party/licenses/TensorSharp-BSD-3-Clause.txt.

namespace OpenTail.Stingray.Vision;

/// <summary>Window ordering, spatial merge and learned position interpolation for Muse-Glimmer.</summary>
internal static class MuseGlimmerVisionGrid
{
    internal static int[] WindowOrder(int gridW, int gridH, int side, out int[] offsets)
    {
        if (gridW <= 0 || gridH <= 0 || side <= 0) throw new ArgumentOutOfRangeException(nameof(gridW));
        var order = new int[checked(gridW * gridH)];
        var boundaries = new List<int> { 0 };
        int at = 0;
        for (int y = 0; y < gridH; y += side)
            for (int x = 0; x < gridW; x += side)
            {
                for (int row = y; row < Math.Min(y + side, gridH); row++)
                    for (int col = x; col < Math.Min(x + side, gridW); col++)
                        order[at++] = row * gridW + col;
                boundaries.Add(at);
            }
        offsets = boundaries.ToArray();
        return order;
    }

    /// <summary>Gather window-ordered rows into raster-ordered spatial merge blocks.</summary>
    internal static int[] MergeGather(int gridW, int gridH, int merge, int[] order)
    {
        ArgumentNullException.ThrowIfNull(order);
        if (gridW <= 0 || gridH <= 0 || merge <= 0 || gridW % merge != 0 || gridH % merge != 0 ||
            order.Length != checked(gridW * gridH))
            throw new ArgumentException("Invalid spatial merge geometry.");
        var inverse = new int[order.Length];
        Array.Fill(inverse, -1);
        for (int i = 0; i < order.Length; i++)
        {
            int raster = order[i];
            if ((uint)raster >= (uint)order.Length || inverse[raster] != -1)
                throw new ArgumentException("Window order must be a permutation.", nameof(order));
            inverse[raster] = i;
        }
        var gather = new int[order.Length];
        int at = 0;
        for (int y = 0; y < gridH; y += merge)
            for (int x = 0; x < gridW; x += merge)
                for (int dy = 0; dy < merge; dy++)
                    for (int dx = 0; dx < merge; dx++)
                        gather[at++] = inverse[(y + dy) * gridW + x + dx];
        return gather;
    }

    /// <summary>Gather each spatial slot of the 1.5 video pool in merged raster order.</summary>
    internal static int[][] PooledMergeGather(int gridW, int gridH, int merge, int pool, int[] order)
    {
        if (pool <= 0 || merge <= 0 || gridW <= 0 || gridH <= 0 ||
            gridW % checked(pool * merge) != 0 || gridH % checked(pool * merge) != 0)
            throw new ArgumentException("Invalid pooled merge geometry.");
        // Reuse the permutation validation for the original patch grid.
        _ = MergeGather(gridW, gridH, 1, order);
        var inverse = new int[order.Length];
        for (int i = 0; i < order.Length; i++) inverse[order[i]] = i;
        var slots = new int[checked(pool * pool)][];
        for (int py = 0; py < pool; py++)
            for (int px = 0; px < pool; px++)
            {
                var gather = slots[py * pool + px] = new int[checked(gridW * gridH / (pool * pool))];
                int at = 0;
                for (int y = 0; y < gridH / pool; y += merge)
                    for (int x = 0; x < gridW / pool; x += merge)
                        for (int dy = 0; dy < merge; dy++)
                            for (int dx = 0; dx < merge; dx++)
                                gather[at++] = inverse[((y + dy) * pool + py) * gridW + (x + dx) * pool + px];
            }
        return slots;
    }

    /// <summary>Extract channel-first image patches in the supplied window order.</summary>
    internal static float[] Patchify(float[] pixels, int width, int height, int patch, int[] order)
    {
        ArgumentNullException.ThrowIfNull(pixels);
        ArgumentNullException.ThrowIfNull(order);
        if (width <= 0 || height <= 0 || patch <= 0 || width % patch != 0 || height % patch != 0 ||
            pixels.Length != checked(3 * width * height) || order.Length != checked(width / patch * (height / patch)))
            throw new ArgumentException("Invalid patch input geometry.");
        int gridW = width / patch, stride = checked(3 * patch * patch), plane = checked(width * height);
        var rows = new float[checked(order.Length * stride)];
        Parallel.For(0, order.Length, i =>
        {
            int raster = order[i];
            if ((uint)raster >= (uint)order.Length) throw new ArgumentOutOfRangeException(nameof(order));
            int x = raster % gridW, y = raster / gridW;
            for (int c = 0; c < 3; c++)
                for (int row = 0; row < patch; row++)
                    pixels.AsSpan(c * plane + (y * patch + row) * width + x * patch, patch)
                        .CopyTo(rows.AsSpan(i * stride + c * patch * patch + row * patch, patch));
        });
        return rows;
    }

    /// <summary>
    /// Resize the square learned position table with llama.cpp's half-pixel bilinear interpolation.
    /// The original projector reads the transposed grid, while 1.5 reads the ordinary grid.
    /// </summary>
    internal static float[] ResamplePositionTable(float[] table, int side, int hidden, int gridW, int gridH,
        int[] rasterOrder, bool transposed)
    {
        ArgumentNullException.ThrowIfNull(table);
        ArgumentNullException.ThrowIfNull(rasterOrder);
        if (side <= 0 || hidden <= 0 || gridW <= 0 || gridH <= 0 ||
            table.Length != checked(side * side * hidden) || rasterOrder.Length != checked(gridW * gridH))
            throw new ArgumentException("Invalid learned position grid.");
        int rowSize = transposed ? gridW : gridH, colSize = transposed ? gridH : gridW;
        float scaleRow = (float)rowSize / side, scaleCol = (float)colSize / side;
        var result = new float[checked(rasterOrder.Length * hidden)];
        Parallel.For(0, rasterOrder.Length, i =>
        {
            int raster = rasterOrder[i];
            if ((uint)raster >= (uint)rasterOrder.Length)
                throw new ArgumentOutOfRangeException(nameof(rasterOrder));
            float row = (raster / colSize + 0.5f) / scaleRow - 0.5f;
            float col = (raster % colSize + 0.5f) / scaleCol - 0.5f;
            int r0 = (int)MathF.Floor(row), c0 = (int)MathF.Floor(col);
            int r1 = Math.Clamp(r0 + 1, 0, side - 1), c1 = Math.Clamp(c0 + 1, 0, side - 1);
            r0 = Math.Clamp(r0, 0, side - 1);
            c0 = Math.Clamp(c0, 0, side - 1);
            float dr = Math.Clamp(row - r0, 0, 1), dc = Math.Clamp(col - c0, 0, 1);
            float w00 = (1 - dc) * (1 - dr), w01 = dc * (1 - dr), w10 = (1 - dc) * dr, w11 = dc * dr;
            int a = (r0 * side + c0) * hidden, b = (r0 * side + c1) * hidden;
            int c = (r1 * side + c0) * hidden, d = (r1 * side + c1) * hidden;
            int dest = i * hidden;
            for (int j = 0; j < hidden; j++)
                result[dest + j] = table[a + j] * w00 + table[b + j] * w01 +
                    table[c + j] * w10 + table[d + j] * w11;
        });
        return result;
    }
}
