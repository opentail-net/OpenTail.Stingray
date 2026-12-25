using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.GatedBlocks;

namespace OpenTail.Stingray.Diffusion.MiniMaxH3Image;

/// <summary>
/// MiniMax-H3-Image's converter from latent to picture: a small transformer, where each latent cell becomes 16x16 pixels. It knows squares of 16x16 cells, so a larger
/// picture is made of overlapping ones.
/// Reference: stable-diffusion.cpp src/model/vae/minimax_h3_vae.hpp and src/runtime/tiling.cpp.
/// </summary>
public sealed class H3ImageDecoder : IDisposable
{
    public const int PixelsPerCell = 16, LatentChannels = 24;

    /// <summary>The side of the squares that both directions work in.</summary>
    internal const int TileCells = 16;

    private const int RegisterTokens = 4, HeadDim = 64, AxisPairs = 8;
    private const float Overlap = 0.25f, Theta = 100f, Eps = 1e-5f;

    internal static readonly float[] PixelMean = [0.485f, 0.456f, 0.406f], PixelSpread = [0.229f, 0.224f, 0.225f];

    internal static readonly float[] LatentMean =
    [
        0.858090341091156f, -0.960659146308899f, 1.066164016723633f, -0.509032547473907f, -0.272758185863495f, -1.367541432380676f, -0.255325496196747f, -0.269075542688370f,
        -0.537684082984924f, -0.046409729868174f, 0.665737032890320f, 0.196901276707649f, -0.546060800552368f, -0.403534203767776f, -0.236830249428749f, 0.259284526109695f,
        -0.301339447498322f, 0.211341992020607f, -1.120684862136841f, 0.358193337917328f, -0.042251437902451f, 0.260482996702194f, 0.228640928864479f, 0.705603182315826f,
    ];

    internal static readonly float[] LatentSpread =
    [
        1.222377419471741f, 1.276726365089417f, 1.683177471160889f, 1.754945516586304f, 1.563621640205383f, 2.194143533706665f, 0.965313792228699f, 1.056988596916199f,
        0.841948926448822f, 0.772995293140411f, 1.895593762397766f, 0.946841835975647f, 0.799680948257446f, 0.449889004230499f, 0.719739973545075f, 0.693629324436188f,
        2.961095094680786f, 2.769419908523560f, 3.049618482589722f, 2.108805418014527f, 3.276226282119751f, 3.162735700607300f, 2.281681299209595f, 2.612784385681153f,
    ];

    private readonly CachedWeightReader _reader;
    private readonly GatedBlockShape _shape;
    private readonly IGatedBlocks _blocks;
    private readonly float[][] _modulation;

    public H3ImageDecoder(IWeightLoader weights, IComputeBackend? device = null)
    {
        const string blocks = "decoder.transformer_blocks";
        _reader = new CachedWeightReader(weights, "");
        if (!weights.Contains(blocks + ".0.scale1") || _reader.Get("decoder.proj_out.bias").Length != 3 * PixelsPerCell * PixelsPerCell)
            throw new InvalidDataException("Not MiniMax-H3-Image's converter (minimax_h3_image_vae). The one for H3's video does not fit.");
        int hidden = _reader.Get("decoder.x_embedder.bias").Length, count = 0;
        while (weights.Contains($"{blocks}.{count}.scale1")) count++;
        _shape = new GatedBlockShape(blocks, count, hidden, hidden / HeadDim, HeadDim, _reader.Get(blocks + ".0.ff.w1.bias").Length / 2, 2 * AxisPairs, Eps,
            ["attn.to_qkv"], "attn.to_out", ["ff.w1"], "ff.w2", NormQ: null, NormK: null, QkvByHead: true, Bias: true);
        _modulation = [.. Enumerable.Range(0, count).Select(Modulation)];
        _blocks = GatedBlocksOnDevice.FitsOn(device, weights, _shape) ? new GatedBlocksOnDevice(device!, weights, _shape) : new GatedBlocksOnProcessor(weights, _shape);

        float[] Modulation(int block)
        {
            var values = new float[6 * hidden];
            _reader.Get(_shape.Name(block, "scale1")).CopyTo(values, 2 * hidden);
            _reader.Get(_shape.Name(block, "scale2")).CopyTo(values, 5 * hidden);
            return _shape.Modulation(values, _reader.Get(_shape.Name(block, "norm1.weight")), _reader.Get(_shape.Name(block, "norm2.weight")));
        }
    }

    /// <param name="latent">[24, height, width], as the transformer has it.</param>
    /// <returns>Red, green, blue in 0..1 [3, 16 * height, 16 * width].</returns>
    public float[] Decode(float[] latent, int height, int width)
    {
        if (latent.Length != LatentChannels * height * width) throw new ArgumentException($"Latent has {latent.Length} values, expected {LatentChannels} x {height} x {width}.", nameof(latent));
        int tileHeight = Math.Min(TileCells, height), tileWidth = Math.Min(TileCells, width);
        var picture = new float[3 * height * width * PixelsPerCell * PixelsPerCell];
        foreach (var down in Tiles(height, tileHeight))
            foreach (var across in Tiles(width, tileWidth))
            {
                var tile = DecodeTile(latent, height, width, down.Start, across.Start, tileHeight, tileWidth);
                Blend(tile, 3, PixelsPerCell, tileHeight, tileWidth, picture, width, down, across);
            }
        TensorPrimitives.Clamp(picture, 0f, 1f, picture);
        return picture;
    }

    /// <summary>One stretch of cells, and how many it shares with the one before and the one after.</summary>
    internal readonly record struct Tile(int Start, int Before, int After);

    /// <summary>Tiles of one size along a side, about a quarter of which overlap, and never three at one place.</summary>
    internal static Tile[] Tiles(int side, int size)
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
    internal static float[] Fade(int size, int before, int after)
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

    /// <summary>Adds a tile to a whole of as many planes, faded where others overlap it.</summary>
    /// <param name="cell">How many values along a side make up one cell; the other sizes are in cells.</param>
    internal static void Blend(float[] tile, int planes, int cell, int tileHeight, int tileWidth, float[] whole, int width, Tile down, Tile across)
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

    private float[] DecodeTile(float[] latent, int height, int width, int top, int left, int rows, int columns)
    {
        int d = _shape.Hidden, cells = rows * columns, tokens = cells + RegisterTokens + 1;
        var values = new float[cells * LatentChannels];
        for (int c = 0; c < LatentChannels; c++)
            for (int i = 0; i < cells; i++)
                values[i * LatentChannels + c] = latent[(c * height + top + i / columns) * width + left + i % columns] * LatentSpread[c] + LatentMean[c];

        // After the picture's rows come four learnt ones and an empty one, which stand at no place.
        var x = new float[tokens * d];
        Affine("decoder.x_embedder", Affine("post_quant_conv", values, cells, LatentChannels, LatentChannels), cells, LatentChannels, d).CopyTo(x, 0);
        _reader.Get("decoder.register_tokens").CopyTo(x, cells * d);

        _blocks.Run(x, Rope(rows, columns, tokens), [new(0, tokens)], block => [_modulation[block]]);

        const int cell = PixelsPerCell;
        var normed = new float[x.Length];
        RowKernels.LayerNormRows(x, normed, tokens, d, _reader.Get("decoder.norm_out.weight"), _reader.Get("decoder.norm_out.bias"), Eps);
        var pixels = Affine("decoder.proj_out", normed.AsSpan(0, cells * d).ToArray(), cells, d, 3 * cell * cell);
        var picture = new float[pixels.Length];
        for (int i = 0; i < cells; i++)
            for (int channel = 0; channel < 3; channel++)
                for (int y = 0; y < cell; y++)
                {
                    var from = pixels.AsSpan(((i * 3 + channel) * cell + y) * cell, cell);
                    var to = picture.AsSpan(((channel * rows + i / columns) * cell + y) * columns * cell + i % columns * cell, cell);
                    for (int px = 0; px < cell; px++) to[px] = Math.Clamp(from[px] * PixelSpread[channel] + PixelMean[channel], 0f, 1f);
                }
        return picture;
    }

    /// <summary>A cell's place in the tile, from -1 to 1 on each side, times a full turn.</summary>
    private (float[] Cos, float[] Sin) Rope(int rows, int columns, int tokens) => _shape.Rope(tokens, (token, angles) =>
    {
        if (token >= rows * columns) return;
        ReadOnlySpan<float> place = [(token / columns + 0.5f) / rows, (token % columns + 0.5f) / columns];
        for (int axis = 0; axis < place.Length; axis++)
            for (int i = 0; i < AxisPairs; i++) angles[axis * AxisPairs + i] = (2f * place[axis] - 1f) * MathF.Tau / MathF.Pow(Theta, (float)i / AxisPairs);
    });

    private float[] Affine(string layer, float[] x, int rows, int inDim, int outDim) => DiffusionOps.Linear(x, _reader.Get(layer + ".weight"), _reader.Get(layer + ".bias"), rows, inDim, outDim);

    public void Dispose()
    {
        _blocks.Dispose();
        _reader.Clear();
    }
}
