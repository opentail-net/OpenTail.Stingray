using System.Numerics.Tensors;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.MiniMaxH3Image;

/// <summary>
/// MiniMax-H3-Image's converter from picture to latent, on the processor: H3's convolutions for video, on a single frame. The frames before it count as empty, so only the
/// last of a kernel's three moments has a part. A picture larger than 256x256 is read in the same overlapping squares that <see cref="H3ImageDecoder"/> draws.
/// Reference: stable-diffusion.cpp src/model/vae/minimax_h3_vae.hpp and ComfyUI comfy/ldm/minimax/vae.py.
/// </summary>
public sealed class H3ImageEncoder
{
    private const int LatentChannels = H3ImageDecoder.LatentChannels, PixelsPerCell = H3ImageDecoder.PixelsPerCell, NormGroups = 32, SampleSeed = 42;
    private const float NormEps = 1e-6f;

    private readonly CachedWeightReader _reader;
    private readonly IWeightLoader _weights;
    private readonly Dictionary<string, float[]> _kernels = [];

    public H3ImageEncoder(IWeightLoader weights) => (_weights, _reader) = (weights, new CachedWeightReader(weights, ""));

    /// <summary>A picture's latent as the transformer has it. The model learnt from draws around the converter's estimate, so this is one, always the same for a picture.</summary>
    /// <param name="picture">Red, green, blue in 0..1 [3, 16 * height, 16 * width].</param>
    /// <returns>[24, height, width].</returns>
    public float[] Encode(float[] picture, int height, int width)
    {
        var (latent, spread) = Estimate(picture, height, width);
        var noise = EulerFlowScheduler.SampleNoise(latent.Length, SampleSeed);
        for (int i = 0; i < latent.Length; i++) latent[i] += spread[i] * noise[i];
        return latent;
    }

    /// <summary>What the converter takes the latent to be, and how sure it is of each value, both in the transformer's units.</summary>
    internal (float[] Mean, float[] Spread) Estimate(float[] picture, int height, int width)
    {
        const int cell = PixelsPerCell;
        if (picture.Length != 3 * height * width * cell * cell)
            throw new ArgumentException($"The picture has {picture.Length} values, expected 3 x {height * cell} x {width * cell}.", nameof(picture));
        int tileHeight = Math.Min(H3ImageDecoder.TileCells, height), tileWidth = Math.Min(H3ImageDecoder.TileCells, width);
        var all = new float[2 * LatentChannels * height * width];
        foreach (var down in H3ImageDecoder.Tiles(height, tileHeight))
            foreach (var across in H3ImageDecoder.Tiles(width, tileWidth))
                H3ImageDecoder.Blend(EncodeTile(picture, height, width, down.Start, across.Start, tileHeight, tileWidth), 2 * LatentChannels, 1, tileHeight, tileWidth, all, width, down, across);

        int plane = height * width, half = all.Length / 2;
        float[] mean = all[..half], spread = all[half..];
        for (int i = 0; i < half; i++)
        {
            float unit = H3ImageDecoder.LatentSpread[i / plane];
            mean[i] = (mean[i] - H3ImageDecoder.LatentMean[i / plane]) / unit;
            spread[i] = MathF.Exp(0.5f * Math.Clamp(spread[i], -30f, 20f)) / unit;
        }
        return (mean, spread);
    }

    private float[] EncodeTile(float[] picture, int height, int width, int top, int left, int rows, int columns)
    {
        const int cell = PixelsPerCell;
        int h = rows * cell, w = columns * cell, wide = width * cell, plane = height * cell * wide;
        var x = new float[3 * h * w];
        for (int i = 0; i < x.Length; i++)
        {
            int channel = i / (h * w), row = i / w % h;
            x[i] = (picture[channel * plane + (top * cell + row) * wide + left * cell + i % w] - H3ImageDecoder.PixelMean[channel]) / H3ImageDecoder.PixelSpread[channel];
        }

        x = Conv("encoder.conv_in", x, h, w);
        for (int level = 0; _weights.Contains($"encoder.down.{level}.block.0.conv1.weight"); level++)
        {
            for (int block = 0; _weights.Contains($"encoder.down.{level}.block.{block}.conv1.weight"); block++)
                x = Residual($"encoder.down.{level}.block.{block}", x, h, w);
            string halve = $"encoder.down.{level}.downsample.conv";
            if (!_weights.Contains(halve + ".weight")) continue;
            x = Conv(halve, x, h, w, stride: 2);
            (h, w) = (h / 2, w / 2);
        }
        if ((h, w) != (rows, columns)) throw new InvalidDataException($"MiniMax-H3-Image's converter made {w}x{h} cells of {columns}x{rows}.");
        return Conv("quant_conv", NormedConv("encoder.norm_out", "encoder.conv_out", x, h, w), h, w);
    }

    private float[] Residual(string prefix, float[] x, int h, int w)
    {
        var y = NormedConv($"{prefix}.norm2", $"{prefix}.conv2", NormedConv($"{prefix}.norm1", $"{prefix}.conv1", (float[])x.Clone(), h, w), h, w);
        if (_weights.Contains($"{prefix}.nin_shortcut.weight")) x = Conv($"{prefix}.nin_shortcut", x, h, w);
        TensorPrimitives.Add(y, x, y);
        return y;
    }

    /// <summary>The norm, SiLU and a convolution. <paramref name="x"/> is overwritten.</summary>
    private float[] NormedConv(string norm, string conv, float[] x, int h, int w)
    {
        DiffusionOps.GroupNorm(x, _reader.Get(norm + ".weight"), _reader.Get(norm + ".bias"), 1, x.Length / (h * w), h, w, NormGroups, NormEps);
        DiffusionOps.SiluInPlace(x);
        return Conv(conv, x, h, w);
    }

    /// <summary>A convolution of 1x1, or one of 3x3 that sees the picture mirrored beyond its edges: on all sides, or below and to the right when it halves the picture.</summary>
    private float[] Conv(string layer, float[] x, int h, int w, int stride = 1)
    {
        var bias = _reader.Get(layer + ".bias");
        int from = x.Length / (h * w), to = bias.Length;
        var kernel = Kernel(layer, from * to);
        if (kernel.Length == from * to) return DiffusionOps.Conv2D(x, kernel, bias, 1, from, h, w, to, 1, 1, padding: 0);
        int before = stride == 1 ? 1 : 0;
        return DiffusionOps.Conv2D(Mirrored(x, from, h, w, before), kernel, bias, 1, from, h + before + 1, w + before + 1, to, 3, 3, stride, padding: 0);
    }

    /// <summary>A layer's kernel for the frame itself: the last of its three moments [to, from, 3, 3], or all of a 1x1 one.</summary>
    private float[] Kernel(string layer, int pairs)
    {
        if (_kernels.TryGetValue(layer, out var kept)) return kept;
        var all = _weights.ReadF32(layer + ".weight");
        if (all.Length == pairs) return _kernels[layer] = all;
        const int moment = 9, moments = 3;
        var last = new float[pairs * moment];
        for (int i = 0; i < pairs; i++) all.AsSpan((i * moments + moments - 1) * moment, moment).CopyTo(last.AsSpan(i * moment));
        return _kernels[layer] = last;
    }

    /// <summary>Every plane [planes, h, w] with <paramref name="before"/> more rows and columns before it and one after it, which repeat it as a mirror on its edge would.</summary>
    internal static float[] Mirrored(float[] x, int planes, int h, int w, int before)
    {
        int rows = h + before + 1, columns = w + before + 1;
        var padded = new float[planes * rows * columns];
        DiffusionParallel.For(0, planes, plane =>
        {
            for (int row = 0; row < rows; row++)
            {
                var from = x.AsSpan((plane * h + Inside(row - before, h)) * w, w);
                var to = padded.AsSpan((plane * rows + row) * columns, columns);
                from.CopyTo(to[before..]);
                if (before > 0) to[0] = from[1];
                to[^1] = from[w - 2];
            }
        });
        return padded;

        static int Inside(int at, int size) => at < 0 ? -at : at >= size ? 2 * size - 2 - at : at;
    }
}
