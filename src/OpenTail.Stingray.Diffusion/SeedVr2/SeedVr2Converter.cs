using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.SeedVr2;

/// <summary>
/// SeedVR2's converter between a picture and the form its transformer works in. It is a video converter: for a single picture it equals the one of Stable Diffusion once its kernels are
/// summed over time, apart from a layer that makes the four pixels of each enlargement. Large pictures go through it in tiles.
/// </summary>
internal static class SeedVr2Converter
{
    /// <summary>Pixels along a side of one place.</summary>
    public const int PixelsPerPlace = 8;

    private const float Scale = 0.9152f;

    /// <summary>Up to this many places a picture is converted whole; above, in tiles of so many along a side.</summary>
    private const int WholePlaces = 128 * 128, TilePlaces = 96;

    /// <param name="picture">[3, height, width], from 0 to 1, both sides divisible by 8.</param>
    /// <returns>[16, height / 8, width / 8].</returns>
    public static float[] Encode(SafetensorsLoader file, float[] picture, int height, int width, IComputeBackend? device)
    {
        using var encoder = new VaeEncoder(new SinglePictureWeights(file), device);
        return InTiles(height / PixelsPerPlace, width / PixelsPerPlace, picture, 3, PixelsPerPlace, SeedVr2Model.Channels, 1,
            (tile, rows, columns) => encoder.Encode(tile, rows * PixelsPerPlace, columns * PixelsPerPlace, SeedVr2Model.Channels, scaleOverride: Scale));
    }

    /// <summary>The way back.</summary>
    public static float[] Decode(SafetensorsLoader file, float[] latent, int height, int width, IComputeBackend? device)
    {
        using var decoder = new VaeDecoder(new SinglePictureWeights(file), device, ownsLoader: false);
        return InTiles(height, width, latent, SeedVr2Model.Channels, 1, 3, PixelsPerPlace, (tile, rows, columns) => decoder.Decode(tile, rows, columns, 1f / Scale, 0f));
    }

    /// <param name="height">In places, like all sizes here.</param>
    /// <param name="cell">Values along a side of one place in <paramref name="whole"/>.</param>
    private static float[] InTiles(int height, int width, float[] whole, int planes, int cell, int resultPlanes, int resultCell, Func<float[], int, int, float[]> convert)
    {
        if (height * width <= WholePlaces) return convert(whole, height, width);
        int rows = Math.Min(TilePlaces, height), columns = Math.Min(TilePlaces, width);
        var result = new float[resultPlanes * height * width * resultCell * resultCell];
        foreach (var down in PictureTiles.Along(height, rows))
            foreach (var across in PictureTiles.Along(width, columns))
                PictureTiles.Blend(convert(PictureTiles.Cut(whole, planes, cell, width, down.Start, across.Start, rows, columns), rows, columns), resultPlanes, resultCell, rows, columns, result, width, down, across);
        return result;
    }

    /// <summary>The converter's file as a single picture needs it.</summary>
    private sealed class SinglePictureWeights(SafetensorsLoader file) : IWeightLoader
    {
        /// <summary>Doubles both sides, and in the first two stages the pictures of a video too.</summary>
        private const string Expand = ".upscale_conv.";

        private const int KernelSide = 3;

        public bool Contains(string name) => file.Contains(name);

        public float[] ReadF32(string name)
        {
            var values = file.ReadF32(name);
            if (name.Contains(Expand, StringComparison.Ordinal)) return OfFirstPicture(name, values);
            return file.GetShape(name) is [_, _, > 1 and var steps, KernelSide, KernelSide] ? SummedOverTime(values, steps) : values;
        }

        /// <summary>A single picture stands still: every step in time sees the same values, so their kernels add up.</summary>
        private static float[] SummedOverTime(float[] values, int steps)
        {
            const int kernel = KernelSide * KernelSide;
            var summed = new float[values.Length / steps];
            for (int pair = 0; pair < summed.Length / kernel; pair++)
                for (int step = 0; step < steps; step++)
                {
                    var to = summed.AsSpan(pair * kernel, kernel);
                    System.Numerics.Tensors.TensorPrimitives.Add(to, values.AsSpan((pair * steps + step) * kernel, kernel), to);
                }
            return summed;
        }

        /// <summary>
        /// The layer's results are stored by row, column and picture of the enlargement, then by channel. A single picture needs the first picture's, by channel, then row and column.
        /// </summary>
        private float[] OfFirstPicture(string name, float[] values)
        {
            string layer = name[..name.LastIndexOf('.')];
            int channels = file.ReadF32(layer[..(layer.LastIndexOf('.') + 1)] + "conv.bias").Length;
            int stored = file.ReadF32(layer + ".bias").Length, pictures = stored / (4 * channels), width = values.Length / stored;
            var picked = new float[4 * channels * width];
            for (int channel = 0; channel < channels; channel++)
                for (int corner = 0; corner < 4; corner++)
                    values.AsSpan((corner * pictures * channels + channel) * width, width).CopyTo(picked.AsSpan((channel * 4 + corner) * width));
            return picked;
        }

        public unsafe bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return false;
        }

        public void ReleasePages() => file.ReleasePages();

        public void Dispose() { }   // the file is the caller's
    }
}
