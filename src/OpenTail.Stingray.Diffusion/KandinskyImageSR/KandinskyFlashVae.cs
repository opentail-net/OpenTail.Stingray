namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>
/// Planar FLUX VAE passes for a padded Flash image. Both grids use pixel coordinates, even
/// when the input is a latent. Follows kandinsky_image_sr/fast.py vae_pass at f8119222.
/// </summary>
internal static class KandinskyFlashVae
{
    private const int LatentStride = 8;
    private const int LatentChannels = 16;
    private const int RgbChannels = 3;
    private const float ScalingFactor = 0.3611f;

    internal static float[] Encode(VaeEncoder encoder, float[] rgb, int height, int width, int tileSide, double overlap) =>
        RunPass(rgb, height, width, tileSide, overlap, encode: true,
            (tile, h, w) => encoder.Encode(tile, h, w, latentChannels: LatentChannels, scaleOverride: ScalingFactor));

    // The upstream AutoencoderKL path uses scale only. The generic FLUX decoder defaults to a nonzero shift.
    internal static float[] Decode(VaeDecoder decoder, float[] latent, int latentHeight, int latentWidth, int tileSide, double overlap) =>
        RunPass(latent, latentHeight, latentWidth, tileSide, overlap, encode: false,
            (tile, h, w) => decoder.Decode(tile, h, w, scaleOverride: 1f / ScalingFactor, shiftOverride: 0f));

    /// <summary>
    /// Runs one tile at a time. The transform takes planar input in its native dimensions
    /// and returns a planar tile at the opposite scale. Its input buffer is reused.
    /// </summary>
    internal static float[] RunPass(float[] input, int height, int width, int tileSide, double overlap,
        bool encode, Func<float[], int, int, float[]> transform)
    {
        int src = encode ? 1 : LatentStride;
        int dst = encode ? LatentStride : 1;
        int inChannels = encode ? RgbChannels : LatentChannels;
        int outChannels = encode ? LatentChannels : RgbChannels;
        int pixelHeight = checked(height * src);
        int pixelWidth = checked(width * src);
        if (height <= 0 || pixelHeight % 16 != 0)
            throw new ArgumentOutOfRangeException(nameof(height), "Padded height must be a positive multiple of 16 pixels.");
        if (width <= 0 || pixelWidth % 16 != 0)
            throw new ArgumentOutOfRangeException(nameof(width), "Padded width must be a positive multiple of 16 pixels.");
        if (tileSide <= 0 || tileSide % 16 != 0)
            throw new ArgumentOutOfRangeException(nameof(tileSide), "Tile side must be a positive multiple of 16 pixels.");
        if (input.Length != checked(inChannels * height * width))
            throw new ArgumentException("Input shape does not match the VAE pass.", nameof(input));

        var rows = KandinskyImageSrTiling.ResolveGrid(pixelHeight, tileSide, overlap);
        var columns = KandinskyImageSrTiling.ResolveGrid(pixelWidth, tileSide, overlap);
        int inH = rows.TileLength / src, inW = columns.TileLength / src;
        int outH = rows.TileLength / dst, outW = columns.TileLength / dst;
        int tileOutputLength = checked(outChannels * outH * outW);
        float[] TransformTile(float[] data)
        {
            float[] result = transform(data, inH, inW);
            if (result.Length != tileOutputLength)
                throw new InvalidDataException($"VAE tile returned {result.Length} values, expected {tileOutputLength}.");
            return result;
        }

        if (rows.Positions.Length == 1 && columns.Positions.Length == 1)
            return TransformTile(input);

        int outputWidth = pixelWidth / dst;
        int plane = checked(pixelHeight / dst * outputWidth);
        var output = new float[checked(outChannels * plane)];
        var weights = new float[plane];
        var tile = new float[checked(inChannels * inH * inW)];
        foreach (int y in rows.Positions)
        foreach (int x in columns.Positions)
        {
            for (int c = 0; c < inChannels; c++)
            for (int row = 0; row < inH; row++)
            {
                int source = (c * height + y / src + row) * width + x / src;
                Array.Copy(input, source, tile, (c * inH + row) * inW, inW);
            }

            float[] transformed = TransformTile(tile);
            float[] window = KandinskyImageSrTiling.CreateBoundaryAwareWindow(outH, outW,
                top: y == 0, bottom: y + rows.TileLength == pixelHeight,
                left: x == 0, right: x + columns.TileLength == pixelWidth);
            for (int row = 0; row < outH; row++)
            {
                int target = (y / dst + row) * outputWidth + x / dst;
                int local = row * outW;
                for (int col = 0; col < outW; col++)
                    weights[target + col] += window[local + col];
                for (int c = 0; c < outChannels; c++)
                {
                    int source = c * outH * outW + local;
                    int destination = c * plane + target;
                    for (int col = 0; col < outW; col++)
                        output[destination + col] += transformed[source + col] * window[local + col];
                }
            }
        }

        for (int c = 0; c < outChannels; c++)
        for (int i = 0; i < plane; i++)
            output[c * plane + i] /= MathF.Max(weights[i], 1e-8f);
        return output;
    }
}
