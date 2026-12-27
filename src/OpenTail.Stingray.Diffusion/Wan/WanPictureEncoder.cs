using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>
/// The way back of <see cref="WanVaeDecoder3D"/> for the picture a clip starts from, for Wan 2.2 5B and on the processor. For a single picture the encoder is built like Qwen-Image 2.1's,
/// in other sizes. Its result is the distribution's mean, as the reference takes it, so nothing is random.
/// </summary>
public sealed class WanPictureEncoder(IWeightLoader weights)
{
    private static readonly QwenImage21VaeEncoderParams s_sizes = new()
    {
        InChannels = 12, LatentChannels = 48, Dims = [160, 160, 320, 640, 640], TemporalDownsample = [false, true, true], ResBlocks = 2,
    };

    /// <summary>A picture [3, height, width] in 0..1, its sides divisible by 16, as the transformer reads it: [48, height / 16, width / 16].</summary>
    public float[] Encode(float[] rgb, int height, int width)
    {
        if (rgb.Length != 3 * height * width || height % 16 != 0 || width % 16 != 0)
            throw new ArgumentException($"Picture has {rgb.Length} values, expected 3 x {height} x {width} with sides divisible by 16.", nameof(rgb));
        var x = WanVaeDecoder3D.ToSquares(rgb, height, width);
        for (int i = 0; i < x.Length; i++) x[i] = x[i] * 2f - 1f;
        return WanVaeDecoder3D.Normalize22(new QwenImage21VaeEncoder(weights, s_sizes).EncodeRaw(x, height / 2, width / 2));
    }
}
