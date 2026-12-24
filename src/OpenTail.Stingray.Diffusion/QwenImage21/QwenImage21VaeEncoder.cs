using System.Numerics.Tensors;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>Sizes of the Qwen-Image 2.1 encoder. The defaults are the released model's; tests use small ones.</summary>
public sealed record QwenImage21VaeEncoderParams
{
    /// <summary>Red, green, blue, transparency.</summary>
    public int InChannels { get; init; } = 4;

    public int LatentChannels { get; init; } = 64;

    /// <summary>Channels of the first layer and of each down stage's output.</summary>
    public int[] Dims { get; init; } = [96, 96, 192, 384, 768, 768];

    /// <summary>Whether a down stage would also halve the frames. With one frame it only changes how the shortcut groups channels.</summary>
    public bool[] TemporalDownsample { get; init; } = [false, true, true, true];

    public int ResBlocks { get; init; } = 2;
}

/// <summary>
/// The Qwen-Image 2.1 encoder for one picture: the way back of <see cref="QwenImage21VaeDecoder"/>, from the same file, on the processor.
/// Down stages add a weightless shortcut. The result is the distribution's mean, as the authors take it, so nothing is random.
/// Reference: diffusers autoencoder_kl_qwenimage21.py.
/// </summary>
public sealed class QwenImage21VaeEncoder(IWeightLoader weights, QwenImage21VaeEncoderParams? parameters = null)
{
    private readonly QwenImage21VaeLayers _layers = new(weights);
    private readonly QwenImage21VaeEncoderParams _p = parameters ?? new QwenImage21VaeEncoderParams();

    /// <summary>An opaque picture [3, height, width] in 0..1 as the transformer reads it: [64, height / 16, width / 16], normalised.</summary>
    public float[] Encode(float[] rgb, int height, int width)
    {
        int area = height * width;
        if (rgb.Length != 3 * area)
            throw new ArgumentException($"Picture has {rgb.Length} values, expected 3 x {height} x {width}.", nameof(rgb));
        var x = new float[4 * area];
        for (int i = 0; i < rgb.Length; i++) x[i] = rgb[i] * 2f - 1f;
        x.AsSpan(3 * area).Fill(1f); // opaque
        return QwenImage21VaeDecoder.Normalize(EncodeRaw(x, height, width));
    }

    /// <summary>The network's input [channels, h, w] in -1..1 to the mean of its latent, before normalising.</summary>
    public float[] EncodeRaw(float[] x, int h, int w)
    {
        int divisor = 1 << (_p.Dims.Length - 2);
        if (x.Length != _p.InChannels * h * w || h % divisor != 0 || w % divisor != 0)
            throw new ArgumentException($"Picture has {x.Length} values, expected {_p.InChannels} x {h} x {w} with sides divisible by {divisor}.", nameof(x));

        x = _layers.Conv(x, "encoder.conv1", _p.InChannels, _p.Dims[0], h, w, 3);
        for (int stage = 0; stage < _p.Dims.Length - 1; stage++)
        {
            int inCh = _p.Dims[stage], outCh = _p.Dims[stage + 1];
            bool halves = stage < _p.Dims.Length - 2; // the last stage keeps the size
            var input = x;
            for (int j = 0; j < _p.ResBlocks; j++)
                x = _layers.ResidualBlock(x, $"encoder.downsamples.{stage}.downsamples.{j}", j == 0 ? inCh : outCh, outCh, h, w);
            if (halves) x = _layers.Halve(x, $"encoder.downsamples.{stage}.downsamples.{_p.ResBlocks}.resample.1", outCh, h, w);
            var shortcut = halves ? Shortcut(input, inCh, outCh, _p.TemporalDownsample[stage] ? 2 : 1, h, w) : input;
            TensorPrimitives.Add(x, shortcut, x);
            if (halves) (h, w) = (h / 2, w / 2);
        }

        int last = _p.Dims[^1], c = _p.LatentChannels;
        x = _layers.Middle(x, "encoder.middle", last, h, w);
        x = _layers.Head(x, "encoder.head", last, 2 * c, h, w);
        // Means first, then the variances, which are not used.
        return _layers.Conv(x, "conv1", 2 * c, 2 * c, h, w, 1)[..(c * h * w)];
    }

    /// <summary>
    /// The weightless down shortcut: the (frame, row, column) places of a 2x2 square become channels, and each output channel is the average
    /// of a group of them. With <paramref name="frames"/> 2 the first frame is empty, as a single picture is padded in front.
    /// </summary>
    internal static float[] Shortcut(float[] x, int inCh, int outCh, int frames, int h, int w)
    {
        int factor = frames * 4, group = inCh * factor / outCh, outH = h / 2, outW = w / 2;
        var output = new float[outCh * outH * outW];
        for (int o = 0; o < outCh; o++)
            for (int member = o * group; member < (o + 1) * group; member++)
            {
                int channel = member / factor, place = member % factor;
                if (place / 4 != frames - 1) continue;
                int dy = place / 2 % 2, dx = place % 2;
                for (int row = 0; row < outH; row++)
                    for (int col = 0; col < outW; col++)
                        output[(o * outH + row) * outW + col] += x[(channel * h + 2 * row + dy) * w + 2 * col + dx] / group;
            }
        return output;
    }
}
