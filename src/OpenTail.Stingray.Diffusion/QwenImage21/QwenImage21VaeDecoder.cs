using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>Sizes of the Qwen-Image 2.1 decoder. The defaults are the released model's; tests use small ones.</summary>
public sealed record QwenImage21VaeParams
{
    public int LatentChannels { get; init; } = 64;

    /// <summary>Channels of the first layer and of each up stage's output.</summary>
    public int[] Dims { get; init; } = [1152, 1152, 1152, 576, 288, 144];

    /// <summary>Whether an up stage would also double the frames. With one frame it only changes how the shortcut groups channels.</summary>
    public bool[] TemporalUpsample { get; init; } = [true, true, true, false];

    public int ResBlocks { get; init; } = 3;
    public int OutChannels { get; init; } = 4;
}

/// <summary>
/// The Qwen-Image 2.1 decoder for one picture: a Wan-family decoder whose up stages add a weightless shortcut, with 2D kernels,
/// 16 pixels per latent and four output channels (red, green, blue, transparency). The time convolutions of the file are not used
/// for a single frame. Tensor names are those of qwen_image_2.1_vae_bf16.safetensors.
/// Reference: diffusers autoencoder_kl_qwenimage21.py and stable-diffusion.cpp wan_vae.hpp.
/// </summary>
public sealed class QwenImage21VaeDecoder
{
    private static readonly float[] LatentsMean =
    [
        0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f, 1.8873f, -1.7177f, -0.651f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
        2.021f, 0.0472f, 0.932f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f, -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
        -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f, -1.0914f, -1.9435f, -0.2784f, -1.368f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
        -2.0595f, 1.096f, -1.326f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f, 0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f,
    ];

    private static readonly float[] LatentsStd =
    [
        3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.791f, 3.0785f, 3.65f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.732f, 5.0756f,
        3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f, 3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.283f, 3.5694f, 4.2467f,
        3.9037f, 3.2947f, 5.077f, 3.5075f, 3.27f, 3.4767f, 2.8063f, 5.1125f, 3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
        3.9624f, 4.0168f, 3.5643f, 4.055f, 5.5614f, 4.2963f, 4.408f, 3.4959f, 3.8747f, 3.7608f, 3.5735f, 3.149f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
    ];

    private readonly IWeightLoader _weights;
    private readonly QwenImage21VaeParams _p;
    private readonly IComputeBackend? _device;

    /// <param name="device">Decodes on this graphics device if the picture fits on it; else, or without one, on the processor.</param>
    public QwenImage21VaeDecoder(IWeightLoader weights, QwenImage21VaeParams? parameters = null, IComputeBackend? device = null)
    {
        _weights = weights;
        _device = device;
        _p = parameters ?? new QwenImage21VaeParams();
    }

    /// <summary>The transformer's latent as the decoder reads it: times each channel's deviation plus its mean.</summary>
    public static float[] Denormalize(float[] latent)
    {
        int spatial = latent.Length / LatentsMean.Length;
        var z = new float[latent.Length];
        for (int i = 0; i < latent.Length; i++) z[i] = latent[i] * LatentsStd[i / spatial] + LatentsMean[i / spatial];
        return z;
    }

    /// <summary>The transformer's latent [64, h, w] to pixels [4, 16h, 16w] in 0..1.</summary>
    public float[] Decode(float[] latent, int latentHeight, int latentWidth)
    {
        var x = DecodeRaw(Denormalize(latent), latentHeight, latentWidth);
        for (int i = 0; i < x.Length; i++) x[i] = Math.Clamp((x[i] + 1f) * 0.5f, 0f, 1f);
        return x;
    }

    /// <summary>A decoder latent (already denormalised) to the network's output, before clamping.</summary>
    public float[] DecodeRaw(float[] z, int h, int w)
    {
        int c = _p.LatentChannels;
        if (z.Length != c * h * w)
            throw new ArgumentException($"Latent has {z.Length} values, expected {c} x {h} x {w}.", nameof(z));
        var stages = Stages();
        if (Wan.WanConverterOnDevice.RunsOn(_device, stages, h, w))
            return Wan.WanConverterOnDevice.Decode(_device!, Read, z, c, _p.Dims[0], stages, _p.OutChannels, h, w);

        var x = Conv(z, "conv2", c, c, h, w, 1);
        x = Conv(x, "decoder.conv1", c, _p.Dims[0], h, w, 3);
        int ch = _p.Dims[0];
        x = ResidualBlock(x, "decoder.middle.0", ch, ch, h, w);
        x = AttentionBlock(x, "decoder.middle.1", ch, h, w);
        x = ResidualBlock(x, "decoder.middle.2", ch, ch, h, w);

        for (int stage = 0; stage < _p.Dims.Length - 1; stage++)
        {
            int inCh = _p.Dims[stage], outCh = _p.Dims[stage + 1];
            var input = x;
            for (int j = 0; j < _p.ResBlocks; j++)
                x = ResidualBlock(x, $"decoder.upsamples.{stage}.upsamples.{j}", j == 0 ? inCh : outCh, outCh, h, w);
            if (stage == _p.Dims.Length - 2) continue; // the last stage keeps the size

            var doubled = DiffusionOps.Upsample2x(x, 1, outCh, h, w);
            x = Conv(doubled, $"decoder.upsamples.{stage}.upsamples.{_p.ResBlocks}.resample.1", outCh, outCh, 2 * h, 2 * w, 3);
            TensorPrimitives.Add(x, Shortcut(input, inCh, outCh, _p.TemporalUpsample[stage] ? 2 : 1, h, w), x);
            h *= 2;
            w *= 2;
        }

        int last = _p.Dims[^1];
        x = RmsNorm(x, "decoder.head.0", last, h, w);
        DiffusionOps.SiluInPlace(x);
        return Conv(x, "decoder.head.2", last, _p.OutChannels, h, w, 3);
    }

    /// <summary>The same stages as <see cref="DecodeRaw"/> walks through, for the graphics device.</summary>
    private Wan.WanConverterOnDevice.Stage[] Stages()
    {
        var stages = new Wan.WanConverterOnDevice.Stage[_p.Dims.Length - 1];
        for (int stage = 0; stage < stages.Length; stage++)
        {
            int inCh = _p.Dims[stage], outCh = _p.Dims[stage + 1];
            string[] blocks = [.. Enumerable.Range(0, _p.ResBlocks).Select(j => $"decoder.upsamples.{stage}.upsamples.{j}")];
            stages[stage] = stage == stages.Length - 1
                ? new(blocks, inCh, outCh, null, outCh, 0)
                : new(blocks, inCh, outCh, $"decoder.upsamples.{stage}.upsamples.{_p.ResBlocks}.resample.1", outCh, _p.TemporalUpsample[stage] ? 2 : 1);
        }
        return stages;
    }

    /// <summary>
    /// The weightless up shortcut: every input channel is repeated, and the copies are dealt out as (frame, row, column) places of an
    /// output channel. One input frame keeps only the last of the <paramref name="frames"/> frames.
    /// </summary>
    internal static float[] Shortcut(float[] x, int inCh, int outCh, int frames, int h, int w)
    {
        int repeats = outCh * frames * 4 / inCh, spatial = h * w;
        var output = new float[outCh * spatial * 4];
        for (int o = 0; o < outCh; o++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++)
                {
                    int source = (o * frames * 4 + (frames - 1) * 4 + dy * 2 + dx) / repeats;
                    for (int y = 0; y < h; y++)
                        for (int col = 0; col < w; col++)
                            output[(o * 2 * h + 2 * y + dy) * 2 * w + 2 * col + dx] = x[source * spatial + y * w + col];
                }
        return output;
    }

    private float[] ResidualBlock(float[] x, string prefix, int inCh, int outCh, int h, int w)
    {
        var shortcut = inCh == outCh ? x : Conv(x, prefix + ".shortcut", inCh, outCh, h, w, 1);
        var y = RmsNorm(x, prefix + ".residual.0", inCh, h, w);
        DiffusionOps.SiluInPlace(y);
        y = Conv(y, prefix + ".residual.2", inCh, outCh, h, w, 3);
        y = RmsNorm(y, prefix + ".residual.3", outCh, h, w);
        DiffusionOps.SiluInPlace(y);
        y = Conv(y, prefix + ".residual.6", outCh, outCh, h, w, 3);
        TensorPrimitives.Add(y, shortcut, y);
        return y;
    }

    /// <summary>One-head attention over the picture's positions.</summary>
    private float[] AttentionBlock(float[] x, string prefix, int ch, int h, int w)
    {
        var qkv = Conv(RmsNorm(x, prefix + ".norm", ch, h, w), prefix + ".to_qkv", ch, 3 * ch, h, w, 1);
        var planes = Wan.WanVaeDecoder3D.AttendPositions(qkv, ch, h * w);
        var output = Conv(planes, prefix + ".proj", ch, ch, h, w, 1);
        TensorPrimitives.Add(output, x, output);
        return output;
    }

    private float[] RmsNorm(float[] x, string prefix, int ch, int h, int w) =>
        Wan.WanVaeDecoder3D.ChannelRmsNorm(x, Read(prefix + ".gamma", ch), ch, 1, h, w, 1e-12f);

    private float[] Conv(float[] x, string prefix, int inCh, int outCh, int h, int w, int kernel) =>
        DiffusionOps.Conv2D(x, Read(prefix + ".weight", outCh * inCh * kernel * kernel), Read(prefix + ".bias", outCh),
            1, inCh, h, w, outCh, kernel, kernel, 1, kernel / 2);

    // Read for each use: the file is mapped and small beside the pictures' activations.
    private float[] Read(string name, int length)
    {
        if (!_weights.Contains(name))
            throw new InvalidOperationException($"Qwen-Image 2.1 decoder tensor not found: '{name}'.");
        var data = _weights.ReadF32(name);
        return data.Length == length ? data
            : throw new InvalidOperationException($"Qwen-Image 2.1 decoder tensor '{name}' has {data.Length} values, expected {length}.");
    }
}
