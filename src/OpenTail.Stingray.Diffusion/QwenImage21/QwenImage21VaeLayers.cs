using System.Numerics.Tensors;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>The layers that both halves of the Qwen-Image 2.1 converter are made of, for one picture on the processor.</summary>
internal sealed class QwenImage21VaeLayers(IWeightLoader weights)
{
    public float[] ResidualBlock(float[] x, string prefix, int inCh, int outCh, int h, int w)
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
    public float[] AttentionBlock(float[] x, string prefix, int ch, int h, int w)
    {
        var qkv = Conv(RmsNorm(x, prefix + ".norm", ch, h, w), prefix + ".to_qkv", ch, 3 * ch, h, w, 1);
        var planes = Wan.WanVaeDecoder3D.AttendPositions(qkv, ch, h * w);
        var output = Conv(planes, prefix + ".proj", ch, ch, h, w, 1);
        TensorPrimitives.Add(output, x, output);
        return output;
    }

    /// <summary>The three blocks at the converter's smallest size.</summary>
    public float[] Middle(float[] x, string prefix, int ch, int h, int w)
    {
        x = ResidualBlock(x, prefix + ".0", ch, ch, h, w);
        x = AttentionBlock(x, prefix + ".1", ch, h, w);
        return ResidualBlock(x, prefix + ".2", ch, ch, h, w);
    }

    /// <summary>The last norm and convolution.</summary>
    public float[] Head(float[] x, string prefix, int inCh, int outCh, int h, int w)
    {
        x = RmsNorm(x, prefix + ".0", inCh, h, w);
        DiffusionOps.SiluInPlace(x);
        return Conv(x, prefix + ".2", inCh, outCh, h, w, 3);
    }

    public float[] Conv(float[] x, string prefix, int inCh, int outCh, int h, int w, int kernel) =>
        DiffusionOps.Conv2D(x, Read(prefix + ".weight", outCh * inCh * kernel * kernel), Read(prefix + ".bias", outCh),
            1, inCh, h, w, outCh, kernel, kernel, 1, kernel / 2);

    /// <summary>Half the size: a 3x3 convolution with stride 2, padded at the right and the bottom only.</summary>
    public float[] Halve(float[] x, string prefix, int ch, int h, int w) =>
        DiffusionOps.Conv2D(DiffusionOps.PadRightAndBottom(x, ch, h, w), Read(prefix + ".weight", ch * ch * 9), Read(prefix + ".bias", ch),
            1, ch, h + 1, w + 1, ch, 3, 3, 2, 0);

    private float[] RmsNorm(float[] x, string prefix, int ch, int h, int w) =>
        Wan.WanVaeDecoder3D.ChannelRmsNorm(x, Read(prefix + ".gamma", ch), ch, 1, h, w, 1e-12f);

    // Read for each use: the file is mapped and small beside the pictures' activations.
    public float[] Read(string name, int length)
    {
        if (!weights.Contains(name))
            throw new InvalidOperationException($"Qwen-Image 2.1 converter tensor not found: '{name}'.");
        var data = weights.ReadF32(name);
        return data.Length == length ? data
            : throw new InvalidOperationException($"Qwen-Image 2.1 converter tensor '{name}' has {data.Length} values, expected {length}.");
    }
}
