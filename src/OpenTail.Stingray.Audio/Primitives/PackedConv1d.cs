using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// A convolution along time with stride 1 and an output as long as its input, whose weights are packed once, in place of the array they came from. <see cref="HifiGanKernels"/> packs them in
/// every call, which costs more than the product itself when there are a thousand channels and a few hundred times.
/// </summary>
public sealed class PackedConv1d
{
    private readonly PackedLinearF32 _layer;
    private readonly int _kernel, _dilation;

    public int Inputs => _layer.InDim / _kernel;
    public int Outputs => _layer.OutDim;

    /// <param name="weight">[output, input, tap].</param>
    public PackedConv1d(float[] weight, float[]? bias, int outputs, int kernel, int dilation = 1)
    {
        (_kernel, _dilation) = (kernel, dilation);
        _layer = new(TapsFirst(weight, outputs, kernel), bias, outputs, weight.Length / outputs);
    }

    /// <summary>[channel, time] to [channel, time].</summary>
    public float[] Forward(float[] x, int t)
    {
        var output = new float[Outputs * t];
        HifiGanKernels.Conv1dInBlocks(x, Inputs, t, Outputs, _kernel, 1, _dilation, _dilation * (_kernel - 1) / 2, t, output, (patches, y, m) => _layer.ForwardSerial(patches, y, m));
        return output;
    }

    /// <summary>Weights [output, input, tap] as [output, tap, input], for a product with the inputs of one time after the other.</summary>
    internal static float[] TapsFirst(float[] weight, int outputs, int kernel)
    {
        if (kernel == 1) return weight;
        int inputs = weight.Length / outputs / kernel;
        var turned = new float[weight.Length];
        for (int o = 0, of = 0; o < outputs; o++, of += inputs * kernel)
            for (int i = 0; i < inputs; i++)
                for (int tap = 0; tap < kernel; tap++) turned[of + tap * inputs + i] = weight[of + i * kernel + tap];
        return turned;
    }
}
