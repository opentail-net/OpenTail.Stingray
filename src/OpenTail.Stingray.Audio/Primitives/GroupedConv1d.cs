using System.Buffers;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// A convolution over time in groups of channels, with as many results as inputs and zeros beyond both ends ("same" padding of kernel / 2). Sounds are [time, channels].
/// Each group is one matrix product: a row holds the group's inputs under the kernel at one time.
/// </summary>
public sealed class GroupedConv1d : IDisposable
{
    /// <summary>Times per work item: 48 rows of 31 x 64 inputs are 381 KB, which one core's own cache holds.</summary>
    private const int Block = 48;

    private readonly PackedLinearF32[] _groups;
    private readonly int _kernel, _width;

    /// <param name="weight">As PyTorch stores it, [channels, channels / groups, kernel].</param>
    public GroupedConv1d(float[] weight, float[] bias, int groups, int kernel)
    {
        int channels = bias.Length;
        (_groups, _kernel, _width) = (new PackedLinearF32[groups], kernel, channels / groups);
        if (channels % groups != 0 || weight.Length != (long)channels * _width * kernel)
            throw new ArgumentException($"GroupedConv1d: {weight.Length} weights do not fit {channels} channels in {groups} groups with a kernel of {kernel}.");
        var rows = new float[_width * _width * kernel];
        for (int g = 0; g < groups; g++)
        {
            for (int o = 0; o < _width; o++)
                for (int c = 0; c < _width; c++)
                    for (int k = 0; k < kernel; k++)
                        rows[(o * kernel + k) * _width + c] = weight[((g * _width + o) * _width + c) * kernel + k];
            _groups[g] = new PackedLinearF32((float[])rows.Clone(), bias[(g * _width)..((g + 1) * _width)], _width, _width * kernel);
        }
    }

    public float[] Forward(float[] x, int t)
    {
        int channels = _groups.Length * _width, pad = _kernel / 2, inputs = _width * _kernel, blocks = (t + Block - 1) / Block;
        var y = new float[t * channels];
        Parallel.For(0, _groups.Length * blocks, task =>
        {
            int first = task % blocks * Block, rows = Math.Min(Block, t - first), from = task / blocks * _width;
            float[] seen = ArrayPool<float>.Shared.Rent((rows + _kernel) * _width), under = ArrayPool<float>.Shared.Rent(rows * inputs), result = ArrayPool<float>.Shared.Rent(rows * _width);
            // The group's inputs side by side in time, from pad before the first row on; each row of the product is a window of them.
            for (int i = 0; i < rows + _kernel - 1; i++)
            {
                int time = first - pad + i;
                var to = seen.AsSpan(i * _width, _width);
                if ((uint)time < (uint)t) x.AsSpan(time * channels + from, _width).CopyTo(to); else to.Clear();
            }
            for (int r = 0; r < rows; r++) seen.AsSpan(r * _width, inputs).CopyTo(under.AsSpan(r * inputs));
            _groups[task / blocks].ForwardSerial(under, result, rows);
            for (int r = 0; r < rows; r++) result.AsSpan(r * _width, _width).CopyTo(y.AsSpan((first + r) * channels + from));
            ArrayPool<float>.Shared.Return(seen);
            ArrayPool<float>.Shared.Return(under);
            ArrayPool<float>.Shared.Return(result);
        });
        return y;
    }

    public void Dispose()
    {
        foreach (var group in _groups) group.Dispose();
    }
}
