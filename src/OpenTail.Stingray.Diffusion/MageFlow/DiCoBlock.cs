using System.Numerics.Tensors;

namespace OpenTail.Stingray.Diffusion.MageFlow;

/// <summary>
/// The convolution block of the Mage converter, over rows of cells [h * w, width]: a 1x1, a 3x3 (each channel on its own) and a 1x1 convolution with every channel
/// weighed by its mean over the picture in between, then a two-layer network for each cell.
/// </summary>
/// <remarks>Reference: ComfyUI ldm/mage_flow/vae.py (DiCoBlock, EncoderDiCoBlock).</remarks>
internal sealed class DiCoBlock
{
    private readonly int _width;
    private readonly (float[] Scale, float[] Shift) _norm1, _norm2;
    private readonly (float[] Weight, float[] Bias) _conv1, _spatial, _weigh, _conv3, _conv4, _conv5;

    /// <param name="time">
    /// The time after its activation: the block then takes its norms' scales and shifts, and the strength of its two halves, from that. Null when it has learned norms.
    /// The converter only ever runs at time 0, so all of it is worked into the weights here.
    /// </param>
    public DiCoBlock(IWeightLoader file, string prefix, int width, float[]? time)
    {
        _width = width;
        _conv1 = Read("conv1");
        _spatial = Read("conv2");
        _weigh = Read("ca.1");
        _conv3 = Read("conv3");
        _conv4 = Read("conv4");
        _conv5 = Read("conv5");
        _spatial.Weight = ByPosition(_spatial.Weight, width);
        if (time is null)
        {
            (_norm1, _norm2) = (Read("norm1"), Read("norm2"));
            return;
        }
        var change = Read("adaLN_modulation.1");
        var parts = DiffusionOps.Linear(time, change.Weight, change.Bias, 1, width, 6 * width);
        float[] Part(int n) => parts[(n * width)..((n + 1) * width)];
        _norm1 = (Array.ConvertAll(Part(1), s => 1f + s), Part(0));
        _norm2 = (Array.ConvertAll(Part(4), s => 1f + s), Part(3));
        ScaleOutputs(_conv3, Part(2));
        ScaleOutputs(_conv5, Part(5));

        (float[] Weight, float[] Bias) Read(string name) => (file.ReadF32($"{prefix}.{name}.weight"), file.ReadF32($"{prefix}.{name}.bias"));
    }

    /// <summary>[channel, 9 positions] to [9 positions, channel].</summary>
    private static float[] ByPosition(float[] kernels, int width)
    {
        var result = new float[kernels.Length];
        for (int c = 0; c < width; c++)
            for (int k = 0; k < 9; k++) result[k * width + c] = kernels[c * 9 + k];
        return result;
    }

    private static void ScaleOutputs((float[] Weight, float[] Bias) layer, float[] by)
    {
        int cols = layer.Weight.Length / by.Length;
        for (int row = 0; row < by.Length; row++)
        {
            var weights = layer.Weight.AsSpan(row * cols, cols);
            TensorPrimitives.Multiply(weights, by[row], weights);
            layer.Bias[row] *= by[row];
        }
    }

    /// <summary>Changes <paramref name="x"/> in place.</summary>
    public void Apply(float[] x, int h, int w)
    {
        int cells = h * w, wide = _conv4.Bias.Length;
        var y = new float[x.Length];
        Normalize(x, y, _norm1);
        y = Spatial(DiffusionOps.Linear(y, _conv1.Weight, _conv1.Bias, cells, _width, _width), h, w);
        DiffusionOps.GeluExactInPlace(y);
        Weigh(y, cells);
        TensorPrimitives.Add(x, DiffusionOps.Linear(y, _conv3.Weight, _conv3.Bias, cells, _width, _width), x);

        Normalize(x, y, _norm2);
        y = DiffusionOps.Linear(y, _conv4.Weight, _conv4.Bias, cells, _width, wide);
        DiffusionOps.GeluExactInPlace(y);
        TensorPrimitives.Add(x, DiffusionOps.Linear(y, _conv5.Weight, _conv5.Bias, cells, wide, _width), x);
    }

    private void Normalize(float[] x, float[] y, (float[] Scale, float[] Shift) norm) => DiffusionOps.LayerNorm(x, y, norm.Scale, norm.Shift, _width, 1e-6f);

    /// <summary>The 3x3 convolution, with zeros around the picture.</summary>
    private float[] Spatial(float[] x, int h, int w)
    {
        var y = new float[x.Length];
        DiffusionParallel.For(0, h, row =>
        {
            for (int col = 0; col < w; col++)
            {
                var cell = y.AsSpan((row * w + col) * _width, _width);
                _spatial.Bias.CopyTo(cell);
                for (int r = Math.Max(row - 1, 0); r <= Math.Min(row + 1, h - 1); r++)
                    for (int c = Math.Max(col - 1, 0); c <= Math.Min(col + 1, w - 1); c++)
                    {
                        int position = (r - row + 1) * 3 + (c - col + 1);
                        TensorPrimitives.MultiplyAdd(x.AsSpan((r * w + c) * _width, _width), _spatial.Weight.AsSpan(position * _width, _width), cell, cell);
                    }
            }
        });
        return y;
    }

    /// <summary>Multiplies each channel by a number between 0 and 1 that comes from the channels' means over the picture.</summary>
    private void Weigh(float[] x, int cells)
    {
        var mean = new float[_width];
        for (int cell = 0; cell < cells; cell++) TensorPrimitives.Add(mean, x.AsSpan(cell * _width, _width), mean);
        TensorPrimitives.Divide(mean, cells, mean);
        var by = DiffusionOps.Linear(mean, _weigh.Weight, _weigh.Bias, 1, _width, _width);
        TensorPrimitives.Sigmoid(by, by);
        for (int cell = 0; cell < cells; cell++)
        {
            var row = x.AsSpan(cell * _width, _width);
            TensorPrimitives.Multiply(row, by, row);
        }
    }
}
