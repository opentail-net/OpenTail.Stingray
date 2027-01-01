using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.Xtts;

namespace OpenTail.Stingray.Audio.CosyVoice;

/// <summary>
/// CAM++ (3D-Speaker, MIT), which turns speech into a vector of 192 values that says whose voice it is: a small picture network over the
/// spectrogram, then 52 densely connected layers over time, each gated by what it heard in the whole clip and in its second of it.
/// It runs once for a voice, so each weight is read when its turn comes and nothing is kept.
/// </summary>
internal static class CamPlusNetwork
{
    private const int Bands = CamPlusSpeakerEncoder.NumMelBins, HeadChannels = 32, Growth = 32, Inner = 128, Segment = 100;
    private static readonly (int Layers, int Dilation)[] Blocks = [(12, 1), (24, 2), (16, 2)];

    /// <param name="prefix">What the tensor names start with.</param>
    /// <param name="fbank"><see cref="CamPlusSpeakerEncoder.ExtractFbank"/>: [frames, 80].</param>
    public static float[] Embed(SafetensorsLoader file, string prefix, float[] fbank)
    {
        int t = fbank.Length / Bands, high = Bands;
        if (t < 3) throw new ArgumentException("The clip is too short to tell whose voice it is.", nameof(fbank));
        var x = new float[fbank.Length]; // [band, frame]
        for (int f = 0; f < t; f++)
            for (int b = 0; b < Bands; b++) x[b * t + f] = fbank[f * Bands + b];

        x = Relu(Picture(x, 1, "head.conv1", "head.bn1", kernel: 3, down: 1));
        for (int layer = 1; layer <= 2; layer++)
            for (int block = 0; block < 2; block++)
            {
                string at = $"head.layer{layer}.{block}.";
                int before = high, down = block == 0 ? 2 : 1;
                float[] y = Relu(Picture(x, HeadChannels, at + "conv1", at + "bn1", kernel: 3, down));
                y = Picture(y, HeadChannels, at + "conv2", at + "bn2", kernel: 3, down: 1);
                if (block == 0)
                {
                    high = before;
                    x = Picture(x, HeadChannels, at + "shortcut.0", at + "shortcut.1", kernel: 1, down);
                }
                TensorPrimitives.Add(x, y, x);
                Relu(x);
            }
        x = Relu(Picture(x, HeadChannels, "head.conv2", "head.bn2", kernel: 3, down: 2));

        int channels = HeadChannels * high, wide = t;
        t = (t - 1) / 2 + 1;
        x = HifiGanKernels.Conv1dStrided(x, channels, wide, Read("xvector.tdnn.linear.weight"), null, Inner, kernel: 5, stride: 2, dilation: 1, pad: 2, t);
        Relu(Normed(x, "xvector.tdnn.nonlinear.batchnorm"));
        channels = Inner;

        for (int block = 0; block < Blocks.Length; block++)
        {
            for (int layer = 1; layer <= Blocks[block].Layers; layer++)
            {
                float[] added = Dense(x, channels, $"xvector.block{block + 1}.tdnnd{layer}.", Blocks[block].Dilation);
                Array.Resize(ref x, x.Length + added.Length);
                added.CopyTo(x, x.Length - added.Length);
                channels += Growth;
            }
            string transit = $"xvector.transit{block + 1}.";
            x = Conv(Relu(Normed(x, transit + "nonlinear.batchnorm")), channels, transit + "linear", channels / 2);
            channels /= 2;
        }
        Relu(Normed(x, "xvector.out_nonlinear.batchnorm"));

        var about = new float[2 * channels]; // mean and spread of each channel
        for (int c = 0; c < channels; c++)
        {
            ReadOnlySpan<float> row = x.AsSpan(c * t, t);
            float mean = about[c] = TensorPrimitives.Sum(row) / t;
            double squares = 0;
            foreach (float v in row) squares += (double)(v - mean) * (v - mean);
            about[channels + c] = (float)Math.Sqrt(squares / (t - 1));
        }
        float[] weight = Read("xvector.dense.linear.weight");
        float[] vector = DenseKernels.LinearNoBias(about, weight, about.Length, weight.Length / about.Length);
        float[] usual = Read("xvector.dense.nonlinear.batchnorm.running_mean"), spread = Read("xvector.dense.nonlinear.batchnorm.running_var");
        for (int i = 0; i < vector.Length; i++) vector[i] = (vector[i] - usual[i]) / MathF.Sqrt(spread[i] + 1e-5f);
        return vector;

        float[] Read(string name) => file.ReadF32(prefix + name);

        // Over bands and frames. Only the bands get fewer.
        float[] Picture(float[] from, int inputs, string conv, string norm, int kernel, int down)
        {
            float[] y = ConformerKernels.Conv2d(from, inputs, high, t, Read(conv + ".weight"), null, HeadChannels, kernel, down, kernel / 2, kernel / 2, out high, out _, columnStride: 1);
            return Normed(y, norm);
        }

        float[] Conv(float[] from, int inputs, string name, int outputs, int kernel = 1, int dilation = 1, bool bias = false, int? frames = null) =>
            HifiGanKernels.Conv1dPadded(from, inputs, frames ?? t, Read(name + ".weight"), bias ? Read(name + ".bias") : null, outputs, kernel, dilation, kernel / 2 * dilation);

        float[] Normed(float[] y, string name)
        {
            float[] scale = Read(name + ".weight");
            XttsResNetKernels.BatchNorm1dInPlace(y, scale.Length, y.Length / scale.Length, scale, Read(name + ".bias"), Read(name + ".running_mean"), Read(name + ".running_var"));
            return y;
        }

        float[] Dense(float[] from, int inputs, string at, int dilation)
        {
            float[] y = Conv(Relu(Normed((float[])from.Clone(), at + "nonlinear1.batchnorm")), inputs, at + "linear1", Inner);
            Relu(Normed(y, at + "nonlinear2.batchnorm"));
            float[] said = Conv(y, Inner, at + "cam_layer.linear_local", Growth, kernel: 3, dilation);

            int segments = (t + Segment - 1) / Segment;
            var heard = new float[Inner * segments]; // the mean of the clip and of each segment
            for (int c = 0; c < Inner; c++)
            {
                float mean = TensorPrimitives.Sum(y.AsSpan(c * t, t)) / t;
                for (int s = 0; s < segments; s++)
                {
                    ReadOnlySpan<float> part = Part(y, c, s);
                    heard[c * segments + s] = mean + TensorPrimitives.Sum(part) / part.Length;
                }
            }
            heard = Relu(Conv(heard, Inner, at + "cam_layer.linear1", Inner / 2, bias: true, frames: segments));
            heard = Conv(heard, Inner / 2, at + "cam_layer.linear2", Growth, bias: true, frames: segments);
            TensorPrimitives.Sigmoid(heard, heard);
            for (int c = 0; c < Growth; c++)
                for (int s = 0; s < segments; s++)
                {
                    Span<float> part = Part(said, c, s);
                    TensorPrimitives.Multiply(part, heard[c * segments + s], part);
                }
            return said;

            Span<float> Part(float[] rows, int c, int s) => rows.AsSpan(c * t + s * Segment, Math.Min(Segment, t - s * Segment));
        }
    }

    private static float[] Relu(float[] x)
    {
        TensorPrimitives.Max(x, 0f, x);
        return x;
    }
}
