using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.NeuTtsMini;

/// <summary>
/// NeuTTS Mini 1's sound: 12.5 frames of 512 values a second to 24 kHz speech, and, to copy a voice, a recording to such frames. Nothing in it looks ahead. All rows are times and all columns
/// channels, so that every convolution is a product of a matrix with the rows that it sees. Ported from audio.cpp's <c>src/models/neutts_mini/codec.cpp</c>.
/// </summary>
internal sealed class NeuTtsMiniCodec
{
    internal const int VoiceSize = 512, SamplesPerFrame = 1920;
    private const int FrameSize = NeuTtsMiniNetwork.FrameSize, Dim = 512, Heads = 8, HeadDim = Dim / Heads;

    /// <summary>More rows before the first one wanted than the convolutions can see back.</summary>
    private const int Before = 16;

    /// <summary>A convolution that looks back only: the rows it sees, one after the other, times a matrix.</summary>
    private readonly record struct Conv(PackedLinearF32 Layer, int Stride = 1, int Dilation = 1);
    private readonly record struct Snake(float[] Alpha, float[] Scale);
    private readonly record struct Residual(Snake First, Conv Long, Snake Second, Conv Short);
    private readonly record struct Stage(Snake Before, int Stride, PackedLinearF32 Up, float[] Bias, Residual[] Residuals);

    private readonly AudioCppPackedTensorSource _file;
    private readonly float[] _mean, _down, _up; // between the network's 96 values and the codec's 512
    private readonly float _scale;
    private readonly double[] _gain, _offset;
    private readonly float[] _latentDown, _latentUp, _latentMean, _latentWidth, _twice, _twiceBias, _lastNorm;
    private readonly PackedLinearF32 _in;
    private readonly CodecTransformerKernels.LayerWeights[] _layers;
    private readonly Conv _first, _last;
    private readonly Stage[] _stages;
    private readonly Snake _end;

    internal NeuTtsMiniCodec(AudioCppPackedTensorSource file, GgufModel model)
    {
        _file = file;
        float[] at(string name) => file.GetTensor("decoder/" + name);
        (_mean, _down, _up) = (file.GetTensor("backbone/frames.mean"), file.GetTensor("backbone/frames.down_t"), file.GetTensor("backbone/frames.up_t"));
        _scale = Convert.ToSingle(model.Metadata["minitts.frames.scale"]);
        double[] numbers(string key) => [.. ((System.Collections.IEnumerable)model.Metadata[key]!).Cast<object>().Select(Convert.ToDouble)];
        (_gain, _offset) = (numbers("minitts.post.a"), numbers("minitts.post.b"));
        (_latentDown, _latentUp, _latentMean, _latentWidth) = (at("latent.winv"), at("latent.w_rvq"), at("norm.mean"), at("norm.std"));
        _in = new(at("inp.weight"), at("inp.bias"), Dim, VoiceSize);
        (_twice, _twiceBias, _lastNorm) = (at("up.weight"), at("up.bias"), at("tf.norm"));
        _layers = [.. Enumerable.Range(0, 2).Select(i => $"tf.{i}.").Select(p => new CodecTransformerKernels.LayerWeights(at(p + "n1"), at(p + "qkv"), null, null, at(p + "o"), at(p + "ls1"), at(p + "n2"), at(p + "w1g"), at(p + "w1u"), at(p + "w2"), at(p + "ls2")))];

        Snake snake(string name) => new(at(name + ".alpha"), at(name + ".inv"));
        Conv conv(string name, int kernel, int dilation = 1)
        {
            float[] bias = at(name + ".bias"), weight = at(name + ".weight");
            int outputs = bias.Length, inputs = weight.Length / kernel / outputs;
            var turned = new float[weight.Length]; // [tap, output, input] to [output, tap, input]
            for (int tap = 0; tap < kernel; tap++)
                for (int o = 0; o < outputs; o++) weight.AsSpan((tap * outputs + o) * inputs, inputs).CopyTo(turned.AsSpan((o * kernel + tap) * inputs));
            return new(new(turned, bias, outputs, kernel * inputs), Dilation: dilation);
        }
        _first = conv("conv0", 3);
        _stages = [.. new[] { 8, 6, 5, 4 }.Select((stride, i) =>
        {
            int channels = 256 >> i;
            string p = $"st{i}.";
            return new Stage(snake(p + "act"), stride, new(at(p + "up.weight"), null, 2 * channels * stride, 2 * channels), at(p + "up.bias"),
                [.. Enumerable.Range(0, 3).Select(j => $"{p}res{j}.").Select((r, j) => new Residual(snake(r + "a1"), conv(r + "conv1", 3, j switch { 0 => 1, 1 => 3, _ => 9 }), snake(r + "a2"), conv(r + "conv2", 1)))]);
        })];
        (_end, _last) = (snake("out.act"), conv("out.conv", 7));
    }

    /// <summary>A recording's frames in the network's 96 values.</summary>
    internal float[] ToNetwork(float[] voice)
    {
        int count = voice.Length / VoiceSize;
        var frames = new float[count * FrameSize];
        var centred = new float[VoiceSize];
        for (int i = 0; i < count; i++)
        {
            TensorPrimitives.Subtract(voice.AsSpan(i * VoiceSize, VoiceSize), _mean, centred);
            for (int j = 0; j < FrameSize; j++) frames[i * FrameSize + j] = TensorPrimitives.Dot(centred, _down.AsSpan(j * VoiceSize, VoiceSize)) / _scale;
        }
        return frames;
    }

    /// <summary>What the network wrote, in the codec's 512 values.</summary>
    internal float[] FromNetwork(float[] frames)
    {
        int count = frames.Length / FrameSize;
        var voice = new float[count * VoiceSize];
        var x = new float[FrameSize];
        for (int i = 0; i < count; i++)
        {
            var row = voice.AsSpan(i * VoiceSize, VoiceSize);
            TensorPrimitives.Multiply(frames.AsSpan(i * FrameSize, FrameSize), _scale, x);
            for (int j = 0; j < VoiceSize; j++) row[j] = TensorPrimitives.Dot(x, _up.AsSpan(j * FrameSize, FrameSize));
            for (int j = 0; j < FrameSize; j++)
            {
                double value = TensorPrimitives.Dot(row, _down.AsSpan(j * VoiceSize, VoiceSize));
                x[j] = (float)(_gain[j] * value + _offset[j] - value);
            }
            for (int j = 0; j < VoiceSize; j++) row[j] += _mean[j] + TensorPrimitives.Dot(x, _up.AsSpan(j * FrameSize, FrameSize));
        }
        return voice;
    }

    /// <summary>The speech of <paramref name="frames"/> [count, 512] after that of <paramref name="before"/>, which is only heard by the network.</summary>
    internal float[] Decode(float[] before, float[] frames)
    {
        int count = (before.Length + frames.Length) / VoiceSize, rows = 2 * count, firstRow = Math.Max(0, 2 * (before.Length / VoiceSize) - Before);
        float[] voice = [.. before, .. frames], small = new float[count * VoiceSize], latent = new float[count * VoiceSize], x = new float[count * Dim];
        DenseKernels.LinearBatchedNoBias(voice, _latentDown, small, count, VoiceSize, VoiceSize);
        DenseKernels.LinearBatchedNoBias(small, _latentUp, latent, count, VoiceSize, VoiceSize);
        for (int i = 0; i < count; i++)
        {
            var row = latent.AsSpan(i * VoiceSize, VoiceSize);
            TensorPrimitives.Subtract(row, _latentMean, row);
            TensorPrimitives.Divide(row, _latentWidth, row);
        }
        _in.Forward(latent, x, count);

        // Two rows a frame, each of its frame and the one before.
        var doubled = new float[rows * Dim];
        for (int i = 0; i < rows; i++)
        {
            var row = doubled.AsSpan(i * Dim, Dim);
            TensorPrimitives.MultiplyAdd(x.AsSpan(i / 2 * Dim, Dim), _twice.AsSpan(i % 2 * Dim, Dim), _twiceBias, row);
            if (i >= 2) TensorPrimitives.MultiplyAdd(x.AsSpan((i / 2 - 1) * Dim, Dim), _twice.AsSpan((2 + i % 2) * Dim, Dim), row, row);
        }
        var rope = new CodecTransformerKernels.Rope(rows, HeadDim, 10000f, interleaved: false);
        foreach (var layer in _layers) CodecTransformerKernels.Layer(doubled, rows, layer, Heads, HeadDim, window: 96, 1e-6f, rope);
        RowKernels.RmsNormRows(doubled, doubled, rows, Dim, _lastNorm, 1e-6f);

        float[] y = Convolve(doubled[(firstRow * Dim)..], Dim, _first);
        foreach (var stage in _stages)
        {
            int wide = stage.Before.Alpha.Length, channels = wide / 2, steps = y.Length / wide, block = channels * stage.Stride;
            Apply(y, stage.Before);
            var both = new float[steps * 2 * block];
            stage.Up.Forward(y, both, steps);
            y = new float[steps * block];
            for (int i = 0; i < steps; i++)
            {
                var row = y.AsSpan(i * block, block);
                both.AsSpan(i * 2 * block, block).CopyTo(row);
                if (i > 0) TensorPrimitives.Add(row, both.AsSpan((i * 2 - 1) * block, block), row);
                for (int s = 0; s < stage.Stride; s++) TensorPrimitives.Add(row.Slice(s * channels, channels), stage.Bias, row.Slice(s * channels, channels));
            }
            foreach (var residual in stage.Residuals)
            {
                float[] h = [.. y];
                Apply(h, residual.First);
                h = Convolve(h, channels, residual.Long);
                Apply(h, residual.Second);
                TensorPrimitives.Add(y, Convolve(h, channels / 2, residual.Short), y);
            }
        }
        Apply(y, _end);
        float[] sound = Convolve(y, _end.Alpha.Length, _last);
        TensorPrimitives.Tanh(sound, sound);
        return sound[^(frames.Length / VoiceSize * SamplesPerFrame)..];
    }

    private static void Apply(float[] x, Snake snake)
    {
        int width = snake.Alpha.Length;
        SimdKernels.ParallelForCapped(0, x.Length / width, i => SnakeKernels.Run(x.AsSpan(i * width, width), x.AsSpan(i * width, width), snake.Alpha, snake.Scale));
    }

    /// <summary>Rows [time, width] through a convolution. Before the first row there is silence, or with <paramref name="repeat"/> the first row again.</summary>
    private static float[] Convolve(float[] x, int width, Conv conv, bool repeat = false)
    {
        const int Block = 128;
        int taps = conv.Layer.InDim / width, rows = x.Length / width / conv.Stride, outputs = conv.Layer.OutDim, back = (taps - 1) * conv.Dilation - (conv.Stride - 1);
        var y = new float[rows * outputs];
        SimdKernels.ParallelForCapped(0, (rows + Block - 1) / Block, b =>
        {
            int from = b * Block, count = Math.Min(Block, rows - from);
            var seen = System.Buffers.ArrayPool<float>.Shared.Rent(count * taps * width);
            for (int i = 0; i < count; i++)
                for (int tap = 0; tap < taps; tap++)
                {
                    int row = (from + i) * conv.Stride - back + tap * conv.Dilation;
                    var place = seen.AsSpan((i * taps + tap) * width, width);
                    if (row >= 0 || repeat) x.AsSpan(Math.Max(0, row) * width, width).CopyTo(place);
                    else place.Clear();
                }
            conv.Layer.ForwardSerial(seen.AsSpan(0, count * taps * width), y.AsSpan(from * outputs, count * outputs), count);
            System.Buffers.ArrayPool<float>.Shared.Return(seen);
        });
        return y;
    }

    /// <summary>The frames [count, 512] of a recording at 24 kHz that <see cref="Prepare"/> has made ready.</summary>
    internal float[] Encode(float[] recording)
    {
        float[] at(string name) => _file.GetTensor("encoder/" + name);
        Conv conv(string name, int stride = 1, bool bias = true) => at(name + ".weight") is var weight && bias ? new(new(weight, at(name + ".bias"), at(name + ".bias").Length, weight.Length / at(name + ".bias").Length), stride)
            : new(new(weight, null, VoiceSize, weight.Length / VoiceSize), stride);
        static float[] elu(float[] x)
        {
            SimdKernels.ParallelForCapped(0, (x.Length + 4095) / 4096, b =>
            {
                foreach (ref float v in x.AsSpan(b * 4096, Math.Min(4096, x.Length - b * 4096)))
                    if (v < 0f) v = MathF.Exp(v) - 1f;
            });
            return x;
        }

        int count = (recording.Length + SamplesPerFrame - 1) / SamplesPerFrame, rows = 2 * count, width = 64;
        Array.Resize(ref recording, count * SamplesPerFrame);
        float[] x = Convolve(recording, 1, conv("conv0"));
        foreach (var (stride, i) in new[] { 4, 5, 6, 8 }.Select((stride, i) => (stride, i)))
        {
            float[] side = Convolve(elu([.. x]), width, conv($"st{i}.res1"));
            TensorPrimitives.Add(x, Convolve(elu(side), width / 2, conv($"st{i}.res2")), x);
            x = Convolve(elu(x), width, conv($"st{i}.down", stride));
            width *= 2;
        }
        x = Convolve(elu(x), width, conv("last"));

        DenseMatrix matrix(string name, int outputs, int inputs) => _file.GetStepMatrix("encoder/" + name, outputs, inputs);
        var rope = new CodecTransformerKernels.Rope(rows, HeadDim, 10000f, interleaved: false);
        var room = new CodecTransformerKernels.Room(rows * Dim, rows * 4 * Dim);
        for (int i = 0; i < 8; i++)
        {
            string p = $"tf.{i}.";
            CodecTransformerKernels.GeluLayer(x, rows, new(at(p + "n1"), at(p + "n1b"), matrix(p + "qkv", 3 * Dim, Dim), matrix(p + "o", Dim, Dim), at(p + "ls1"), at(p + "n2"), at(p + "n2b"),
                matrix(p + "fc1", 4 * Dim, Dim), matrix(p + "fc2", Dim, 4 * Dim), at(p + "ls2")), Heads, HeadDim, window: 250, 1e-5f, rope, room);
        }
        return Convolve(x, Dim, conv("down", 2, bias: false), repeat: true);
    }

    /// <summary>A recording without what is below 80 Hz, forwards and backwards so that nothing moves, at the loudness the network knows.</summary>
    internal static float[] Prepare(ReadOnlySpan<float> samples)
    {
        if (samples.Length is < SamplesPerFrame or > 20 * 24000) throw new ArgumentException("NeuTTS Mini copies a voice from a recording of up to 20 seconds.");
        const int Edge = 15;
        var signal = new double[samples.Length + 2 * Edge];
        for (int i = 0; i < samples.Length; i++) signal[Edge + i] = samples[i];
        for (int i = 1; i <= Edge; i++)
        {
            signal[Edge - i] = 2.0 * samples[0] - samples[i];
            signal[Edge + samples.Length - 1 + i] = 2.0 * samples[^1] - samples[^(i + 1)];
        }
        double k = Math.Tan(Math.PI * 80 / 24000);
        for (int pass = 0; pass < 2; pass++)
        {
            foreach (double damping in (double[])[1.8477590650225735, 0.7653668647301796])
            {
                double gain = 1 / (1 + k * damping + k * k), a = 2 * (k * k - 1) * gain, b = (1 - k * damping + k * k) * gain;
                double x1 = signal[0], x2 = x1, y1 = 0, y2 = 0;
                foreach (ref double sample in signal.AsSpan())
                {
                    double y = gain * (sample - 2 * x1 + x2) - a * y1 - b * y2;
                    (x2, x1, y2, y1, sample) = (x1, sample, y1, y, y);
                }
            }
            Array.Reverse(signal);
        }
        double power = 0, peak = 0;
        foreach (double v in signal.AsSpan(Edge, samples.Length)) (power, peak) = (power + v * v, Math.Max(peak, Math.Abs(v)));
        double loudness = Math.Sqrt(power / samples.Length);
        if (!(loudness > 1e-9)) throw new ArgumentException("NeuTTS Mini: nothing can be heard in the recording.");
        double scale = Math.Min(Math.Pow(10, -25.0 / 20) / loudness, 0.97 / peak);
        var ready = new float[samples.Length];
        for (int i = 0; i < ready.Length; i++) ready[i] = (float)(signal[Edge + i] * scale);
        return ready;
    }
}
