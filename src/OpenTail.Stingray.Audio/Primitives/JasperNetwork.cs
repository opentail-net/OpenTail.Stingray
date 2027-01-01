namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>One block of a <see cref="JasperNetwork"/>.</summary>
/// <param name="Repeat">How many convolutions, each followed by a batch norm and, but for the last, by what is above 0.</param>
/// <param name="Stride">Of the last convolution, and of the shortcut.</param>
/// <param name="Residual">The block's input is added to its output, through a convolution over one frame.</param>
/// <param name="Separable">Each convolution goes over every channel alone, and one over single frames then mixes them.</param>
/// <param name="GateReduction">Squeeze-and-excite: each channel times a number from the averages of all of them, through this many times fewer values. 0 without.</param>
public sealed record JasperBlockSizes(int Filters, int Kernel, int Repeat, int Stride, int Dilation, bool Residual, bool Separable, int GateReduction = 0);

/// <summary>
/// NVIDIA NeMo's "Jasper" family: blocks of convolutions along time and a linear layer on top, for Citrinet (speech to text) and MarbleNet (where somebody speaks). Ported from audio.cpp's
/// <c>citrinet_asr/runtime.cpp</c> and <c>marblenet_vad/runtime.cpp</c>. Frames lie one after the other, and every step takes some tens of them through all of its parts before the next ones.
/// </summary>
public sealed class JasperNetwork
{
    private sealed record Block(Convolution[] Convolutions, (PackedLinearF32 Down, PackedLinearF32 Up)? Gate, Convolution? Shortcut);

    private readonly Block[] _blocks;
    private readonly PackedLinearF32 _top;
    private readonly int _widest;

    /// <summary>How many frames of the input become one row of the output.</summary>
    public int Stride { get; }

    /// <summary>Values in a row of the output.</summary>
    public int Classes => _top.OutDim;

    private JasperNetwork(Block[] blocks, PackedLinearF32 top, int stride)
    {
        (_blocks, _top, Stride) = (blocks, top, stride);
        _widest = blocks.Max(static block => block.Convolutions.Max(static convolution => convolution.Channels));
    }

    /// <param name="read">A tensor by its name in NeMo's checkpoint.</param>
    /// <param name="inputs">Values in a frame of the input.</param>
    /// <param name="top">What the last layer's weight and bias are called before the dot.</param>
    public static JasperNetwork Load(Func<string, float[]> read, int inputs, IReadOnlyList<JasperBlockSizes> sizes, string top)
    {
        var blocks = new Block[sizes.Count];
        int width = inputs, stride = 1;
        for (int b = 0; b < blocks.Length; b++)
        {
            var size = sizes[b];
            string at = $"encoder.encoder.{b}.";
            var convolutions = new Convolution[size.Repeat];
            for (int r = 0; r < convolutions.Length; r++)
            {
                int from = r == 0 ? width : size.Filters, step = r + 1 == convolutions.Length ? size.Stride : 1, first = r * (size.Separable ? 5 : 3);
                convolutions[r] = size.Separable
                    ? new(read($"{at}mconv.{first}.conv.weight"), Normed($"{at}mconv.{first + 1}.conv", $"{at}mconv.{first + 2}"), from, size.Kernel, step, size.Dilation)
                    : new(null, Normed($"{at}mconv.{first}.conv", $"{at}mconv.{first + 1}"), from, size.Kernel, step, size.Dilation);
            }
            (PackedLinearF32, PackedLinearF32)? gate = null;
            if (size.GateReduction > 0)
            {
                string name = $"{at}mconv.{(size.Repeat == 1 ? 3 : size.Repeat * 5 - 2)}.fc.";
                int hidden = Math.Max(1, size.Filters / size.GateReduction);
                gate = (new(read(name + "0.weight"), null, hidden, size.Filters), new(read(name + "2.weight"), null, size.Filters, hidden));
            }
            blocks[b] = new(convolutions, gate, size.Residual ? new(null, Normed(at + "res.0.0.conv", at + "res.0.1"), width, 1, size.Stride, 1) : null);
            (width, stride) = (size.Filters, stride * size.Stride);
        }
        float[] bias = read(top + ".bias");
        return new(blocks, new(read(top + ".weight"), bias, bias.Length, width), stride);

        (float[] Weight, float[] Bias) Normed(string convolution, string norm) =>
            ConformerKernels.FoldBatchNorm(read(convolution + ".weight"), null, read(norm + ".weight"), read(norm + ".bias"), read(norm + ".running_mean"), read(norm + ".running_var"), eps: 1e-3f);
    }

    /// <summary>[<paramref name="frames"/>, inputs] to [rows, <see cref="Classes"/>].</summary>
    public float[] Forward(float[] input, int frames, out int rows)
    {
        // The block's input, and two rooms that its convolutions fill in turn.
        float[] start = input, from, to = new float[frames * _widest], other = new float[to.Length];
        rows = frames;
        foreach (var block in _blocks)
        {
            int before = rows;
            bool more = block.Gate is not null || block.Shortcut is not null;
            from = start;
            for (int c = 0; c < block.Convolutions.Length; c++)
            {
                rows = block.Convolutions[c].Forward(from, to, rows, aboveZero: !more || c + 1 < block.Convolutions.Length);
                from = to;
                (to, other) = (other, to);
            }
            if (more) Finish(block, start, before, from, rows);
            other = ReferenceEquals(start, input) ? new float[to.Length] : start;
            start = from;
        }
        var output = new float[rows * Classes];
        _top.Forward(start, output, rows);
        return output;
    }

    /// <summary>The gate, the shortcut, and what is above 0.</summary>
    private static void Finish(Block block, float[] start, int frames, float[] x, int rows)
    {
        int channels = block.Convolutions[^1].Channels;
        float[]? gate = block.Gate is { } layers ? Gate(layers.Down, layers.Up, x, rows) : null;
        Parallel.For(0, (rows + Convolution.Together - 1) / Convolution.Together, part =>
        {
            int first = part * Convolution.Together, count = Math.Min(Convolution.Together, rows - first);
            var at = x.AsSpan(first * channels, count * channels);
            if (gate is not null)
                for (int i = 0; i < count; i++)
                {
                    var row = at.Slice(i * channels, channels);
                    TensorPrimitives.Multiply(row, gate, row);
                }
            if (block.Shortcut is { } shortcut)
            {
                float[] rented = ArrayPool<float>.Shared.Rent(at.Length);
                var added = rented.AsSpan(0, at.Length);
                shortcut.Rows(start, frames, first, count, added);
                TensorPrimitives.Add(at, added, at);
                ArrayPool<float>.Shared.Return(rented);
            }
            TensorPrimitives.Max(at, 0f, at);
        });
    }

    private static float[] Gate(PackedLinearF32 down, PackedLinearF32 up, float[] x, int rows)
    {
        int channels = down.InDim;
        float[] gate = new float[channels], some = new float[channels], hidden = new float[down.OutDim];
        for (int first = 0; first < rows; first += Convolution.Together) // sums of sums lose less than one long one
        {
            Array.Clear(some);
            for (int i = first; i < Math.Min(rows, first + Convolution.Together); i++) TensorPrimitives.Add(some, x.AsSpan(i * channels, channels), some);
            TensorPrimitives.Add(gate, some, gate);
        }
        TensorPrimitives.Divide(gate, rows, gate);
        down.ForwardSerial(gate, hidden, 1);
        TensorPrimitives.Max(hidden, 0f, hidden);
        up.ForwardSerial(hidden, gate, 1);
        TensorPrimitives.Sigmoid(gate, gate);
        return gate;
    }

    /// <summary>A convolution along time with its batch norm: over each channel alone and then over the channels of a frame, or over everything in its reach at once.</summary>
    private sealed class Convolution
    {
        /// <summary>Frames that go through all parts of a step before the next ones.</summary>
        public const int Together = 48;

        private readonly float[]? _each; // [tap, channel]: a tap is one multiply-add over a whole frame
        private readonly PackedLinearF32 _mix;
        private readonly int _inputs, _kernel, _stride, _dilation, _before;

        /// <summary>Values in a frame of the output.</summary>
        public int Channels => _mix.OutDim;

        /// <param name="each">[input, tap], or null.</param>
        /// <param name="mix">[channel, input] with <paramref name="each"/>, else [channel, input, tap].</param>
        public Convolution(float[]? each, (float[] Weight, float[] Bias) mix, int inputs, int kernel, int stride, int dilation)
        {
            (_inputs, _kernel, _stride, _dilation, _before) = (inputs, kernel, stride, dilation, dilation * (kernel - 1) / 2);
            int channels = mix.Bias.Length;
            if (each is not null)
            {
                _each = TapsFirst(each, 1);
                _mix = new(mix.Weight, mix.Bias, channels, inputs);
            }
            else _mix = new(kernel == 1 ? mix.Weight : TapsFirst(mix.Weight, channels), mix.Bias, channels, inputs * kernel);

            float[] TapsFirst(float[] weight, int outputs)
            {
                var turned = new float[weight.Length];
                for (int o = 0, of = 0; o < outputs; o++, of += inputs * kernel)
                    for (int i = 0; i < inputs; i++)
                        for (int tap = 0; tap < kernel; tap++) turned[of + tap * inputs + i] = weight[of + i * kernel + tap];
                return turned;
            }
        }

        /// <summary>[<paramref name="frames"/>, inputs] to [rows, channels], and how many rows that is.</summary>
        public int Forward(float[] x, float[] y, int frames, bool aboveZero)
        {
            int rows = (frames + 2 * _before - _dilation * (_kernel - 1) - 1) / _stride + 1;
            Parallel.For(0, (rows + Together - 1) / Together, part =>
            {
                int first = part * Together, count = Math.Min(Together, rows - first);
                var at = y.AsSpan(first * Channels, count * Channels);
                Rows(x, frames, first, count, at);
                if (aboveZero) TensorPrimitives.Max(at, 0f, at);
            });
            return rows;
        }

        /// <summary><paramref name="count"/> rows of the output from <paramref name="first"/> on, on the calling thread. Beyond both ends of <paramref name="x"/> there is silence.</summary>
        public void Rows(float[] x, int frames, int first, int count, Span<float> y)
        {
            if (_kernel == 1 && _stride == 1 && _each is null)
            {
                _mix.ForwardSerial(x.AsSpan(first * _inputs, count * _inputs), y, count);
                return;
            }
            int width = _mix.InDim;
            float[] rented = ArrayPool<float>.Shared.Rent(count * width);
            var reached = rented.AsSpan(0, count * width);
            reached.Clear();
            for (int i = 0; i < count; i++)
            {
                var row = reached.Slice(i * width, width);
                for (int tap = 0, at = (first + i) * _stride - _before; tap < _kernel; tap++, at += _dilation)
                {
                    if ((uint)at >= (uint)frames) continue;
                    var frame = x.AsSpan(at * _inputs, _inputs);
                    if (_each is null) frame.CopyTo(row[(tap * _inputs)..]);
                    else TensorPrimitives.MultiplyAdd(frame, _each.AsSpan(tap * _inputs, _inputs), row, row);
                }
            }
            _mix.ForwardSerial(reached, y, count);
            ArrayPool<float>.Shared.Return(rented);
        }
    }
}
