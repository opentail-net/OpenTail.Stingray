namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// An LSTM layer as PyTorch has it, with the gates in the order input, forget, cell, output; weights are [4 * hidden, inputs] and [4 * hidden, hidden]. What the input adds to the gates does not
/// depend on the step before, so that is one matrix product for all steps. Only what the hidden state adds goes step by step.
/// </summary>
public static class LstmKernels
{
    // Up to this size the product of one step is quicker on one thread than handed out to many.
    private const int OneThreadHidden = 256;

    /// <summary>[steps, inputs] to [steps, hidden].</summary>
    public static float[] Layer(float[] input, float[] weightIh, float[] weightHh, float[] biasIh, float[] biasHh, int steps, int inputs, int hidden, bool reverse = false)
    {
        float[] gates = InputGates(input, weightIh, biasIh, biasHh, steps, inputs, hidden);
        var output = new float[steps * hidden];
        Recur(gates, weightHh, output, steps, hidden, hidden, 0, reverse);
        return output;
    }

    /// <summary>[steps, inputs] to [steps, 2 * hidden]: the layer from the first step to the last, and beside it the one from the last to the first.</summary>
    public static float[] Bidirectional(float[] input, (float[] Ih, float[] Hh, float[] BiasIh, float[] BiasHh) forward, (float[] Ih, float[] Hh, float[] BiasIh, float[] BiasHh) backward,
        int steps, int inputs, int hidden)
    {
        float[] there = InputGates(input, forward.Ih, forward.BiasIh, forward.BiasHh, steps, inputs, hidden), back = InputGates(input, backward.Ih, backward.BiasIh, backward.BiasHh, steps, inputs, hidden);
        var output = new float[steps * 2 * hidden];
        Parallel.Invoke(
            () => Recur(there, forward.Hh, output, steps, hidden, 2 * hidden, 0, reverse: false),
            () => Recur(back, backward.Hh, output, steps, hidden, 2 * hidden, hidden, reverse: true));
        return output;
    }

    // Not inlined: the pinned regions must stay in this frame while the parallel product runs (see DenseKernels.LinearBatchedNoBias).
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe float[] InputGates(float[] input, float[] weight, float[] biasIh, float[] biasHh, int steps, int inputs, int hidden)
    {
        int width = 4 * hidden;
        if (input.Length < (long)steps * inputs || weight.Length != (long)width * inputs || biasIh.Length != width || biasHh.Length != width) throw new ArgumentException("LSTM: the weights do not match the input.");
        var gates = new float[steps * width];
        fixed (float* g = gates, w = weight, x = input) SimdKernels.MatVecF32Multi(g, w, x, steps, width, inputs);
        for (int t = 0; t < steps; t++)
        {
            Span<float> row = gates.AsSpan(t * width, width);
            TensorPrimitives.Add(row, biasIh, row);
            TensorPrimitives.Add(row, biasHh, row);
        }
        return gates;
    }

    /// <summary>The steps in turn. Each row of <paramref name="output"/> is <paramref name="stride"/> long, and the hidden state goes into it from <paramref name="at"/>.</summary>
    private static void Recur(float[] gates, float[] weight, float[] output, int steps, int hidden, int stride, int at, bool reverse)
    {
        if (weight.Length != 4L * hidden * hidden) throw new ArgumentException("LSTM: the weights do not match the hidden size.");
        float[] fromHidden = new float[4 * hidden], cell = new float[hidden], h = new float[hidden];
        for (int step = 0; step < steps; step++)
        {
            int t = reverse ? steps - 1 - step : step;
            Span<float> all = gates.AsSpan(t * 4 * hidden, 4 * hidden);
            if (step > 0)
            {
                Product(weight, h, fromHidden, hidden);
                TensorPrimitives.Add(all, fromHidden, all);
            }
            Span<float> input = all[..hidden], forget = all.Slice(hidden, hidden), next = all.Slice(2 * hidden, hidden), show = all[(3 * hidden)..];
            TensorPrimitives.Sigmoid(input, input);
            TensorPrimitives.Sigmoid(forget, forget);
            TensorPrimitives.Tanh(next, next);
            TensorPrimitives.Sigmoid(show, show);
            TensorPrimitives.Multiply(forget, cell, cell);
            TensorPrimitives.MultiplyAdd(input, next, cell, cell);
            TensorPrimitives.Tanh(cell, h);
            TensorPrimitives.Multiply(h, show, h);
            h.CopyTo(output, t * stride + at);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe void Product(float[] weight, float[] h, float[] y, int hidden)
    {
        int rows = y.Length;
        fixed (float* w = weight, x = h, o = y)
        {
            if (hidden > OneThreadHidden || hidden < 32)
            {
                SimdKernels.MatVecF32(o, w, x, rows, hidden);
                return;
            }
            for (int r = 0; r < rows; r += 4)
            {
                float* row = w + (long)r * hidden;
                SimdKernels.MatVecF32_4Row(row, row + hidden, row + 2 * hidden, row + 3 * hidden, x, hidden, out o[r], out o[r + 1], out o[r + 2], out o[r + 3]);
            }
        }
    }
}
