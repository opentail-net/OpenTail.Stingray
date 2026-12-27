namespace OpenTail.Stingray.Audio.Kokoro;

/// <summary>
/// The bidirectional LSTM of TextEncoder, DurationEncoder (x<see cref="KokoroWeights.NStyleLayers"/>), pred.lstm and pred.shared: the same layer with other weights and sizes. No batches or
/// masks: Kokoro always gets one text without padding.
/// </summary>
public static class KokoroLstm
{
    /// <summary>input is [T, inputSize] row-major; the result is [T, 2*hiddenSize], in each row the forward half first (PyTorch's order).</summary>
    public static float[] Bidirectional(BiLstmWeights w, float[] input, int t, int inputSize, int hiddenSize) => LstmKernels.Bidirectional(input,
        (w.WeightIhL0, w.WeightHhL0, w.BiasIhL0, w.BiasHhL0), (w.WeightIhL0Rev, w.WeightHhL0Rev, w.BiasIhL0Rev, w.BiasHhL0Rev), t, inputSize, hiddenSize);
}
