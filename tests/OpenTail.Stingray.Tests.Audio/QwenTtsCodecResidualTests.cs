using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsCodecResidualTests
{
    [Theory]
    [InlineData(1, 3, 5, 1, 1)]
    [InlineData(11, 7, 9, 1, 1)]
    [InlineData(19, 4, 6, 3, 2)]
    public void FusedResidualMatchesSeparateAddition(int frames, int inputChannels, int outputChannels, int kernel, int dilation)
    {
        var rng = new Random(42);
        float Next() => (float)(rng.NextDouble() * 2 - 1);
        var input = Enumerable.Range(0, frames).Select(_ => Enumerable.Range(0, inputChannels).Select(_ => Next()).ToArray()).ToArray();
        var residual = Enumerable.Range(0, frames).Select(_ => Enumerable.Range(0, outputChannels).Select(_ => Next()).ToArray()).ToArray();
        var weights = Enumerable.Range(0, outputChannels * inputChannels * kernel).Select(_ => Next()).ToArray();
        var bias = Enumerable.Range(0, outputChannels).Select(_ => Next()).ToArray();
        var expected = QwenTtsCodecConv.Causal(input, weights, bias, inputChannels, outputChannels, kernel, dilation);
        for (int t = 0; t < frames; t++)
            TensorPrimitives.Add(residual[t], expected[t], expected[t]);
        var originalRows = residual.ToArray();
        var actual = QwenTtsCodecConv.Causal(input, weights, bias, inputChannels, outputChannels, kernel, dilation, residual);
        Assert.Same(residual, actual);
        for (int t = 0; t < frames; t++)
            Assert.Same(originalRows[t], actual[t]);
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < outputChannels; c++)
                Assert.Equal(BitConverter.SingleToInt32Bits(expected[t][c]), BitConverter.SingleToInt32Bits(actual[t][c]));
    }

    [Fact]
    public void CausalOverwritesAndKeepsDestinationRows()
    {
        float[][] input = [[1f], [2f], [4f]];
        float[][] destination = new float[input.Length][];
        QwenTtsCodecConv.Causal(input, [2f, 3f], [1f], 1, 1, 2, 1, destination: destination);
        var firstRows = destination.ToArray();
        var expected = QwenTtsCodecConv.Causal(input, [4f, -1f], [0.5f], 1, 1, 2, 2);
        var actual = QwenTtsCodecConv.Causal(input, [4f, -1f], [0.5f], 1, 1, 2, 2, destination: destination);
        Assert.Same(destination, actual);
        for (int t = 0; t < input.Length; t++)
        {
            Assert.Same(firstRows[t], actual[t]);
            Assert.Equal(BitConverter.SingleToInt32Bits(expected[t][0]), BitConverter.SingleToInt32Bits(actual[t][0]));
        }
    }

    [Fact]
    public void RejectsInputAsResidual()
    {
        float[][] input = [[1f]];
        Assert.Throws<ArgumentException>(() => QwenTtsCodecConv.Causal(input, [1f], [0f], 1, 1, 1, 1, input));
    }

    [Fact]
    public void RejectsMismatchedResidualLength()
    {
        Assert.Throws<ArgumentException>(() => QwenTtsCodecConv.Causal([[1f]], [1f], [0f], 1, 1, 1, 1, []));
    }
}
