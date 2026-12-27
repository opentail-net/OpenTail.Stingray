using OpenTail.Stingray.Diffusion.KandinskyImageSR;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyFlashTransformerTests
{
    private const int Hidden = 2;
    private const int TimeDim = 3;
    private const int TokenHeight = 2;
    private const int TokenWidth = 2;

    [Fact]
    public void Forward_SelectsBakedTimestepInjectsBridgeBeforeBlock35AndUnpatchifies()
    {
        KandinskyFlashTransformer model = CreateModel(out KandinskyFlashBlock block,
            out float[] input, out float[] timeTable, out float[] layerModulations, out float[] layerBiases,
            out float[] bridgeWeight, out float[] bridgeBias, out float[] finalModWeight, out float[] finalModBias,
            out float[] outputWeight, out float[] outputBias);

        KandinskyFlashGrid actual = model.Forward(input, TokenHeight, TokenWidth, 10f);
        float[] expected = DirectAssemblyOracle(block, input, timeTable, layerModulations, layerBiases,
            bridgeWeight, bridgeBias, finalModWeight, finalModBias, outputWeight, outputBias, 1, 35);
        float[] wrongBoundary = DirectAssemblyOracle(block, input, timeTable, layerModulations, layerBiases,
            bridgeWeight, bridgeBias, finalModWeight, finalModBias, outputWeight, outputBias, 1, 34);

        Assert.Equal(1, actual.TimestepIndex);
        Assert.Equal(1, actual.Duration);
        Assert.Equal(4, actual.Height);
        Assert.Equal(4, actual.Width);
        Assert.Equal(2, actual.Channels);
        Assert.Equal(expected.Length, actual.Values.Length);
        for (int i = 0; i < actual.Values.Length; i++)
            Assert.InRange(MathF.Abs(actual.Values[i] - expected[i]), 0f, 1e-6f);
        Assert.Contains(actual.Values.Zip(wrongBoundary, static (actualValue, wrongValue) =>
            MathF.Abs(actualValue - wrongValue)), difference => difference > 1e-6f);

        KandinskyFlashGrid earlierTimestep = model.Forward(input, TokenHeight, TokenWidth, 5f);
        Assert.Equal(0, earlierTimestep.TimestepIndex);
        Assert.NotEqual(actual.Values, earlierTimestep.Values);
        Assert.Throws<InvalidDataException>(() => model.Forward(input, TokenHeight, TokenWidth, 6f));
    }

    [Fact]
    public void Forward_StreamsLayersInOrderForEveryPass()
    {
        KandinskyFlashTransformer eager = CreateModel(out KandinskyFlashBlock block, out float[] input,
            out float[] timeTable, out float[] modulations, out float[] biases, out float[] bridgeWeight,
            out float[] bridgeBias, out float[] finalModWeight, out float[] finalModBias,
            out float[] outputWeight, out float[] outputBias);
        var requested = new List<int>();
        KandinskyFlashLayer Load(int index)
        {
            requested.Add(index);
            return new KandinskyFlashLayer(block, modulations.AsSpan(index * 2 * 6 * Hidden, 2 * 6 * Hidden).ToArray(),
                biases.AsSpan(index * 2 * Hidden, 2 * Hidden).ToArray());
        }
        var streaming = new KandinskyFlashTransformer([], Hidden, TimeDim, [0.005, 0.01], timeTable,
            bridgeWeight, bridgeBias, finalModWeight, finalModBias, outputWeight, outputBias, 2, 2, 2, Load);

        Assert.Equal(eager.Forward(input, TokenHeight, TokenWidth, 10f).Values,
            streaming.Forward(input, TokenHeight, TokenWidth, 10f).Values);
        Assert.Equal(Enumerable.Range(0, 47), requested);
        streaming.Forward(input, TokenHeight, TokenWidth, 5f);
        Assert.Equal(Enumerable.Range(0, 47).Concat(Enumerable.Range(0, 47)), requested);

        var invalid = new KandinskyFlashTransformer([], Hidden, TimeDim, [0.005, 0.01], timeTable,
            bridgeWeight, bridgeBias, finalModWeight, finalModBias, outputWeight, outputBias, 2, 2, 2,
            _ => new KandinskyFlashLayer(block, [], []));
        Assert.Throws<ArgumentException>(() => invalid.Forward(input, TokenHeight, TokenWidth, 5f));
    }

    private static KandinskyFlashTransformer CreateModel(out KandinskyFlashBlock block, out float[] input,
        out float[] timeTable, out float[] modulationTables, out float[] biasTables, out float[] bridgeWeight,
        out float[] bridgeBias, out float[] finalModWeight, out float[] finalModBias, out float[] outputWeight,
        out float[] outputBias)
    {
        int headDim = 6;
        int ff = 3;
        block = new KandinskyFlashBlock(new KandinskyFlashBlockWeights(
            Hidden, 1, headDim, ff, [2, 2, 2],
            new float[3 * headDim * Hidden], new float[3 * headDim], new float[headDim], new float[headDim],
            new float[Hidden * headDim], new float[Hidden], new float[ff * Hidden], new float[Hidden * ff]));
        double[] timesteps = [0.005, 0.01];
        timeTable = [1f, -0.5f, 0.25f, -0.75f, 0.8f, -0.3f];
        modulationTables = new float[47 * timesteps.Length * 6 * Hidden];
        biasTables = new float[47 * timesteps.Length * Hidden];
        var layers = new KandinskyFlashLayer[47];
        for (int layer = 0; layer < layers.Length; layer++)
        {
            var modulation = new float[timesteps.Length * 6 * Hidden];
            var bias = new float[timesteps.Length * Hidden];
            for (int time = 0; time < timesteps.Length; time++)
            for (int channel = 0; channel < Hidden; channel++)
                bias[time * Hidden + channel] = (layer + 1) * (time + 1) * (channel + 1) * 0.0001f;
            Array.Copy(modulation, 0, modulationTables, layer * modulation.Length, modulation.Length);
            Array.Copy(bias, 0, biasTables, layer * bias.Length, bias.Length);
            layers[layer] = new KandinskyFlashLayer(block, modulation, bias);
        }

        bridgeWeight = [0.35f, -0.12f, 0.08f, 0.28f];
        bridgeBias = [0.11f, -0.07f];
        finalModWeight = [0.1f, 0.2f, -0.1f, -0.15f, 0.05f, 0.1f, 0.12f, -0.08f, 0.2f, 0.04f, -0.18f, 0.11f];
        finalModBias = [0.02f, -0.03f, 0.06f, -0.01f];
        outputWeight = [0.2f, -0.1f, -0.15f, 0.3f, 0.1f, 0.2f, 0.25f, -0.12f,
            -0.2f, 0.15f, 0.11f, 0.07f, 0.05f, -0.25f, 0.2f, 0.18f];
        outputBias = [0.01f, -0.02f, 0.04f, -0.05f, 0.03f, 0.06f, -0.01f, 0.02f];
        input = [0.2f, -0.1f, 0.05f, 0.3f, -0.25f, 0.18f, 0.12f, -0.2f];

        return new KandinskyFlashTransformer(layers, Hidden, TimeDim, timesteps, timeTable,
            bridgeWeight, bridgeBias, finalModWeight, finalModBias, outputWeight, outputBias,
            patchHeight: 2, patchWidth: 2, outputChannels: 2);
    }

    private static float[] DirectAssemblyOracle(KandinskyFlashBlock block, float[] input, float[] timeTable,
        float[] modulationTables, float[] biasTables, float[] bridgeWeight, float[] bridgeBias,
        float[] finalModWeight, float[] finalModBias, float[] outputWeight, float[] outputBias,
        int timestepIndex, int bridgeIndex)
    {
        float[] current = (float[])input.Clone();
        int modStride = 2 * 6 * Hidden;
        int biasStride = 2 * Hidden;
        for (int layer = 0; layer < 47; layer++)
        {
            if (layer == bridgeIndex)
            {
                float[] bridged = new float[current.Length];
                for (int token = 0; token < current.Length / Hidden; token++)
                for (int output = 0; output < Hidden; output++)
                {
                    float value = bridgeBias[output];
                    for (int channel = 0; channel < Hidden; channel++)
                        value += current[token * Hidden + channel] * bridgeWeight[output * Hidden + channel];
                    bridged[token * Hidden + output] = current[token * Hidden + output] + value;
                }
                current = bridged;
            }

            int modOffset = layer * modStride + timestepIndex * 6 * Hidden;
            int biasOffset = layer * biasStride + timestepIndex * Hidden;
            current = block.Forward(current, TokenHeight, TokenWidth,
                modulationTables.AsSpan(modOffset, 6 * Hidden), biasTables.AsSpan(biasOffset, Hidden));
        }

        float[] timeEmbedding = timeTable.AsSpan(timestepIndex * TimeDim, TimeDim).ToArray();
        float[] finalModulation = new float[2 * Hidden];
        for (int output = 0; output < finalModulation.Length; output++)
        {
            float value = finalModBias[output];
            for (int channel = 0; channel < TimeDim; channel++)
                value += (timeEmbedding[channel] / (1f + MathF.Exp(-timeEmbedding[channel]))) *
                    finalModWeight[output * TimeDim + channel];
            finalModulation[output] = value;
        }

        var projected = new float[TokenHeight * TokenWidth * 2 * 2 * 2];
        for (int token = 0; token < TokenHeight * TokenWidth; token++)
        {
            float mean = (current[token * Hidden] + current[token * Hidden + 1]) / Hidden;
            float delta0 = current[token * Hidden] - mean;
            float delta1 = current[token * Hidden + 1] - mean;
            float inverse = 1f / MathF.Sqrt((delta0 * delta0 + delta1 * delta1) / Hidden + 1e-5f);
            float n0 = delta0 * inverse * (1f + finalModulation[Hidden]) + finalModulation[0];
            float n1 = delta1 * inverse * (1f + finalModulation[Hidden + 1]) + finalModulation[1];
            for (int patchValue = 0; patchValue < 8; patchValue++)
                projected[token * 8 + patchValue] = n0 * outputWeight[patchValue * Hidden] +
                    n1 * outputWeight[patchValue * Hidden + 1] + outputBias[patchValue];
        }

        var grid = new float[4 * 4 * 2];
        for (int tokenRow = 0; tokenRow < TokenHeight; tokenRow++)
        for (int tokenColumn = 0; tokenColumn < TokenWidth; tokenColumn++)
        for (int patchRow = 0; patchRow < 2; patchRow++)
        for (int patchColumn = 0; patchColumn < 2; patchColumn++)
        for (int channel = 0; channel < 2; channel++)
        {
            int token = tokenRow * TokenWidth + tokenColumn;
            int patchValue = (channel * 2 + patchRow) * 2 + patchColumn;
            int gridOffset = ((tokenRow * 2 + patchRow) * 4 + tokenColumn * 2 + patchColumn) * 2 + channel;
            grid[gridOffset] = projected[token * 8 + patchValue];
        }
        return grid;
    }
}
