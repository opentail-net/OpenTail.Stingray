using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.KandinskyImageSR;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyFlashBlockTests
{
    private const int Height = 31;
    private const int Width = 32;
    private const int Hidden = 4;
    private const int Heads = 1;
    private const int HeadDim = 6;
    private const int FeedForward = 5;

    [Fact]
    public void Forward_MatchesTorchReferenceForModulationRoPEAttentionAndGatedResidualOrder()
    {
        int attentionDim = Heads * HeadDim;
        var weights = new KandinskyFlashBlockWeights(
            Hidden, Heads, HeadDim, FeedForward, [2, 2, 2],
            Pattern(3 * attentionDim * Hidden, 1, 0.035f),
            Pattern(3 * attentionDim, 2, 0.015f),
            Pattern(HeadDim, 3, 0.2f),
            Pattern(HeadDim, 4, 0.2f),
            Pattern(Hidden * attentionDim, 5, 0.04f),
            Pattern(Hidden, 6, 0.02f),
            Pattern(FeedForward * Hidden, 7, 0.04f),
            Pattern(Hidden * FeedForward, 8, 0.04f));
        float[] input = Pattern(Height * Width * Hidden, 9, 0.4f);
        float[] modulation = Pattern(6 * Hidden, 10, 0.08f);
        float[] bakedBias = Pattern(Hidden, 11, 0.03f);

        float[] actual = new KandinskyFlashBlock(weights).Forward(input, Height, Width, modulation, bakedBias);
        float[] expected = DirectOracle(weights, input, modulation, bakedBias);

        Assert.Equal(input.Length, actual.Length);
        Assert.NotEqual(input, actual);
        for (int i = 0; i < actual.Length; i++) Assert.InRange(MathF.Abs(actual[i] - expected[i]), 0f, 2e-5f);

        // Captured with PyTorch 2.11 CPU using the upstream fast.py equations, including
        // shifted 31x31 edge neighborhoods and scaled-dot-product attention.
        (int Token, int Channel, float Value)[] reference =
        [
            (0, 0, -0.343920320f), (0, 3, 0.269647330f),
            (1, 1, 0.401762307f), (3, 2, -0.223881572f),
            (255, 0, 0.427438289f), (511, 3, -0.387262195f),
            (991, 2, 0.347521394f), (991, 3, 0.041670941f)
        ];
        foreach (var (token, channel, value) in reference)
            Assert.InRange(MathF.Abs(actual[token * Hidden + channel] - value), 0f, 5e-5f);
    }

    [Fact]
    public void Forward_RejectsIncorrectModulationAndInputShapes()
    {
        var weights = new KandinskyFlashBlockWeights(
            Hidden, Heads, HeadDim, FeedForward, [2, 2, 2],
            new float[3 * HeadDim * Hidden], new float[3 * HeadDim], new float[HeadDim], new float[HeadDim],
            new float[Hidden * HeadDim], new float[Hidden], new float[FeedForward * Hidden], new float[Hidden * FeedForward]);
        var block = new KandinskyFlashBlock(weights);
        Assert.Throws<ArgumentException>(() => block.Forward(new float[Height * Width * Hidden - 1], Height, Width,
            new float[6 * Hidden], new float[Hidden]));
        Assert.Throws<ArgumentException>(() => block.Forward(new float[Height * Width * Hidden], Height, Width,
            new float[6 * Hidden - 1], new float[Hidden]));
    }

    private static float[] DirectOracle(KandinskyFlashBlockWeights weights, float[] input,
        float[] modulation, float[] bakedBias)
    {
        int tokens = Height * Width;
        int attentionDim = weights.Heads * weights.HeadDim;
        float[] attnInput = LayerNormAndModulate(input, modulation, 0);
        float[] qkv = DirectLinear(attnInput, weights.QkvWeight, weights.QkvBias, tokens, Hidden, 3 * attentionDim);
        var q = new float[tokens * attentionDim];
        var k = new float[q.Length];
        var v = new float[q.Length];
        for (int token = 0; token < tokens; token++)
        for (int channel = 0; channel < attentionDim; channel++)
        {
            q[token * attentionDim + channel] = qkv[token * 3 * attentionDim + channel];
            k[token * attentionDim + channel] = qkv[token * 3 * attentionDim + attentionDim + channel];
            v[token * attentionDim + channel] = qkv[token * 3 * attentionDim + 2 * attentionDim + channel];
        }
        for (int token = 0; token < tokens; token++)
        {
            NormalizeAndRotate(q, token, weights.QueryNormWeight, token / Width, token % Width);
            NormalizeAndRotate(k, token, weights.KeyNormWeight, token / Width, token % Width);
        }

        var attention = new float[tokens * attentionDim];
        float scoreScale = 1f / MathF.Sqrt(HeadDim);
        for (int query = 0; query < tokens; query++)
        {
            var scores = new float[tokens];
            float maximum = float.NegativeInfinity;
            int queryRow = query / Width;
            int queryColumn = query % Width;
            int windowTop = Math.Clamp(queryRow - 15, 0, Height - 31);
            int windowLeft = Math.Clamp(queryColumn - 15, 0, Width - 31);
            for (int key = 0; key < tokens; key++)
            {
                int keyRow = key / Width;
                int keyColumn = key % Width;
                if (keyRow < windowTop || keyRow >= windowTop + 31 ||
                    keyColumn < windowLeft || keyColumn >= windowLeft + 31)
                {
                    scores[key] = float.NegativeInfinity;
                    continue;
                }
                float score = 0f;
                for (int channel = 0; channel < HeadDim; channel++)
                    score += q[query * attentionDim + channel] * k[key * attentionDim + channel];
                scores[key] = score * scoreScale;
                maximum = MathF.Max(maximum, scores[key]);
            }
            float denominator = 0f;
            for (int key = 0; key < tokens; key++)
            {
                scores[key] = MathF.Exp(scores[key] - maximum);
                denominator += scores[key];
            }
            for (int key = 0; key < tokens; key++)
            for (int channel = 0; channel < HeadDim; channel++)
                attention[query * attentionDim + channel] += scores[key] / denominator * v[key * attentionDim + channel];
        }

        float[] projected = DirectLinear(attention, weights.AttentionOutWeight, weights.AttentionOutBias,
            tokens, attentionDim, Hidden);
        var afterAttention = new float[input.Length];
        for (int token = 0; token < tokens; token++)
        for (int channel = 0; channel < Hidden; channel++)
        {
            int index = token * Hidden + channel;
            afterAttention[index] = input[index] + projected[index] * modulation[2 * Hidden + channel] + bakedBias[channel];
        }

        float[] ffInput = LayerNormAndModulate(afterAttention, modulation, 3 * Hidden);
        float[] ff = DirectLinear(ffInput, weights.FeedForwardInWeight, ReadOnlySpan<float>.Empty,
            tokens, Hidden, FeedForward);
        for (int i = 0; i < ff.Length; i++) ff[i] = DiffusionOps.GeluExact(ff[i]);
        float[] ffProjected = DirectLinear(ff, weights.FeedForwardOutWeight, ReadOnlySpan<float>.Empty,
            tokens, FeedForward, Hidden);
        for (int token = 0; token < tokens; token++)
        for (int channel = 0; channel < Hidden; channel++)
        {
            int index = token * Hidden + channel;
            afterAttention[index] += ffProjected[index] * modulation[5 * Hidden + channel];
        }
        return afterAttention;
    }

    private static float[] LayerNormAndModulate(float[] input, float[] modulation, int offset)
    {
        var output = new float[input.Length];
        int tokens = input.Length / Hidden;
        for (int token = 0; token < tokens; token++)
        {
            int baseIndex = token * Hidden;
            float mean = 0f;
            for (int channel = 0; channel < Hidden; channel++) mean += input[baseIndex + channel];
            mean /= Hidden;
            float variance = 0f;
            for (int channel = 0; channel < Hidden; channel++)
            {
                float delta = input[baseIndex + channel] - mean;
                variance += delta * delta;
            }
            float inverse = 1f / MathF.Sqrt(variance / Hidden + 1e-5f);
            for (int channel = 0; channel < Hidden; channel++)
                output[baseIndex + channel] = (input[baseIndex + channel] - mean) * inverse *
                    (1f + modulation[offset + Hidden + channel]) + modulation[offset + channel];
        }
        return output;
    }

    private static void NormalizeAndRotate(float[] values, int token, float[] normWeight, int row, int column)
    {
        int offset = token * HeadDim;
        float squareSum = 0f;
        for (int channel = 0; channel < HeadDim; channel++) squareSum += values[offset + channel] * values[offset + channel];
        float inverse = 1f / MathF.Sqrt(squareSum / HeadDim + 1.1920928955078125e-7f);
        for (int channel = 0; channel < HeadDim; channel++) values[offset + channel] *= inverse * normWeight[channel];
        for (int axis = 0; axis < 3; axis++)
        {
            int axisStart = axis * 2;
            int position = axis == 1 ? row : axis == 2 ? column : 0;
            float angle = position;
            float cosine = MathF.Cos(angle);
            float sine = MathF.Sin(angle);
            float first = values[offset + axisStart];
            float second = values[offset + axisStart + 1];
            values[offset + axisStart] = first * cosine - second * sine;
            values[offset + axisStart + 1] = first * sine + second * cosine;
        }
    }

    private static float[] DirectLinear(float[] input, float[] weight, ReadOnlySpan<float> bias,
        int rows, int inputDim, int outputDim)
    {
        var output = new float[rows * outputDim];
        for (int row = 0; row < rows; row++)
        for (int channel = 0; channel < outputDim; channel++)
        {
            float value = bias.IsEmpty ? 0f : bias[channel];
            for (int source = 0; source < inputDim; source++)
                value += input[row * inputDim + source] * weight[channel * inputDim + source];
            output[row * outputDim + channel] = value;
        }
        return output;
    }

    private static float[] Pattern(int count, int salt, float scale)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (((i * 17 + salt * 13) % 29) - 14) * scale / 14f;
        return values;
    }
}
