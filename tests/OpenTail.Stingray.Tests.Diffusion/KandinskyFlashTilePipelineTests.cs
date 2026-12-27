using OpenTail.Stingray.Diffusion.KandinskyImageSR;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyFlashTilePipelineTests
{
    [Fact]
    public void PredictLatents_ConvertsLayoutAndSubtractsScaledFlow()
    {
        const int height = 4, width = 6, channels = 16, plane = height * width;
        float[] input = Enumerable.Range(0, channels * plane).Select(i => (float)i).ToArray();
        bool embedded = false, forwarded = false;
        float[] result = KandinskyFlashTilePipeline.PredictLatents(input, height, width, 0.25f,
            (values, h, w) =>
            {
                embedded = true;
                Assert.Equal((height, width), (h, w));
                for (int i = 0; i < plane; i++)
                for (int c = 0; c < channels; c++)
                    Assert.Equal(input[c * plane + i], values[i * channels + c]);
                return values;
            },
            (tokens, h, w, t) =>
            {
                forwarded = true;
                Assert.Equal((2, 3), (h, w));
                Assert.Equal(250f, t);
                float[] flow = tokens.Select(v => v + 4).ToArray();
                return new KandinskyFlashGrid(flow, 1, height, width, channels, 0);
            });

        Assert.True(embedded && forwarded);
        for (int i = 0; i < input.Length; i++)
            Assert.Equal(input[i] - 0.25f * (input[i] + 4), result[i]);
    }

    [Fact]
    public void PredictLatents_RejectsInvalidInputsAndPredictionShape()
    {
        float[] input = new float[16 * 4];
        static float[] Embed(float[] values, int h, int w) => values;
        static KandinskyFlashGrid WrongShape(float[] values, int h, int w, float t) =>
            new(values, 1, 2, 3, 16, 0);
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyFlashTilePipeline.PredictLatents(input, 2, 2, float.NaN, Embed, WrongShape));
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyFlashTilePipeline.PredictLatents(input, 1, 4, 0.5f, Embed, WrongShape));
        Assert.Throws<ArgumentException>(() => KandinskyFlashTilePipeline.PredictLatents([], 2, 2, 0.5f, Embed, WrongShape));
        Assert.Throws<InvalidDataException>(() => KandinskyFlashTilePipeline.PredictLatents(input, 2, 2, 0.5f, Embed, WrongShape));
    }
}
