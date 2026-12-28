using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsTextProjectionTests
{
    [Fact]
    public void BatchedProjectionMatchesScalarAndPreservesRepeatedIds()
    {
        const int dim = QwenTtsTalkerPromptBuilder.TextEmbedDim, width = 7;
        var rng = new Random(91);
        float[] Values(int n, float scale) => Enumerable.Range(0, n)
            .Select(_ => ((float)rng.NextDouble() - 0.5f) * scale).ToArray();
        var w = new QwenTtsTalkerPromptBuilder.Weights
        {
            TextEmbd = Values(3 * dim, 0.2f), Fc1Weight = Values(dim * dim, 0.02f),
            Fc1Bias = Values(dim, 0.02f), Fc2Weight = Values(width * dim, 0.02f),
            Fc2Bias = Values(width, 0.02f), CodecEmbd = [], Specials = new(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        };
        int[] ids = [2, 0, 2, 1];
        var actual = QwenTtsTalkerPromptBuilder.ProjectTextIds(w, ids);
        Assert.Equal(ScalarProject(w, ids), actual);
        Assert.Equal(actual[..width], actual[(2 * width)..(3 * width)]);
        Assert.Empty(QwenTtsTalkerPromptBuilder.ProjectTextIds(w, []));
    }
    private static float[] ScalarProject(QwenTtsTalkerPromptBuilder.Weights w, IReadOnlyList<int> ids)
    {
        const int dim = QwenTtsTalkerPromptBuilder.TextEmbedDim;
        int width = w.HiddenDim;
        var output = new float[ids.Count * width];
        for (int row = 0; row < ids.Count; row++)
        {
            var h = new float[dim];
            for (int o = 0; o < dim; o++)
            {
                float sum = w.Fc1Bias[o];
                for (int k = 0; k < dim; k++) sum += w.Fc1Weight[o * dim + k] * w.TextEmbd[ids[row] * dim + k];
                h[o] = sum / (1f + MathF.Exp(-sum));
            }
            for (int o = 0; o < width; o++)
            {
                float sum = w.Fc2Bias[o];
                for (int k = 0; k < dim; k++) sum += w.Fc2Weight[o * dim + k] * h[k];
                output[row * width + o] = sum;
            }
        }
        return output;
    }

    [Fact]
    public void RealProjectionBenchmark()
    {
        string? path = Environment.GetEnvironmentVariable("STINGRAY_BENCH_QWEN_TTS");
        Assert.SkipUnless(path is not null && File.Exists(path), "Set STINGRAY_BENCH_QWEN_TTS to a talker GGUF.");
        using var model = GgufModel.Open(path!);
        var weights = QwenTtsTalkerPromptBuilder.Weights.Load(model);
        int[] ids = Enumerable.Range(0, 64).ToArray();
        for (int run = 0; run < 3; run++)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var expected = ScalarProject(weights, ids);
            double scalar = sw.Elapsed.TotalMilliseconds;
            sw.Restart();
            var actual = QwenTtsTalkerPromptBuilder.ProjectTextIds(weights, ids);
            double parallel = sw.Elapsed.TotalMilliseconds;
            Assert.Equal(expected, actual);
            Console.WriteLine($"Qwen TTS projection run {run + 1}: scalar {scalar:F1} ms, parallel {parallel:F1} ms");
        }
    }

}
