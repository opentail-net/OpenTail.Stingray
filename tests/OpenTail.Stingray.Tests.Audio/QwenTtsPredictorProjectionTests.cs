using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsPredictorProjectionTests
{
    [Fact]
    public void IdentityPreservesRows()
    {
        var projection = new QwenTtsPredictorInputProjection(3, 3, null, null);
        float[] output = new float[3];
        projection.Project([1, 2, 3], output);
        Assert.Equal([1f, 2f, 3f], output);
    }

    [Fact]
    public void AppliesOutputMajorWeightsAndBias()
    {
        var projection = new QwenTtsPredictorInputProjection(3, 2, [1, 2, 3, -1, 0, 2], [4, 5]);
        float[] output = new float[2];
        projection.Project([2, 3, 4], output);
        Assert.Equal([24f, 11f], output);
        Assert.Throws<ArgumentException>(() => projection.Project([1, 2], new float[2]));
    }

    [Fact]
    public void RejectsMissingOrMalformedProjection()
    {
        Assert.Throws<InvalidDataException>(() => new QwenTtsPredictorInputProjection(3, 2, null, null));
        Assert.Throws<InvalidDataException>(() => new QwenTtsPredictorInputProjection(3, 2, [1], [0, 0]));
    }

    [Fact]
    public void RealSeventeenBProjectionMatchesTensorValues()
    {
        string? path = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN_TTS_17B");
        Assert.SkipUnless(path is not null && File.Exists(path), "Set STINGRAY_TEST_QWEN_TTS_17B to a 1.7B talker GGUF.");
        using var model = GgufModel.Open(path!);
        var projection = QwenTtsPredictorInputProjection.Load(model);
        Assert.Equal(2048, projection.InputDim);
        Assert.Equal(1024, projection.OutputDim);
        float[] input = Enumerable.Range(0, 2048).Select(i => (i % 7 - 3) / 10f).ToArray();
        float[] output = new float[1024];
        projection.Project(input, output);

        var weight = model.FindTensor("code_pred.mtp_proj.weight")!.Value;
        var bias = model.FindTensor("code_pred.mtp_proj.bias")!.Value;
        float[] w = new float[checked((int)weight.ElementCount)];
        float[] b = new float[checked((int)bias.ElementCount)];
        Dequantize.ToFloat32(model.GetTensorData(weight), w, weight.DType, weight.ElementCount);
        Dequantize.ToFloat32(model.GetTensorData(bias), b, bias.DType, bias.ElementCount);
        foreach (int row in new[] { 0, 1, 511, 1023 })
        {
            double expected = b[row];
            for (int i = 0; i < input.Length; i++) expected += (double)input[i] * w[row * input.Length + i];
            Assert.InRange(Math.Abs(output[row] - expected), 0, 0.0001);
        }
    }
}
