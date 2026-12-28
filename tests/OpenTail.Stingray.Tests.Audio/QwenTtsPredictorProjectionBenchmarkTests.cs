using System.Diagnostics;
using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsPredictorProjectionBenchmarkTests
{
    [Fact]
    public void WideProjectionMatchesSerialDotProducts()
    {
        const int inputDim = 1024, outputDim = 1024;
        float[] input = Enumerable.Range(0, inputDim).Select(i => (i % 11 - 5) / 7f).ToArray();
        float[] weight = Enumerable.Range(0, inputDim * outputDim).Select(i => (i % 17 - 8) / 13f).ToArray();
        float[] bias = Enumerable.Range(0, outputDim).Select(i => (i % 5 - 2) / 3f).ToArray();
        float[] output = new float[outputDim];
        var projection = new QwenTtsPredictorInputProjection(inputDim, outputDim, weight, bias);
        projection.Project(input, output);
        for (int i = 0; i < outputDim; i++)
        {
            float expected = TensorPrimitives.Dot(input, weight.AsSpan(i * inputDim, inputDim)) + bias[i];
            Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(output[i]));
        }
    }

    [Fact]
    public void RealWideProjectionMatchesSerialAndMeasures()
    {
        string? path = Environment.GetEnvironmentVariable("STINGRAY_BENCH_QWEN_TTS_PREDICTOR");
        Assert.SkipUnless(path is not null && File.Exists(path), "Set STINGRAY_BENCH_QWEN_TTS_PREDICTOR to the 1.7B GGUF.");
        using var model = GgufModel.Open(path!);
        var projection = QwenTtsPredictorInputProjection.Load(model);
        var wt = model.FindTensor("code_pred.mtp_proj.weight")!.Value;
        var bt = model.FindTensor("code_pred.mtp_proj.bias")!.Value;
        float[] weight = new float[checked((int)wt.ElementCount)];
        float[] bias = new float[checked((int)bt.ElementCount)];
        Dequantize.ToFloat32(model.GetTensorData(wt), weight, wt.DType, wt.ElementCount);
        Dequantize.ToFloat32(model.GetTensorData(bt), bias, bt.DType, bt.ElementCount);
        float[] input = Enumerable.Range(0, projection.InputDim).Select(i => (i % 7 - 3) / 10f).ToArray();
        float[] serial = new float[projection.OutputDim];
        float[] parallel = new float[projection.OutputDim];
        void Serial()
        {
            for (int i = 0; i < serial.Length; i++)
                serial[i] = TensorPrimitives.Dot(input, weight.AsSpan(i * input.Length, input.Length)) + bias[i];
        }
        void Candidate() => projection.Project(input, parallel);
        Serial();
        Candidate();
        Assert.Equal(serial, parallel);
        for (int round = 0; round < 5; round++)
        {
            double Run(Action action)
            {
                var watch = Stopwatch.StartNew();
                for (int i = 0; i < 8; i++) action();
                return watch.Elapsed.TotalMilliseconds;
            }
            double a, b;
            if (round % 2 == 0) { a = Run(Serial); b = Run(Candidate); }
            else { b = Run(Candidate); a = Run(Serial); }
            Assert.Equal(serial, parallel);
            Console.WriteLine($"PREDICTOR_PROJECTION round={round} serial_ms={a:F2} candidate_ms={b:F2}");
        }
    }
}
