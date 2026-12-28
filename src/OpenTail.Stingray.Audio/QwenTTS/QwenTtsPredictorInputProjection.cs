using System.Numerics.Tensors;

namespace OpenTail.Stingray.Audio.QwenTTS;

/// <summary>Maps talker embeddings into the code predictor's hidden space when the widths differ.</summary>
internal sealed class QwenTtsPredictorInputProjection
{
    private readonly float[]? _weight;
    private readonly float[]? _bias;

    internal int InputDim { get; }
    internal int OutputDim { get; }

    internal QwenTtsPredictorInputProjection(int inputDim, int outputDim, float[]? weight, float[]? bias)
    {
        if (inputDim <= 0 || outputDim <= 0 ||
            (weight is null ? inputDim != outputDim || bias is not null :
             weight.LongLength != (long)inputDim * outputDim || bias?.Length != outputDim))
            throw new InvalidDataException("Invalid Qwen TTS code predictor input projection dimensions.");
        InputDim = inputDim;
        OutputDim = outputDim;
        _weight = weight;
        _bias = bias;
    }

    internal static QwenTtsPredictorInputProjection Load(GgufModel model)
    {
        var codec = model.FindTensor("talker.codec_embd.weight")
            ?? throw new InvalidDataException("Qwen TTS is missing the talker codec embedding.");
        var head = model.FindTensor("code_pred.lm_head.0.weight")
            ?? throw new InvalidDataException("Qwen TTS is missing the code predictor head.");
        if (codec.NDimensions != 2 || head.NDimensions != 2)
            throw new InvalidDataException("Qwen TTS codec embedding and predictor head must be matrices.");
        int inputDim = checked((int)codec.Dimensions[0]);
        int outputDim = checked((int)head.Dimensions[0]);
        var weight = model.FindTensor("code_pred.mtp_proj.weight");
        var bias = model.FindTensor("code_pred.mtp_proj.bias");
        if (weight is null && bias is null)
            return new(inputDim, outputDim, null, null);
        if (weight is null || bias is null || weight.Value.NDimensions != 2 ||
            weight.Value.Dimensions[0] != inputDim || weight.Value.Dimensions[1] != outputDim)
            throw new InvalidDataException("Invalid Qwen TTS code predictor projection tensors.");
        return new(inputDim, outputDim, Read(model, weight.Value), Read(model, bias.Value));
    }

    private static float[] Read(GgufModel model, GgufTensorInfo tensor)
    {
        var result = new float[checked((int)tensor.ElementCount)];
        Dequantize.ToFloat32(model.GetTensorData(tensor), result, tensor.DType, tensor.ElementCount);
        return result;
    }

    internal void Project(ReadOnlySpan<float> input, Span<float> output)
    {
        if (input.Length != InputDim || output.Length != OutputDim)
            throw new ArgumentException("Qwen TTS code predictor projection row has an invalid width.");
        if (_weight is null)
        {
            input.CopyTo(output);
            return;
        }
        if ((long)InputDim * OutputDim >= 1_000_000)
        {
            // Independent output rows retain the same dot products as the serial path.
            float[] row = input.ToArray();
            float[] result = new float[OutputDim];
            Cpu.SimdKernels.ParallelForCapped(0, OutputDim, i =>
                result[i] = TensorPrimitives.Dot(row, _weight.AsSpan(i * InputDim, InputDim)) + _bias![i]);
            result.CopyTo(output);
            return;
        }
        for (int i = 0; i < OutputDim; i++)
            output[i] = TensorPrimitives.Dot(input, _weight.AsSpan(i * InputDim, InputDim)) + _bias![i];
    }
}
