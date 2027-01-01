using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio;

/// <summary>
/// Tensor source for <c>audio.cpp</c>-packed GGUF checkpoints
/// (<c>general.architecture=audiocpp</c>, <c>audiocpp.tensor_name_format=native</c>):
/// maps real tensor names from <c>audiocpp.tensor_names</c> metadata to underlying tensors,
/// avoiding eager F32 materialization when quantized representations (e.g. Q8_0) are used directly.
/// </summary>
public class AudioCppPackedTensorSource
{
    private readonly GgufModel _model;
    private readonly Dictionary<string, GgufTensorInfo> _byRealName;

    /// <summary>The file itself.</summary>
    internal GgufModel Model => _model;

    /// <param name="rename">Turns a name in the file into the one that the caller asks for, where a model has the same weights under other names.</param>
    public AudioCppPackedTensorSource(GgufModel model, Func<string, string>? rename = null)
    {
        _model = model;
        if (!model.Metadata.TryGetValue("audiocpp.tensor_names", out var namesObj) || namesObj is not object[] names)
        {
            // Names short enough for a GGUF file stand in it as they are.
            if (rename is null && !model.Metadata.ContainsKey("audiocpp.tensor_name_format")) throw new InvalidDataException("Expected an audio.cpp-packed GGUF: neither 'audiocpp.tensor_names' nor 'audiocpp.tensor_name_format' is in its metadata.");
            _byRealName = model.Tensors.ToDictionary(info => rename is null ? info.Name : rename(info.Name), StringComparer.Ordinal);
            return;
        }
        if (names.Length != model.Tensors.Count)
            throw new InvalidDataException($"audiocpp.tensor_names length ({names.Length}) does not match tensor count ({model.Tensors.Count}).");

        _byRealName = new Dictionary<string, GgufTensorInfo>(names.Length, StringComparer.Ordinal);
        for (int i = 0; i < names.Length; i++)
            _byRealName[rename is null ? (string)names[i] : rename((string)names[i])] = model.Tensors[i];
    }

    public float[] GetTensor(string realName)
    {
        if (!_byRealName.TryGetValue(realName, out var info))
            throw new InvalidDataException($"audio.cpp packed GGUF missing required tensor '{realName}'.");
        var bytes = _model.GetTensorData(info);
        var dst = new float[info.ElementCount];
        Cpu.Dequantize.ToFloat32(bytes, dst, info.DType, info.ElementCount);
        return dst;
    }

    /// <summary>One row of a matrix, such as the embedding of one token.</summary>
    public unsafe void ReadRow(string realName, int row, Span<float> values)
    {
        var info = GetRawInfo(realName);
        ArgumentOutOfRangeException.ThrowIfNegative(row);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((long)row, info.ElementCount / values.Length, nameof(row));
        long bytes = DTypeInfo.ByteSize(values.Length, info.DType);
        Cpu.Dequantize.ToFloat32(new ReadOnlySpan<byte>(GetRawDataPtr(realName) + row * bytes, (int)bytes), values, info.DType, values.Length);
    }

    /// <summary>A linear layer whose weights keep the size they are stored in, unless that is FP32: a quarter of the memory of a FP32 copy with Q8_0, half with F16 and BF16, and the same FP32 arithmetic.</summary>
    public unsafe Cpu.PackedLinearF32 GetMatrix(string realName, int outDim, int inDim)
    {
        var info = GetRawInfo(realName);
        if (info.ElementCount != (long)outDim * inDim)
            throw new InvalidDataException($"audio.cpp packed GGUF tensor '{realName}' has {info.ElementCount} values, not {outDim} x {inDim}.");
        if (info.DType == DType.Q8_0 && Cpu.PackedSgemmF32.CanGemmQuant(info.DType, inDim))
            return Cpu.PackedLinearF32.InQ8(new ReadOnlySpan<byte>(GetRawDataPtr(realName), checked((int)(outDim * DTypeInfo.ByteSize(inDim, info.DType)))), null, outDim, inDim);
        return Cpu.PackedSgemmF32.CanGemmStreaming(info.DType, inDim)
            ? Cpu.PackedLinearF32.Stored(info.DType, [((nint)GetRawDataPtr(realName), outDim)], null, inDim)
            : new Cpu.PackedLinearF32(GetTensor(realName), null, outDim, inDim);
    }

    /// <summary>A matrix for a network that runs step by step: in 8 bits when the file has it so, otherwise as floats.</summary>
    public Primitives.DenseMatrix GetStepMatrix(string realName, int outDim, int inDim) => GetRawInfo(realName).DType == DType.Q8_0 && inDim % 32 == 0
        ? Primitives.DenseMatrix.FromStored(GetRawBytes(realName), DType.Q8_0, outDim, inDim)
        : Primitives.DenseMatrix.Create(GetTensor(realName), outDim, inDim, Primitives.DensePrecision.Float32);

    /// <summary>The same without a copy of the 8-bit weights, for a pipeline that keeps the file open.</summary>
    public Primitives.DenseMatrix GetStepMatrixInFile(string realName, int outDim, int inDim) => Primitives.DenseMatrix.FromFile(_model, GetRawInfo(realName), outDim, inDim);

    public bool HasTensor(string realName) => _byRealName.ContainsKey(realName);

    public GgufTensorInfo GetRawInfo(string realName)
    {
        if (!_byRealName.TryGetValue(realName, out var info))
            throw new InvalidDataException($"audio.cpp packed GGUF missing required tensor '{realName}'.");
        return info;
    }

    /// <summary>
    /// The type a language model should read a matrix with <paramref name="columns"/> columns in: its own when it is block-quantised, so that it
    /// is used in place through <see cref="GetRawDataPtr"/>, as in any GGUF model; otherwise FP32, a copy. A FP32 copy of a Q8_0 matrix is four
    /// times the size, and every token then streams all of it from memory.
    /// </summary>
    public DType InPlaceMatrixType(string realName, int columns)
    {
        var type = GetRawInfo(realName).DType;
        int block = DTypeInfo.BlockSize(type);
        return block > 1 && columns % block == 0 ? type : DType.Float32;
    }

    public unsafe byte* GetRawDataPtr(string realName)
    {
        if (!_byRealName.TryGetValue(realName, out var info))
            throw new InvalidDataException($"audio.cpp packed GGUF missing required tensor '{realName}'.");
        return _model.GetTensorDataPtr(info);
    }

    /// <summary>Copies the raw, un-dequantized on-disk tensor bytes into an owned byte array,
    /// validating that its on-disk DType matches <paramref name="expectedDType"/> if specified.</summary>
    public byte[] GetRawBytes(string realName, DType? expectedDType = null)
    {
        if (!_byRealName.TryGetValue(realName, out var info))
            throw new InvalidDataException($"audio.cpp packed GGUF missing required tensor '{realName}'.");
        if (expectedDType.HasValue && info.DType != expectedDType.Value)
            throw new InvalidDataException($"audio.cpp packed GGUF tensor '{realName}' has dtype {info.DType}, expected {expectedDType.Value}.");
        return _model.GetTensorData(info).ToArray();
    }
}
