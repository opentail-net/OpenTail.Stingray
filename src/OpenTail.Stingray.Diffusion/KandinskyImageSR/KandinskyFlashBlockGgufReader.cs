using System.Buffers.Binary;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>
/// Opens a Kandinsky ImageSR Flash GGUF, validates its complete metadata inventory, then expands
/// only the requested visual block into F32 weights. The full 47-block model is never materialized.
/// </summary>
internal sealed class KandinskyFlashBlockGgufReader : IDisposable
{
    private readonly GgufModel _model;
    private readonly KandinskyImageSrGguf.Inventory _inventory;
    private bool _disposed;

    internal KandinskyFlashBlockGgufReader(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        _model = GgufModel.Open(path);
        try
        {
            int shardCount = _model.Tensors.Count == 0 ? 1 : _model.Tensors.Max(tensor => tensor.ShardIndex) + 1;
            var index = new GgufIndex(_model.Header, _model.Metadata, _model.Tensors, new long[shardCount]);
            _inventory = KandinskyImageSrGguf.ValidateIndex(index);
        }
        catch
        {
            _model.Dispose();
            throw;
        }
    }

    /// <summary>Number of Flash visual blocks described by the validated GGUF.</summary>
    internal int BlockCount => _inventory.Config.NumVisualBlocks;

    /// <summary>Loads the small input projection used to patchify a channel-last latent image.</summary>
    internal KandinskyFlashPatchEmbedding LoadPatchEmbedding()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        KandinskyImageSrGguf.Config config = _inventory.Config;
        if (config.PatchSize.Length != 3 || config.PatchSize[0] != 1)
            throw new NotSupportedException("Kandinsky ImageSR patch embedding requires a single-frame patch.");
        return new KandinskyFlashPatchEmbedding(config.PatchSize[1], config.PatchSize[2], config.InVisualDim,
            config.ModelDim, ReadFloatTensor("visual_embeddings.in_layer.weight"),
            ReadFloatTensor("visual_embeddings.in_layer.bias"));
    }

    /// <summary>
    /// Loads the shared projections and time table. Visual blocks are decoded on demand during
    /// each forward pass. The reader must remain open until the pass completes.
    /// </summary>
    internal KandinskyFlashTransformer LoadStreamingTransformer()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        KandinskyImageSrGguf.Config config = _inventory.Config;
        if (config.PatchSize.Length != 3 || config.PatchSize[0] != 1)
            throw new NotSupportedException("Kandinsky ImageSR requires a single-frame patch.");
        return new KandinskyFlashTransformer([], config.ModelDim, config.TimeDim, config.BakedTimesteps,
            ReadFloatTensor("time_embed_table"), ReadFloatTensor("bridge.weight"), ReadFloatTensor("bridge_bias"),
            ReadFloatTensor("out_layer.modulation.out_layer.weight"), ReadFloatTensor("out_layer.modulation.out_layer.bias"),
            ReadFloatTensor("out_layer.out_layer.weight"), ReadFloatTensor("out_layer.out_layer.bias"),
            config.PatchSize[1], config.PatchSize[2], config.OutVisualDim, LoadLayer);
    }

    private KandinskyFlashLayer LoadLayer(int blockIndex)
    {
        string prefix = $"visual_transformer_blocks.{blockIndex}";
        return new KandinskyFlashLayer(new KandinskyFlashBlock(LoadBlock(blockIndex)),
            ReadFloatTensor($"{prefix}.visual_modulation_table"), ReadFloatTensor($"{prefix}.xattn_bias_table"));
    }

    /// <summary>
    /// Loads exactly one selected Flash block. The returned arrays are F32 and independent of the
    /// GGUF mapping. Callers can discard them before loading another block to bound expanded weight
    /// memory to one layer.
    /// </summary>
    internal KandinskyFlashBlockWeights LoadBlock(int blockIndex)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)blockIndex >= (uint)BlockCount)
            throw new ArgumentOutOfRangeException(nameof(blockIndex), blockIndex,
                $"Kandinsky ImageSR Flash block index must be in [0, {BlockCount - 1}].");

        KandinskyImageSrGguf.Config config = _inventory.Config;
        string prefix = $"visual_transformer_blocks.{blockIndex}";
        int heads = config.FlashHeads[blockIndex];
        int feedForwardDim = config.FlashFeedForwardDims[blockIndex];

        var weights = new KandinskyFlashBlockWeights(
            config.ModelDim,
            heads,
            128,
            feedForwardDim,
            config.AxesDims,
            ReadFloatTensor($"{prefix}.self_attention.qkv.weight", DType.Q8_0),
            ReadFloatTensor($"{prefix}.self_attention.qkv.bias"),
            ReadFloatTensor($"{prefix}.self_attention.query_norm.weight"),
            ReadFloatTensor($"{prefix}.self_attention.key_norm.weight"),
            ReadFloatTensor($"{prefix}.self_attention.out_layer.weight", DType.Q8_0),
            ReadFloatTensor($"{prefix}.self_attention.out_layer.bias"),
            ReadFloatTensor($"{prefix}.feed_forward.in_layer.weight", DType.Q8_0),
            ReadFloatTensor($"{prefix}.feed_forward.out_layer.weight", DType.Q8_0));

        weights.Validate();
        return weights;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _model.Dispose();
    }

    private float[] ReadFloatTensor(string name, DType? expectedDType = null)
    {
        GgufTensorInfo? maybeTensor = _model.FindTensor(name);
        if (maybeTensor is not { } tensor)
            throw new InvalidDataException($"Validated Kandinsky inventory no longer contains tensor '{name}'.");
        if (expectedDType is DType dtype && tensor.DType != dtype)
            throw new InvalidDataException($"Kandinsky tensor '{name}' has dtype {tensor.DType}, expected {dtype}.");
        return KandinskyFlashTensorDecoder.DecodeToF32(tensor, _model.GetTensorData(tensor));
    }
}

/// <summary>F16/F32/Q8_0 tensor conversion used by the block-at-a-time reader.</summary>
internal static class KandinskyFlashTensorDecoder
{
    internal static float[] DecodeToF32(GgufTensorInfo tensor, ReadOnlySpan<byte> source)
    {
        if (tensor.NDimensions <= 0 || tensor.NDimensions != tensor.Dimensions.Length ||
            tensor.Dimensions.Any(dimension => dimension <= 0))
            throw new InvalidDataException($"Kandinsky tensor '{tensor.Name}' has an invalid shape.");
        long count64;
        try
        {
            count64 = tensor.ElementCount;
        }
        catch (OverflowException exception)
        {
            throw new InvalidDataException($"Kandinsky tensor '{tensor.Name}' element count overflows Int64.", exception);
        }
        if (count64 > int.MaxValue)
            throw new InvalidDataException($"Kandinsky tensor '{tensor.Name}' is too large to materialize as one F32 array.");
        int count = checked((int)count64);

        switch (tensor.DType)
        {
            case DType.Q8_0:
            {
                if (count % 32 != 0)
                    throw new InvalidDataException($"Kandinsky Q8_0 tensor '{tensor.Name}' has {count} elements, not a multiple of 32.");
                int requiredBytes = checked(count / 32 * 34);
                RequireByteLength(tensor, source, requiredBytes);
                var result = new float[count];
                FastVectorTypeConverter.ConvertQ8_0ToF32(source, result);
                return result;
            }
            case DType.Float16:
            {
                int requiredBytes = checked(count * sizeof(ushort));
                RequireByteLength(tensor, source, requiredBytes);
                var result = new float[count];
                FastVectorTypeConverter.ConvertF16ToF32(source, result);
                return result;
            }
            case DType.Float32:
            {
                int requiredBytes = checked(count * sizeof(float));
                RequireByteLength(tensor, source, requiredBytes);
                var result = new float[count];
                if (BitConverter.IsLittleEndian)
                {
                    MemoryMarshal.Cast<byte, float>(source).CopyTo(result);
                }
                else
                {
                    for (int i = 0; i < count; i++)
                    {
                        int bits = BinaryPrimitives.ReadInt32LittleEndian(source.Slice(i * sizeof(float), sizeof(float)));
                        result[i] = BitConverter.Int32BitsToSingle(bits);
                    }
                }
                return result;
            }
            default:
                throw new InvalidDataException($"Kandinsky tensor '{tensor.Name}' has unsupported dtype {tensor.DType}.");
        }
    }

    private static void RequireByteLength(GgufTensorInfo tensor, ReadOnlySpan<byte> source, int requiredBytes)
    {
        if (source.Length != requiredBytes)
            throw new InvalidDataException(
                $"Kandinsky tensor '{tensor.Name}' has {source.Length} bytes, expected {requiredBytes} for {tensor.DType}.");
    }
}
