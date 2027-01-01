
namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// A Whisper linear-layer weight matrix that dispatches to the real hardware F16C kernel
/// (<see cref="F16CNative"/>) when the on-disk tensor was genuinely F16 and the native shim loaded
/// successfully, falling back to the existing parallel-per-row F32 <see cref="SimdKernels.MatVecF32"/>
/// path otherwise (Safetensors-sourced weights, non-Windows/non-x64, or missing/failed native
/// shim). See docs/audio-review-progress.md's ggml/F16C investigation entry: this is the one real
/// win out of this session's several F16/quantization attempts, measured 4.5-4.7x faster on
/// Whisper's actual encoder projection shapes and 2x faster on the decoder's tied LM head.
/// </summary>
public sealed class WhisperLinearWeight
{
    private readonly short[]? _f16Bits;
    private readonly float[]? _f32;
    private readonly int _outDim;
    private readonly int _inDim;

    public int OutDim => _outDim;
    public int InDim => _inDim;

    private WhisperLinearWeight(short[]? f16Bits, float[]? f32, int outDim, int inDim)
    {
        _f16Bits = f16Bits;
        _f32 = f32;
        _outDim = outDim;
        _inDim = inDim;
    }

    internal static WhisperLinearWeight FromArray(float[] weight, int outDim, int inDim) => new(null, weight, outDim, inDim);

    /// <summary>
    /// Builds from a Whisper ggml/GGUF model tensor: uses the real F16C path when the tensor's
    /// on-disk dtype was F16 and the native shim is available, otherwise falls back to the
    /// F32 copy (Safetensors, or F16C unavailable on this machine).
    /// </summary>
    public static WhisperLinearWeight FromTensor(Whisper.WhisperGgmlModel model, string name, int outDim, int inDim)
    {
        bool halves = model.TryGetTensorRawF16(name, out var f16Bits) && F16CNative.IsAvailable;
        float[]? f32 = halves ? null : model.GetTensor(name);
        if ((f32?.Length ?? f16Bits.Length) != (long)outDim * inDim) throw new InvalidDataException($"Tensor '{name}' does not have {outDim} x {inDim} values.");
        return new WhisperLinearWeight(halves ? f16Bits : null, f32, outDim, inDim);
    }

    /// <summary>One row as floats, such as the embedding of one token.</summary>
    public void Row(int row, Span<float> values)
    {
        if (_f32 is not null) _f32.AsSpan(row * _inDim, _inDim).CopyTo(values);
        else TensorPrimitives.ConvertToSingle(MemoryMarshal.Cast<short, Half>(_f16Bits.AsSpan(row * _inDim, _inDim)), values);
    }

    /// <summary>
    /// Batched linear layer: output[seqLen, outDim] = input[seqLen, inDim] @ weight[outDim, inDim]^T.
    /// Same parallel-per-row dispatch shape as the pre-existing F32 path (parallelize over seqLen
    /// when seqLen &gt;= 8; parallelize over output rows instead when seqLen == 1, the decode-step
    /// case, since there's nothing else to parallelize over).
    /// </summary>
    public unsafe void MatVecBatched(ReadOnlySpan<float> input, int seqLen, Span<float> output)
    {
        // The encoder's 1,500 rows are worth unpacking the weights for, a block at a time.
        if (seqLen >= 24 && PackedSgemmF32.IsSupported)
        {
            if (_f32 is not null) { DenseKernels.LinearBatchedNoBias(input, _f32, output, seqLen, _inDim, _outDim); return; }
            fixed (float* pIn = input, pOut = output)
            fixed (short* pW = _f16Bits)
                PackedSgemmF32.GemmQuant(pOut, pIn, (byte*)pW, DType.Float16, seqLen, _outDim, _inDim);
            return;
        }

        if (_f16Bits is { } f16)
        {
            fixed (float* pIn = input, pOut = output)
            fixed (short* pW = f16)
            {
                ushort* wBase = (ushort*)pW;
                if (seqLen == 1)
                {
                    nint inAddr = (nint)pIn, wAddr = (nint)wBase, outAddr = (nint)pOut;
                    int inDim = _inDim, outDim = _outDim;
                    int numChunks = Math.Max(1, Math.Min(Environment.ProcessorCount, (outDim + 63) / 64));
                    int chunkSize = (outDim + numChunks - 1) / numChunks;
                    Parallel.For(0, numChunks, c =>
                    {
                        int oStart = c * chunkSize;
                        int oCount = Math.Min(chunkSize, outDim - oStart);
                        if (oCount <= 0) return;
                        ushort* wChunk = (ushort*)wAddr + (nuint)oStart * (nuint)inDim;
                        float* outChunk = (float*)outAddr + oStart;
                        F16CNative.MatVecRows((float*)inAddr, wChunk, inDim, oCount, outChunk);
                    });
                }
                else
                {
                    nint inAddr = (nint)pIn, wAddr = (nint)wBase, outAddr = (nint)pOut;
                    int inDim = _inDim, outDim = _outDim;
                    int numChunks = Math.Max(1, Math.Min(Environment.ProcessorCount, (seqLen + 3) / 4));
                    int chunkSize = (seqLen + numChunks - 1) / numChunks;
                    Parallel.For(0, numChunks, threadIdx =>
                    {
                        int tStart = threadIdx * chunkSize;
                        int tCount = Math.Min(chunkSize, seqLen - tStart);
                        if (tCount <= 0) return;
                        float* inChunk = (float*)inAddr + (nuint)tStart * (nuint)inDim;
                        float* outChunk = (float*)outAddr + (nuint)tStart * (nuint)outDim;
                        F16CNative.GemmBlock(inChunk, (ushort*)wAddr, outChunk, tCount, inDim, outDim, outDim);
                    });
                }
            }
            return;
        }

        var f32 = _f32!;
        fixed (float* pIn = input, pW = f32, pOut = output)
        {
            if (seqLen >= 8)
            {
                nint inAddr = (nint)pIn, wAddr = (nint)pW, outAddr = (nint)pOut;
                int inDim = _inDim, outDim = _outDim;
                Parallel.For(0, seqLen, t =>
                {
                    float* rowIn = (float*)inAddr + (nuint)t * (nuint)inDim;
                    float* rowOut = (float*)outAddr + (nuint)t * (nuint)outDim;
                    SimdKernels.MatVecF32(rowOut, (float*)wAddr, rowIn, outDim, inDim);
                });
            }
            else
            {
                SimdKernels.MatMulBatchedF32(pOut, pW, pIn, seqLen, _outDim, _inDim);
            }
        }
    }
}
