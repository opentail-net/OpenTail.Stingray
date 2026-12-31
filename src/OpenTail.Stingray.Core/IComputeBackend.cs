namespace OpenTail.Stingray.Core;

/// <summary>Reduced-precision variants available for SGEMM dispatch.</summary>
public enum SgemmPrecision
{
    Fp32,
    Fp16,
    Bf16,
    Int8Fp16,
    Fp8E4M3,
}

/// <summary>Writes the half-precision values from number <paramref name="first"/> on into <paramref name="part"/>, as many as fit. It must not read
/// <paramref name="part"/>, which may be device memory: that is very slow.</summary>
public delegate void HalfFill(long first, Span<Half> part);

/// <summary>Copies raw tensor bytes starting at <paramref name="first"/> into the supplied part.</summary>
public delegate void RawFill(long first, Span<byte> part);

/// <summary>
/// Abstraction over a compute device (CPU, Vulkan GPU, etc.).
/// Implementations perform tensor operations on their respective hardware.
/// </summary>
public interface IComputeBackend : IDisposable
{
    string Name { get; }

    /// <summary>Best SGEMM precision the backend supports for ZImage DiT.</summary>
    SgemmPrecision BestSgemmPrecision { get; }

    /// <summary>True when <see cref="Sgemm(Tensor, Tensor, Tensor, int, int, int)"/> accepts a B operand
    /// uploaded via <see cref="UploadRaw"/> as GGUF Q3_K/Q4_K blocks (dequantized in the kernel).</summary>
    bool SupportsQuantizedSgemm => false;

    /// <summary>True when <see cref="Sgemm(Tensor, Tensor, Tensor, int, int, int)"/> accepts an fp32 A
    /// with a B operand uploaded via <see cref="UploadBf16"/> (bf16 weights widened in the kernel).</summary>
    bool SupportsBf16WeightSgemm => false;

    /// <summary>True when <see cref="Sgemm(Tensor, Tensor, Tensor, int, int, int)"/> accepts an fp32 A
    /// with a B operand uploaded via <see cref="UploadFp8"/> (E4M3 weights widened in the kernel).</summary>
    bool SupportsFp8WeightSgemm => false;

    // --- Memory management ---

    /// <summary>Allocate a tensor of the given shape, initialized to zero.
    /// When <paramref name="exact"/> is true, the backend should bypass any allocator
    /// rounding/pooling — intended for permanent (session-lifetime) weight uploads.</summary>
    Tensor Allocate(TensorShape shape, DType dtype = DType.Float32, bool exact = false);

    /// <summary>Allocate a pinned host-visible buffer accessible from both CPU and GPU.</summary>
    Tensor AllocatePinned(TensorShape shape, DType dtype = DType.Float32) => Allocate(shape, dtype);

    /// <summary>Write float data directly into a host-visible / pinned tensor without command buffer transfers.</summary>
    void WritePinned(Tensor tensor, ReadOnlySpan<float> data) => throw new NotSupportedException();

    /// <summary>Free a tensor's backing memory.</summary>
    void Free(Tensor tensor);

    /// <summary>Copy data to the backend device, returning a new tensor.
    /// See <see cref="Allocate"/> for <paramref name="exact"/> semantics.</summary>
    Tensor Upload(ReadOnlySpan<float> data, TensorShape shape, bool exact = false);

    /// <summary>Copy data back from the backend device.</summary>
    void Download(Tensor src, Span<float> dst);

    /// <summary>Copy fp16 data to the backend device, returning a Float16 tensor.</summary>
    Tensor UploadHalf(ReadOnlySpan<Half> data, TensorShape shape);

    /// <summary>A new Float16 tensor whose values <paramref name="fill"/> writes, so that weights stored as something else need no array of their own: where the
    /// device's memory can be written directly, they are converted into it. The parts are written several at a time and in no fixed order.</summary>
    Tensor UploadHalf(TensorShape shape, HalfFill fill)
    {
        const int Part = 1 << 20;
        var values = GC.AllocateUninitializedArray<Half>(checked((int)shape.ElementCount));
        Parallel.For(0, (values.Length + Part - 1) / Part, i => fill((long)i * Part, values.AsSpan(i * Part, Math.Min(Part, values.Length - i * Part))));
        return UploadHalf(values, shape);
    }

    /// <summary>Whether one thread may upload, inside <see cref="UploadBeside"/>, while another one computes on this device.</summary>
    bool CanUploadBeside => false;

    /// <summary>Runs <paramref name="uploads"/> on the calling thread while another thread may be computing on this device. Only where
    /// <see cref="CanUploadBeside"/>, and only uploads, or giving back tensors that no work under way uses: anything that computes on the device would disturb the other thread.</summary>
    void UploadBeside(Action uploads) => throw new NotSupportedException();

    /// <summary>Copy fp16 data back from a Float16 tensor on the backend device.</summary>
    void DownloadHalf(Tensor src, Span<Half> dst);

    /// <summary>Copy bf16 data (as raw ushort bits) to the backend device, returning a BFloat16 tensor.</summary>
    Tensor UploadBf16(ReadOnlySpan<ushort> data, TensorShape shape);

    /// <summary>Copy bf16 data back from a BFloat16 tensor on the backend device.</summary>
    void DownloadBf16(Tensor src, Span<ushort> dst);

    /// <summary>Copy fp8 E4M3 data (one byte per element) to the backend device, returning a Float8E4M3 tensor.</summary>
    Tensor UploadFp8(ReadOnlySpan<byte> data, TensorShape shape);

    /// <summary>Copy fp8 E4M3 data back from a Float8E4M3 tensor on the backend device.</summary>
    void DownloadFp8(Tensor src, Span<byte> dst);

    /// <summary>Upload raw quantized bytes to a device-local GPU buffer.
    /// See <see cref="Allocate"/> for <paramref name="exact"/> semantics.</summary>
    Tensor UploadRaw(ReadOnlySpan<byte> data, TensorShape shape, DType dtype, bool exact = false);

    /// <summary>Uploads a raw tensor in parts. Backends may fill device-visible memory directly.</summary>
    Tensor UploadRaw(TensorShape shape, DType dtype, long bytes, RawFill fill)
    {
        var data = GC.AllocateUninitializedArray<byte>(checked((int)bytes));
        fill(0, data);
        return UploadRaw(data, shape, dtype);
    }

    /// <summary>True if the backend supports GPU-side dequantization of Q4_K/Q5_K weights.</summary>
    bool SupportsGpuDequant { get; }

    /// <summary>GPU-side dequantize Q5_K raw bytes → fp16 output.</summary>
    void DequantQ5KM(Tensor src, Tensor dst, int numBlocks);

    /// <summary>GPU-side dequantize Q4_K raw bytes → fp16 output.</summary>
    void DequantQ4KM(Tensor src, Tensor dst, int numBlocks);

    // --- Core math operations ---

    /// <summary>Matrix-vector multiply: output[i] = sum_j(matrix[i,j] * vector[j]).</summary>
    void MatMul(Tensor output, Tensor matrix, Tensor vector);

    /// <summary>Element-wise addition in-place: dst += src.</summary>
    void AddInPlace(Tensor dst, Tensor src);

    /// <summary>Element-wise multiplication: output = a * b.</summary>
    void ElementwiseMul(Tensor output, Tensor a, Tensor b);

    /// <summary>Apply RMS-norm: x = (x / rms(x)) * weight.</summary>
    void RmsNorm(Tensor output, Tensor x, Tensor weight, float eps = 1e-5f);

    /// <summary>Softmax in-place along the last dimension.</summary>
    void Softmax(Tensor x);

    /// <summary>Apply SiLU (x * sigmoid(x)) activation in-place.</summary>
    void SiLU(Tensor x);

    /// <summary>
    /// Apply rotary positional embedding in-place.
    /// <paramref name="neox"/> selects rotation convention: false = LLaMA interleaved (pairs (2i, 2i+1)),
    /// true = NEOX/half (pairs (i, i + headDim/2)) used by Qwen, Phi, Gemma, Falcon, etc.
    /// </summary>
    void RoPE(Tensor x, int position, int headDim, float ropeTheta = 10000f, bool neox = false);

    /// <summary>
    /// General matrix multiply: C[M,N] = A[M,K] × B[N,K]^T
    /// A is activations [M rows, K cols], B is weight matrix [N rows, K cols] stored row-major.
    /// Used for transformer projections where nBatch > 1.
    /// </summary>
    void Sgemm(Tensor C, Tensor A, Tensor B, int M, int K, int N);

    /// <summary>
    /// General matrix multiply with an element offset into buffer A: C[M,N] = A[offset..][M,K] × B[N,K]^T.
    /// Allows reading contiguous rows of A starting at a row offset (e.g. image stream starting at row nTxt)
    /// without an intermediate copy buffer.
    /// </summary>
    void Sgemm(Tensor C, Tensor A, Tensor B, int M, int K, int N, int inputRowOffsetElements)
    {
        if (inputRowOffsetElements == 0)
            Sgemm(C, A, B, M, K, N);
        else
            throw new NotSupportedException("inputRowOffsetElements != 0 not supported on this backend");
    }

    /// <summary>Several products of one input A [M, K], each C [M, N] = A x B^T: the numbers of one <see cref="Sgemm(Tensor, Tensor, Tensor, int, int, int)"/> each,
    /// but a backend may prepare the input only once. No output may be the input.</summary>
    void SgemmEach(Tensor A, int M, int K, ReadOnlySpan<(Tensor C, Tensor B, int N)> products)
    {
        foreach (var (output, weights, n) in products) Sgemm(output, A, weights, M, K, n);
    }

    /// <summary>
    /// Full-sequence self-attention: softmax(Q×K^T / sqrt(headDim)) × V
    /// q, k, v: [nTok, nHeads * headDim] with interleaved layout [tok*nHeads + head, headDim]
    /// output: [nTok, nHeads * headDim] same layout
    /// </summary>
    void FullSeqAttention(Tensor output, Tensor q, Tensor k, Tensor v,
                          int nTok, int nHeads, int headDim, float scale);

    /// <summary>Wait for all queued operations to complete.</summary>
    void Synchronize();

    // --- Gemma 4 kernel surface (Phase 7) -----------------------------------
    //
    // Default-throw stubs so CPU/Vulkan backends compile without supporting
    // these ops. CudaBackend overrides each with a real NVRTC kernel launch.
    // Forward-pass wiring lands in Phase 8.

    /// <summary>
    /// Fused tanh-approximate GELU(gate) * up, in place into <paramref name="gate"/>.
    /// Gemma-style FFN activation:
    /// <c>gate[i] = 0.5 * g * (1 + tanh(sqrt(2/π) * (g + 0.044715 * g^3))) * up[i]</c>.
    /// </summary>
    void GeluTanhMul(Tensor gate, Tensor up) =>
        throw new NotSupportedException($"{nameof(GeluTanhMul)} is not supported by this backend.");

    /// <summary>
    /// Fused SiLU(gate) * up, in place into <paramref name="gate"/>: real implementation already
    /// exists on <c>VulkanBackend</c> but was never exposed on this interface until Z-Image-
    /// Turbo's own GPU-residency work needed it (docs/075) -- SwiGLU-style FFN activation:
    /// <c>gate[i] = g / (1 + exp(-g)) * up[i]</c>.
    /// </summary>
    void SiLuMul(Tensor gate, Tensor up) =>
        throw new NotSupportedException($"{nameof(SiLuMul)} is not supported by this backend.");

    /// <summary>
    /// In-place final-logit softcap: <c>x[i] = tanh(x[i] / cap) * cap</c>.
    /// Used by Gemma 4 to clip extreme logits before sampling.
    /// </summary>
    void SoftcapInPlace(Tensor x, float cap) =>
        throw new NotSupportedException($"{nameof(SoftcapInPlace)} is not supported by this backend.");

    /// <summary>
    /// Sliding-window attention. Iterates K/V positions over
    /// <c>[max(0, position+1-windowSize), position+1)</c> with per-layer
    /// <paramref name="headDim"/>. Used by Gemma 4 SWA layers.
    /// </summary>
    void AttentionSwa(Tensor q, Tensor kCache, Tensor vCache, Tensor output,
                      Tensor? scoresScratch,
                      int position, int windowSize, int headDim,
                      int numHeads, int numKvHeads, int maxSeqLen) =>
        throw new NotSupportedException($"{nameof(AttentionSwa)} is not supported by this backend.");
}
