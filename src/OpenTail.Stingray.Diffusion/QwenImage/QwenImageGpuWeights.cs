using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.QwenImage;

/// <summary>
/// GPU-resident VRAM representation of Qwen Image's 60-layer MM-DiT weights (docs/094 Phase 2).
///
/// <para>Architecture confirmed by direct inspection of <see cref="QwenImageModel"/> (real
/// checkpoint tensor names, not guessed): <c>HeadDim=128</c> -- the SAME head dimension as
/// FLUX.1/FLUX.2, so this port reuses the existing <c>MultiHeadAttentionTiled128</c>/<c>SgemmF16</c>
/// Vulkan kernels directly, unlike SD1.5 (which genuinely needed new
/// <c>MultiHeadAttentionTiled40/80/160</c> shader variants for its non-64/128 head dims). The joint
/// attention shape (separate img/txt Q/K/V projections, per-stream QK-RMSNorm, concatenated
/// [txt;img] sequence, 3D-RoPE) mirrors FLUX.2's double-stream block closely enough that
/// <see cref="Flux2.Flux2GpuWeights"/> is the direct structural template for this class.</para>
///
/// <para>Real, checkpoint-confirmed differences from FLUX.2 (see <see cref="QwenImageModel"/>'s own
/// doc comments, each citing a real bug found against the actual tensor names/shapes, not assumed):
/// <list type="bullet">
/// <item>Per-block AdaLN modulation (<c>img_mod.1</c>/<c>txt_mod.1</c>, <c>[6*d, d]</c> each) --
/// NOT FLUX.2's shared-across-all-blocks modulation.</item>
/// <item>Pre-modulation norm is an explicit affine-free LayerNorm (<c>LayerNormNoAffine</c>) applied
/// BEFORE <c>Flux::modulate</c>, not a direct modulate of the raw residual stream.</item>
/// <item>Plain GELU FFN (<c>net.0.proj</c>: <c>[4*d, d]</c>, single width) -- NOT FLUX.2's SiLU-gated
/// 2-way-split MLP.</item>
/// <item>Separate (non-fused) Q/K/V projections (<c>to_q</c>/<c>to_k</c>/<c>to_v</c>/
/// <c>add_q_proj</c>/<c>add_k_proj</c>/<c>add_v_proj</c>) -- NOT FLUX.2's fused QKV weight.</item>
/// <item>Final layer uses <c>norm_out.linear</c> (AdaLN shift/scale, <c>[2*d, d]</c>) + <c>proj_out</c>
/// -- NOT FLUX.2's <c>final_layer.adaLN_modulation.1</c>/<c>final_layer.linear</c> naming.</item>
/// </list></para>
///
/// <para><b>Not yet wired to a <c>ForwardGpu</c></b> -- this pass (docs/094 Phase 2) only completes
/// the GPU-resident weight upload. The dispatch-per-block forward pass (mirroring
/// <c>MMDiTModel.ForwardGpu</c>/<c>Flux2DiT.ForwardGpu</c>'s structure: per-block AdaLN modulation,
/// affine-free LayerNorm, joint QKV projection + per-stream QK-RMSNorm + 3D-RoPE + joint tiled
/// attention, plain-GELU FFN, gated residual add) is the next real chunk of this port.</para>
/// </summary>
public sealed class QwenImageGpuWeights : IDisposable
{
    private readonly IComputeBackend _backend;
    private bool _disposed;


    private readonly BlockGpuWeights[] _blocks = [];
    private readonly DeviceLayers<BlockGpuWeights>? _arriving;   // in place of _blocks where all of them fit

    /// <summary>A block's weights. May wait until they have been uploaded.</summary>
    public BlockGpuWeights Block(int index) => _arriving is null ? _blocks[index] : _arriving[index];

    /// <summary>Blocks that run on the device; the caller runs the others on the processor.</summary>
    public int ResidentBlockCount { get; }

    public CoreTensor FinalNormLinearWeight { get; }
    public CoreTensor? FinalNormLinearBias { get; }
    public CoreTensor FinalProjOutWeight { get; }
    public CoreTensor? FinalProjOutBias { get; }

    public sealed class BlockGpuWeights : IDisposable
    {
        private readonly IComputeBackend _backend;

        public CoreTensor ImgModWeight { get; }
        public CoreTensor? ImgModBias { get; }
        public CoreTensor TxtModWeight { get; }
        public CoreTensor? TxtModBias { get; }

        public CoreTensor ImgToQWeight { get; }
        public CoreTensor ImgToKWeight { get; }
        public CoreTensor ImgToVWeight { get; }
        public CoreTensor TxtAddQWeight { get; }
        public CoreTensor TxtAddKWeight { get; }
        public CoreTensor TxtAddVWeight { get; }

        // Read on the processor's path only until 2026-12-24, so the two paths drew different pictures.
        public CoreTensor? ImgToQBias { get; }
        public CoreTensor? ImgToKBias { get; }
        public CoreTensor? ImgToVBias { get; }
        public CoreTensor? TxtAddQBias { get; }
        public CoreTensor? TxtAddKBias { get; }
        public CoreTensor? TxtAddVBias { get; }

        public CoreTensor ImgNormQScale { get; }
        public CoreTensor ImgNormKScale { get; }
        public CoreTensor TxtNormQScale { get; }
        public CoreTensor TxtNormKScale { get; }

        public CoreTensor ImgToOutWeight { get; }
        public CoreTensor? ImgToOutBias { get; }
        public CoreTensor TxtToAddOutWeight { get; }
        public CoreTensor? TxtToAddOutBias { get; }

        /// <summary>Plain (non-gated) GELU FFN up-projection: <c>[4*d, d]</c> -- confirmed against
        /// the real checkpoint's own tensor shape (see <see cref="QwenImageModel.FeedForward"/>'s
        /// doc comment: NOT a GEGLU-style <c>[8*d, d]</c> gate+value split).</summary>
        public CoreTensor ImgMlpUpWeight { get; }
        public CoreTensor? ImgMlpUpBias { get; }
        public CoreTensor ImgMlpDownWeight { get; }
        public CoreTensor? ImgMlpDownBias { get; }

        /// <summary>
        /// Chunked image-stream MLP (see <see cref="MlpChunkCount"/>): when non-null, the up projection is stored as
        /// <see cref="MlpChunkCount"/> row slices [hidden x hidden] (with matching bias slices) and the down projection as
        /// <see cref="MlpChunkCount"/> K slices [hidden x hidden], and <see cref="ImgMlpUpWeight"/> / <see cref="ImgMlpDownWeight"/>
        /// are not uploaded. This keeps every activation buffer 3072 wide, which the quantized GEMM handles much faster than the
        /// 12288-wide hidden activation (measured: whole MLP 188.6 ms -> 156.3 ms per block on the Vega 8 iGPU).
        /// </summary>
        public CoreTensor[]? ImgMlpUpChunks { get; }
        public CoreTensor?[]? ImgMlpUpBiasChunks { get; }
        public CoreTensor[]? ImgMlpDownChunks { get; }
        public CoreTensor TxtMlpUpWeight { get; }
        public CoreTensor? TxtMlpUpBias { get; }
        public CoreTensor TxtMlpDownWeight { get; }
        public CoreTensor? TxtMlpDownBias { get; }

        internal BlockGpuWeights(IComputeBackend backend, QwenImageFile file, int idx, int d, int headDim, bool forceFp32 = false)
        {
            _backend = backend;
            try
            {
            string p = $"transformer_blocks.{idx}.";

            ImgModWeight = file.Upload(backend, $"{p}img_mod.1.weight", TensorShape.D2(6 * d, d), forceFp32);
            ImgModBias = file.UploadBias(backend, $"{p}img_mod.1.bias");
            TxtModWeight = file.Upload(backend, $"{p}txt_mod.1.weight", TensorShape.D2(6 * d, d), forceFp32);
            TxtModBias = file.UploadBias(backend, $"{p}txt_mod.1.bias");

            ImgToQWeight = file.Upload(backend, $"{p}attn.to_q.weight", TensorShape.D2(d, d), forceFp32);
            ImgToKWeight = file.Upload(backend, $"{p}attn.to_k.weight", TensorShape.D2(d, d), forceFp32);
            ImgToVWeight = file.Upload(backend, $"{p}attn.to_v.weight", TensorShape.D2(d, d), forceFp32);
            TxtAddQWeight = file.Upload(backend, $"{p}attn.add_q_proj.weight", TensorShape.D2(d, d), forceFp32);
            TxtAddKWeight = file.Upload(backend, $"{p}attn.add_k_proj.weight", TensorShape.D2(d, d), forceFp32);
            TxtAddVWeight = file.Upload(backend, $"{p}attn.add_v_proj.weight", TensorShape.D2(d, d), forceFp32);
            ImgToQBias = file.UploadBias(backend, $"{p}attn.to_q.bias");
            ImgToKBias = file.UploadBias(backend, $"{p}attn.to_k.bias");
            ImgToVBias = file.UploadBias(backend, $"{p}attn.to_v.bias");
            TxtAddQBias = file.UploadBias(backend, $"{p}attn.add_q_proj.bias");
            TxtAddKBias = file.UploadBias(backend, $"{p}attn.add_k_proj.bias");
            TxtAddVBias = file.UploadBias(backend, $"{p}attn.add_v_proj.bias");

            ImgNormQScale = file.UploadVector(backend, $"{p}attn.norm_q.weight");
            ImgNormKScale = file.UploadVector(backend, $"{p}attn.norm_k.weight");
            TxtNormQScale = file.UploadVector(backend, $"{p}attn.norm_added_q.weight");
            TxtNormKScale = file.UploadVector(backend, $"{p}attn.norm_added_k.weight");

            ImgToOutWeight = file.Upload(backend, $"{p}attn.to_out.0.weight", TensorShape.D2(d, d), forceFp32);
            ImgToOutBias = file.UploadBias(backend, $"{p}attn.to_out.0.bias");
            TxtToAddOutWeight = file.Upload(backend, $"{p}attn.to_add_out.weight", TensorShape.D2(d, d), forceFp32);
            TxtToAddOutBias = file.UploadBias(backend, $"{p}attn.to_add_out.bias");

            int ffDim = d * 4;
            if (!forceFp32 && ChunkedMlpEnabled
                && UploadSquares(backend, file, $"{p}img_mlp.net.0.proj.weight", d, across: false) is { } upChunks)
            {
                ImgMlpUpChunks = upChunks;
                ImgMlpDownChunks = UploadSquares(backend, file, $"{p}img_mlp.net.2.weight", d, across: true)
                    ?? throw new NotSupportedException($"{p}img_mlp: its two matrices are stored in different ways.");
                var upBias = file.TryRead($"{p}img_mlp.net.0.proj.bias");
                ImgMlpUpBiasChunks = [.. Enumerable.Range(0, MlpChunkCount).Select(c => upBias is null ? null : backend.Upload(upBias.AsSpan(c * d, d), TensorShape.D1(d), exact: true))];
                ImgMlpUpWeight = null!;
                ImgMlpDownWeight = null!;
                ImgMlpDownBias = file.UploadBias(backend, $"{p}img_mlp.net.2.bias");
            }
            else
            {
                ImgMlpUpWeight = file.Upload(backend, $"{p}img_mlp.net.0.proj.weight", TensorShape.D2(ffDim, d), forceFp32);
                ImgMlpUpBias = file.UploadBias(backend, $"{p}img_mlp.net.0.proj.bias");
                ImgMlpDownWeight = file.Upload(backend, $"{p}img_mlp.net.2.weight", TensorShape.D2(d, ffDim), forceFp32);
                ImgMlpDownBias = file.UploadBias(backend, $"{p}img_mlp.net.2.bias");
            }
            TxtMlpUpWeight = file.Upload(backend, $"{p}txt_mlp.net.0.proj.weight", TensorShape.D2(ffDim, d), forceFp32);
            TxtMlpUpBias = file.UploadBias(backend, $"{p}txt_mlp.net.0.proj.bias");
            TxtMlpDownWeight = file.Upload(backend, $"{p}txt_mlp.net.2.weight", TensorShape.D2(d, ffDim), forceFp32);
            TxtMlpDownBias = file.UploadBias(backend, $"{p}txt_mlp.net.2.bias");
            }
            catch
            {
                // A failed upload (e.g. the device heap is full) must not leak the tensors already
                // uploaded for this block: QwenImageGpuWeights uploads blocks until one fails.
                Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            // Null-tolerant: also called on a partially constructed block.
            foreach (var t in new[] {
                ImgModWeight, ImgModBias, TxtModWeight, TxtModBias,
                ImgToQWeight, ImgToKWeight, ImgToVWeight, TxtAddQWeight, TxtAddKWeight, TxtAddVWeight,
                ImgToQBias, ImgToKBias, ImgToVBias, TxtAddQBias, TxtAddKBias, TxtAddVBias,
                ImgNormQScale, ImgNormKScale, TxtNormQScale, TxtNormKScale,
                ImgToOutWeight, ImgToOutBias, TxtToAddOutWeight, TxtToAddOutBias,
                ImgMlpUpWeight, ImgMlpUpBias, ImgMlpDownWeight, ImgMlpDownBias,
                TxtMlpUpWeight, TxtMlpUpBias, TxtMlpDownWeight, TxtMlpDownBias })
            {
                if (t is not null) _backend.Free(t);
            }
            if (ImgMlpUpChunks is not null) foreach (var t in ImgMlpUpChunks) _backend.Free(t);
            if (ImgMlpUpBiasChunks is not null) foreach (var t in ImgMlpUpBiasChunks) if (t is not null) _backend.Free(t);
            if (ImgMlpDownChunks is not null) foreach (var t in ImgMlpDownChunks) _backend.Free(t);
        }
    }

    internal QwenImageGpuWeights(IComputeBackend backend, QwenImageFile file, int numLayers, int hiddenDim, int inChannels, int headDim, int? maxResidentBlocks = null)
    {
        _backend = backend;

        FinalNormLinearWeight = file.Upload(backend, "norm_out.linear.weight", TensorShape.D2(2 * hiddenDim, hiddenDim));
        FinalNormLinearBias = file.UploadBias(backend, "norm_out.linear.bias");
        FinalProjOutWeight = file.Upload(backend, "proj_out.weight", TensorShape.D2(inChannels, hiddenDim));
        FinalProjOutBias = file.UploadBias(backend, "proj_out.bias");

        if (maxResidentBlocks is null && QuantizedGpuUpload.BlocksFitOn(backend, file.Weights, Matrices(file, numLayers, hiddenDim)))
        {
            _arriving = new DeviceLayers<BlockGpuWeights>(backend, numLayers, block => new BlockGpuWeights(backend, file, block, hiddenDim, headDim), block => block.Dispose());
            ResidentBlockCount = numLayers;
            return;
        }

        // Partial residency: the full 20.8B-parameter model is ~41 GB at FP16, more than e.g. a
        // shared-memory iGPU's 31.4 GiB host-visible heap. Upload blocks in order until the device
        // refuses one (or maxResidentBlocks is reached), then give back HeadroomBlocks for runtime
        // allocations.
        int cap = maxResidentBlocks is int m ? Math.Clamp(m, 0, numLayers) : numLayers;
        var blocks = new List<BlockGpuWeights>(cap);
        bool hitLimit = false;
        for (int i = 0; i < cap; i++)
        {
            try
            {
                blocks.Add(new BlockGpuWeights(backend, file, i, hiddenDim, headDim));
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[QwenImage] GPU heap full after {blocks.Count} blocks ({ex.GetType().Name}); the rest run on CPU.");
                hitLimit = true;
                break;
            }
        }
        if (hitLimit)
        {
            for (int k = 0; k < HeadroomBlocks && blocks.Count > 0; k++)
            {
                blocks[^1].Dispose();
                blocks.RemoveAt(blocks.Count - 1);
            }
        }
        _blocks = blocks.ToArray();
        ResidentBlockCount = _blocks.Length;

        GC.Collect();
    }

    /// <summary>Blocks freed again after the heap-full point, for workspace/attention scratch
    /// and other runtime allocations.</summary>
    private const int HeadroomBlocks = 2;

    private static IEnumerable<(string Name, int Rows, int Cols)> Matrices(QwenImageFile file, int numLayers, int d) =>
        from block in Enumerable.Range(0, numLayers)
        from m in new (string Name, int Rows, int Cols)[]
        {
            ("img_mod.1", 6 * d, d), ("txt_mod.1", 6 * d, d), ("attn.to_q", d, d), ("attn.to_k", d, d), ("attn.to_v", d, d), ("attn.add_q_proj", d, d), ("attn.add_k_proj", d, d),
            ("attn.add_v_proj", d, d), ("attn.to_out.0", d, d), ("attn.to_add_out", d, d), ("img_mlp.net.0.proj", 4 * d, d), ("img_mlp.net.2", d, 4 * d), ("txt_mlp.net.0.proj", 4 * d, d),
            ("txt_mlp.net.2", d, 4 * d),
        }
        select (file.Resolve($"transformer_blocks.{block}.{m.Name}.weight"), m.Rows, m.Cols);

    /// <summary>Number of 3072-wide slices the image-stream MLP hidden dimension (4 x hidden) is split into.</summary>
    internal const int MlpChunkCount = 4;

    /// <summary>STINGRAY_QWEN_MLP_CHUNKS=0 keeps the original single 12288-wide MLP (rollback switch).</summary>
    private static readonly bool ChunkedMlpEnabled = Environment.GetEnvironmentVariable("STINGRAY_QWEN_MLP_CHUNKS") != "0";

    /// <summary>
    /// A GGUF matrix of <see cref="MlpChunkCount"/> d x d squares, below each other or side by side (<paramref name="across"/>), as one tensor for each square. Null, with nothing
    /// uploaded, for a matrix that is stored in another way. (At half precision the squares gain nothing: Mage-Flow, 8.4 s on a Radeon 5700G against 8.2 s whole, 2026-12-24.)
    /// </summary>
    private static unsafe CoreTensor[]? UploadSquares(IComputeBackend backend, QwenImageFile file, string name, int d, bool across)
    {
        int cols = across ? MlpChunkCount * d : d, rows = across ? d : MlpChunkCount * d;
        if (!backend.SupportsQuantizedSgemm || d % 256 != 0 || !file.TryGetRaw(name, out nint data, out long bytes, out DType type, out int storedRows, out int storedCols)
            || !QuantizedGpuUpload.IsSupported(type) || (storedRows, storedCols) != (rows, cols) || bytes != rows * DTypeInfo.ByteSize(cols, type))
            return null;
        byte* from = (byte*)data;
        long rowBytes = DTypeInfo.ByteSize(cols, type);
        int partBytes = checked((int)DTypeInfo.ByteSize(d, type));
        var squares = new List<CoreTensor>(MlpChunkCount);
        try
        {
            for (int square = 0; square < MlpChunkCount; square++)
            {
                if (!across)
                {
                    squares.Add(backend.UploadRaw(new ReadOnlySpan<byte>(from + square * d * rowBytes, checked((int)(d * rowBytes))), TensorShape.D2(d, d), type));
                    continue;
                }
                var part = new byte[d * partBytes];
                for (int row = 0; row < d; row++) new ReadOnlySpan<byte>(from + row * rowBytes + square * partBytes, partBytes).CopyTo(part.AsSpan(row * partBytes));
                squares.Add(backend.UploadRaw(part, TensorShape.D2(d, d), type));
            }
        }
        catch
        {
            foreach (var t in squares) backend.Free(t);
            throw;
        }
        MappedPages.Release((void*)data, bytes);
        return [.. squares];
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _arriving?.Dispose();
        foreach (var block in _blocks) block.Dispose();

        _backend.Free(FinalNormLinearWeight);
        if (FinalNormLinearBias is { } fb) _backend.Free(fb);
        _backend.Free(FinalProjOutWeight);
        if (FinalProjOutBias is { } pb) _backend.Free(pb);
    }
}

/// <summary>The network's weights file, with the names that it has there.</summary>
internal sealed record QwenImageFile(IWeightLoader Weights, Func<string, string> Resolve)
{
    public float[]? TryRead(string name) => Weights.Contains(Resolve(name)) ? Weights.ReadF32(Resolve(name)) : null;

    public bool TryGetRaw(string name, out nint data, out long byteLen, out DType dtype, out int rows, out int cols) =>
        Weights.TryGetRaw(Resolve(name), out data, out byteLen, out dtype, out rows, out cols);

    /// <summary>
    /// GGUF blocks and BF16 numbers go up as the file has them (for BF16 at half precision, in the same memory), others at the precision the device multiplies fastest.
    /// STINGRAY_QWEN_GPU_FP16=1 unpacks GGUF blocks to half precision.
    /// </summary>
    public CoreTensor Upload(IComputeBackend backend, string name, TensorShape shape, bool fullPrecision = false) =>
        fullPrecision ? backend.Upload(Weights.ReadF32(Resolve(name)), shape, exact: true)
        : QuantizedGpuUpload.TryUpload(backend, Weights.TryGetRaw, Resolve(name), shape, "STINGRAY_QWEN_GPU_FP16")
            ?? QuantizedGpuUpload.TryUploadBf16(backend, Weights, Resolve(name), shape, asHalf: true)
            ?? QuantizedGpuUpload.UploadFloats(backend, Weights.ReadF32(Resolve(name)), shape);

    public CoreTensor UploadVector(IComputeBackend backend, string name)
    {
        var values = Weights.ReadF32(Resolve(name));
        return backend.Upload(values, TensorShape.D1(values.Length), exact: true);
    }

    public CoreTensor? UploadBias(IComputeBackend backend, string name) => Weights.Contains(Resolve(name)) ? UploadVector(backend, name) : null;
}
