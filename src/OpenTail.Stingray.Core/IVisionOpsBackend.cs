namespace OpenTail.Stingray.Core;

/// <summary>
/// Extended compute-backend interface for native GPU vision encoder operations (ViT patch downsampling,
/// 2D multimodal position embeddings, layer norms, and specialized activation functions).
/// </summary>
public interface IVisionOpsBackend : IComputeBackend
{
    /// <summary>Fused per-head RMS normalization, learned scale and adjacent-pair rotary embedding.</summary>
    void HeadNormRope(Tensor x, Tensor scale, Tensor cos, Tensor sin, int tokens, int heads, int dim, float eps)
        => throw new NotSupportedException();

    /// <summary>
    /// PixelShuffle 2x2 spatial downsampler for vision token grids:
    /// Merges 2x2 spatial patch tokens [gridY, gridX, inDim] -> [gridY/2, gridX/2, 4*inDim].
    /// </summary>
    Tensor VisionPixelShuffle2x2(Tensor input, int gridY, int gridX, int inDim);

    /// <summary>
    /// Multimodal 2D Rotary Position Embedding (M-RoPE) for vision encoders.
    /// Rotates quarter sub-bands of Q and K with X and Y patch coordinates.
    /// </summary>
    void VisionMRoPE(Tensor q, Tensor k, int patchesX, int patchesY, int qHeads, int kvHeads, int headDim, float theta = 10000.0f);

    /// <summary>
    /// Continuous 2D Rotary Position Embedding (Pixtral / Gemma style).
    /// </summary>
    void VisionContinuous2DRoPE(Tensor q, Tensor k, int patchesX, int patchesY, int heads, int headDim, float theta = 10000.0f);

    /// <summary>
    /// Vision LayerNorm with optional bias.
    /// </summary>
    void VisionLayerNorm(Tensor output, Tensor input, Tensor weight, Tensor? bias, float eps = 1e-5f);

    /// <summary>
    /// Vision GELU activation in-place (Tanh approximation).
    /// </summary>
    void VisionGeluInPlace(Tensor x);

    /// <summary>
    /// Plain (non-gated) SiLU activation in-place: x = x * sigmoid(x). Default throws --
    /// only implemented on Vulkan as of 2026-09-20 (SD3.5's GPU-resident t_embedder/y_embedder
    /// path, docs/094 Phase 1); add a real CUDA kernel here if/when a CUDA caller needs it.
    /// </summary>
    void VisionSiluInPlace(Tensor x) => throw new NotSupportedException("VisionSiluInPlace is not implemented on this backend.");

    /// <summary>
    /// Vision QuickGELU activation in-place (x * sigmoid(1.702 * x)).
    /// </summary>
    void VisionQuickGeluInPlace(Tensor x);

    /// <summary>
    /// Vision Squared ReLU activation in-place (max(0, x)^2).
    /// </summary>
    void VisionSquaredReluInPlace(Tensor x);

    /// <summary>
    /// Fused AdaLN-Zero Modulation:
    /// y = Norm(x, eps) * (1 + scale) + shift
    /// where Norm is RMSNorm (if isRmsNorm=true) or LayerNorm.
    /// </summary>
    void AdaLNModulate(Tensor output, Tensor input, Tensor shift, Tensor scale, int nTokens, int dim, bool isRmsNorm = true, float eps = 1e-5f);

    /// <summary>
    /// Fused AdaLN-Zero Modulation taking a combined modulation tensor with slice offsets.
    /// </summary>
    void AdaLNModulate(Tensor output, Tensor input, Tensor mod, int nTokens, int dim, int shiftOffset = 0, int scaleOffset = -1, bool isRmsNorm = true, float eps = 1e-5f)
        => throw new NotSupportedException();

    /// <summary>
    /// <see cref="AdaLNModulate(Tensor, Tensor, Tensor, int, int, int, int, bool, float)"/> for rows that start at <paramref name="startToken"/>
    /// in <paramref name="input"/> and <paramref name="output"/>: row t of the work is row startToken + t of the tensors, and the
    /// modulation values are the same for every row (no offset). Several kinds of rows can then share one tensor, each with its own modulation.
    /// </summary>
    void AdaLNModulate(Tensor output, Tensor input, Tensor mod, int nTokens, int dim, int shiftOffset, int scaleOffset, bool isRmsNorm, float eps, int startToken)
        => throw new NotSupportedException();

    /// <summary>
    /// Modulated residual addition:
    /// x = x + proj * gate
    /// </summary>
    void ScaleGateAdd(Tensor x, Tensor proj, Tensor gate, int nTokens, int dim);

    /// <summary>
    /// Modulated residual addition taking a combined modulation tensor with gate offset:
    /// x = x + proj * mod[gateOffset ..]
    /// </summary>
    void ScaleGateAdd(Tensor x, Tensor proj, Tensor mod, int nTokens, int dim, int gateOffset)
        => throw new NotSupportedException();

    /// <summary>
    /// <see cref="ScaleGateAdd(Tensor, Tensor, Tensor, int, int, int)"/> for rows that start at <paramref name="startToken"/> in <paramref name="x"/>
    /// and <paramref name="proj"/>: row t is row startToken + t of both, with the same gate for every row.
    /// </summary>
    void ScaleGateAdd(Tensor x, Tensor proj, Tensor mod, int nTokens, int dim, int gateOffset, int startToken)
        => throw new NotSupportedException();

    /// <summary>
    /// Dual-stream fused AdaLN modulate (FLUX.2's img+txt stream pairs): one dispatch instead of
    /// two. Rows [0, streamSplit) apply to stream A, rows [streamSplit, nTokens) apply to stream B.
    /// </summary>
    void AdaLNModulateDual(
        Tensor outputA, Tensor inputA, Tensor modA, int shiftOffsetA, int scaleOffsetA,
        Tensor outputB, Tensor inputB, Tensor modB, int shiftOffsetB, int scaleOffsetB,
        int nTokens, int streamSplit, int dim, bool isRmsNorm = false, float eps = 1e-6f)
        => throw new NotSupportedException();

    /// <summary>
    /// Dual-stream fused gated residual add (FLUX.2's img+txt stream pairs): one dispatch instead
    /// of two. Rows [0, streamSplit) apply to stream A, rows [streamSplit, nTokens) apply to
    /// stream B.
    /// </summary>
    void ScaleGateAddDual(
        Tensor xA, Tensor projA, Tensor gateA, int gateOffsetA,
        Tensor xB, Tensor projB, Tensor gateB, int gateOffsetB,
        int nTokens, int streamSplit, int dim)
        => throw new NotSupportedException();

    /// <summary>
    /// FLUX.2's SiLU-gated FFN activation: input is [nTokens, 2*mlpHidden] (an up-projection
    /// output), output is [nTokens, mlpHidden] = silu(input[:, :mlpHidden]) * input[:, mlpHidden:]
    /// -- the first half is the gate, the second is the value.
    /// </summary>
    void SiluGateMul(Tensor output, Tensor input, int nTokens, int mlpHidden)
        => throw new NotSupportedException();

    /// <summary>
    /// MOSS-Image's gated FFN activation (SiTU): input is [nTokens, 2*mlpHidden], output is [nTokens, mlpHidden]
    /// = 25 tanh(v / 25) * 4 tanh(g / 4) * sigmoid(g), where v is the first half and g, the gate, the second.
    /// </summary>
    void SituGateMul(Tensor output, Tensor input, int nTokens, int mlpHidden)
        => throw new NotSupportedException();

    /// <summary>
    /// Copies the rows of <paramref name="input"/> that <paramref name="rows"/> names (whole numbers, as floats) one after another into <paramref name="output"/>, from its row
    /// <paramref name="start"/> on.
    /// </summary>
    void GatherRows(Tensor output, int start, Tensor input, Tensor rows, int count, int dim)
        => throw new NotSupportedException();

    /// <summary>
    /// The way back: row <paramref name="start"/> + i of <paramref name="input"/>, times <paramref name="factor"/>, becomes the row of <paramref name="output"/> that
    /// <paramref name="rows"/>[i] names, or is added to it. No row may be named twice.
    /// </summary>
    void ScatterRows(Tensor output, Tensor input, int start, Tensor rows, int count, int dim, float factor = 1f, bool add = false)
        => throw new NotSupportedException();

    /// <summary>
    /// Fused SiLU-gated down-GEMM: C[M, N] = (silu(A[:, :K]) * A[:, K:2K]) × B[N, K]^T.
    /// A is [M, 2*K] activations (gate followed by value), B is [N, K] weights, C is [M, N] output.
    /// Eliminates materialization of the gated intermediate buffer.
    /// </summary>
    void SgemmSiluGate(Tensor C, Tensor A, Tensor B, int M, int K, int N, int inputRowOffsetElements = 0)
        => throw new NotSupportedException();

    /// <summary>Whether there are <see cref="SgemmFull"/> for weights of this type and <see cref="AttentionFull"/>.</summary>
    bool ComputesInFull(DType weights) => false;

    /// <summary>C[M, N] = A[M, K] x B[N, K]^T in full precision throughout, for a network that makes much of small differences, such as a language model. The other
    /// products may add up in half precision, which is about twice as fast and good enough for picture transformers.</summary>
    void SgemmFull(Tensor C, Tensor A, Tensor B, int M, int K, int N)
        => throw new NotSupportedException();

    /// <summary>Attention for heads of 128 values in full precision throughout, where <see cref="IImageOpsBackend.MultiHeadAttentionTiled(Tensor, Tensor, Tensor, Tensor, int, int, int, int)"/>
    /// takes half precision when the scores are small enough for it. Queries and output [qRows, heads * 128], keys and values [kRows, heads * 128].</summary>
    void AttentionFull(Tensor output, Tensor q, Tensor k, Tensor v, int qRows, int kRows, int heads)
        => throw new NotSupportedException();

    /// <summary>C[M, N] = (A * sigmoid(gate)) x B[N, K]^T, with A and its gate [M, K]. A may hold the gated values afterwards.</summary>
    void SgemmSigmoidGate(Tensor C, Tensor A, Tensor gate, Tensor B, int M, int K, int N)
    {
        SigmoidMulInPlace(A, gate);
        Sgemm(C, A, B, M, K, N);
    }

    /// <summary>
    /// The end of one part of a block and the start of the next: x += change * gate, then products of RMSNorm(x) * (1 + scale) + shift, each C [rows, N] with weights
    /// [N, dim]. Gate, scale and shift are [dim] each, at their offsets in <paramref name="mod"/>. The numbers are those of <see cref="ScaleGateAdd(Tensor, Tensor, Tensor, int, int, int)"/>,
    /// <see cref="AdaLNModulate(Tensor, Tensor, Tensor, int, int, int, int, bool, float)"/> and <see cref="IComputeBackend.SgemmEach"/> one after another.
    /// </summary>
    /// <param name="normed">[rows, dim], room for the normalised rows. Whether they are in it afterwards is up to the backend.</param>
    void AddNormSgemm(Tensor x, Tensor change, Tensor normed, Tensor mod, int rows, int dim, int gateOffset, int shiftOffset, int scaleOffset, float eps,
        ReadOnlySpan<(Tensor C, Tensor B, int N)> products)
    {
        ScaleGateAdd(x, change, mod, rows, dim, gateOffset);
        AdaLNModulate(normed, x, mod, rows, dim, shiftOffset, scaleOffset, isRmsNorm: true, eps);
        SgemmEach(normed, rows, dim, products);
    }

    /// <summary>
    /// Per-head QK Normalization in VRAM:
    /// q_h = RMSNorm(q_h) * qScale, k_h = RMSNorm(k_h) * kScale
    /// </summary>
    void QKNorm(Tensor q, Tensor k, Tensor qScale, Tensor kScale, int nTokens, int numHeads, int headDim, float eps = 1e-5f);

    /// <summary>
    /// Per-head QK Normalization in VRAM with startToken offset.
    /// </summary>
    void QKNorm(Tensor q, Tensor k, Tensor qScale, Tensor kScale, int nTokens, int numHeads, int headDim, float eps, int startToken)
        => throw new NotSupportedException();

    /// <summary>
    /// 3D Spatio-Temporal Rotary Position Embedding for video DiTs (e.g. Wan2.1, HunyuanVideo).
    /// Rotates Q and K across (temporal, height, width) sub-bands.
    /// </summary>
    void RoPE3D(Tensor q, Tensor k, int numTokens, int numHeads, int headDim, int tDim, int hDim, int wDim, float theta = 10000.0f);

    /// <summary>
    /// Repeats and interleaves heads (GQA broadcast) from <paramref name="numKvHeads"/> to <paramref name="numKvHeads"/> * <paramref name="groups"/>.
    /// </summary>
    void RepeatInterleaveHeads(Tensor dst, Tensor src, int nTok, int numKvHeads, int groups, int headDim)
        => throw new NotSupportedException();

    /// <summary>
    /// Packs concatenated context latents and noisy latent window for non-overlapping Conv1d patch projection.
    /// </summary>
    void PackProjInWindow(Tensor window, Tensor context, Tensor noisy, int t, int outLen, int inCh, int ctxCh, int noisyCh, int patch = 2)
        => throw new NotSupportedException();

    /// <summary>
    /// FLUX 2D Rotary Position Embedding (GPT-NeoX interleaved pair rotation).
    /// Rotates Q and K in-place using precomputed cos/sin frequency tables.
    /// </summary>
    void Flux2DRoPE(Tensor q, Tensor k, Tensor cos, Tensor sin, int startToken, int tokenCount, int numHeads, int headDim)
        => throw new NotSupportedException();

    /// <summary>
    /// Fused QKV split + per-head RMSNorm + 3D RoPE for Wan 2.1 self-attention.
    /// Unpacks Q, K, V from fused Qkv [numTokens, 3*dim], applies RMSNorm on Q and K,
    /// rotates Q and K with 3D RoPE tables, and writes out Q, K, V ready for attention.
    /// </summary>
    void WanQkvSplitNormRoPE(Tensor qkv, Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin,
                             Tensor? normQ, Tensor? normK, int numTokens, int numHeads, int headDim, float eps = 1e-6f)
        => throw new NotSupportedException();

    /// <summary>
    /// Fused QKV unpack + per-head QK-RMSNorm + RoPE for FLUX.2.
    /// Unpacks Q, K, V from fused Qkv [nTokens, 3*dim], applies per-head RMSNorm with learned scales,
    /// rotates Q and K with 2D/4D RoPE tables, and writes Q, K, V to [nSeq, dim] at dstTokenOffset.
    /// </summary>
    void Flux2QkvNormRope(Tensor qkv, Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin,
                          Tensor qScale, Tensor kScale, int nTokens, int numHeads, int headDim,
                          int dstTokenOffset, float eps = 1e-6f)
        => throw new NotSupportedException();

    /// <summary>
    /// Fused QKV unpack + per-head QK-RMSNorm + RoPE for FLUX.2 SingleStreamBlock.
    /// Unpacks Q, K, V from fused Lin1 [nTokens, rowStride], applies per-head RMSNorm with learned scales,
    /// rotates Q and K with 4D RoPE tables, and writes Q, K, V to [nSeq, dim].
    /// </summary>
    void Flux2SingleUnpackNormRope(Tensor lin1, Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin,
                                  Tensor qScale, Tensor kScale, int nTokens, int numHeads, int headDim,
                                  int rowStride, float eps = 1e-6f)
        => throw new NotSupportedException();

    /// <summary>
    /// Fused attention-output concat + SiLU-gated MLP for FLUX.2 SingleStreamBlock.
    /// Takes AttnOut [nSeq, dim] and Lin1Out [nSeq, rowStride]. Computes silu(gate) * val on the fly
    /// for the MLP portion, packing [AttnOut; MlpGated] into Lin2In [nSeq, dim + mlpHidden].
    /// </summary>
    void Flux2SingleConcatAttnMlp(Tensor attnOut, Tensor lin1Out, Tensor lin2In,
                                 int nSeq, int dim, int mlpHidden, int rowStride)
        => throw new NotSupportedException();

    /// <summary>
    /// FLUX.1 and Chroma: bias, split into Q, K and V, RMS norm per head of Q and K, and rotation, in one. <paramref name="product"/> [nTokens, rowStride] begins with Q, K and V;
    /// row t goes to row <paramref name="dstTokenOffset"/> + t, and takes that row's turn. Heads of 128 values.
    /// </summary>
    void FluxQkvBiasNormRope(Tensor product, Tensor bias, Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin, Tensor qScale, Tensor kScale,
                             int nTokens, int numHeads, int headDim, int rowStride, int dstTokenOffset, float eps)
        => throw new NotSupportedException();

    /// <summary>
    /// FLUX.1 and Chroma: [attention's output; GELU(MLP half of <paramref name="product"/> + bias)] in <paramref name="combined"/> [nSeq, dim + mlpHidden].
    /// <paramref name="product"/> is [nSeq, 3 * dim + mlpHidden], and both sizes are multiples of four.
    /// </summary>
    void FluxSingleConcatBiasGelu(Tensor attnOut, Tensor product, Tensor bias, Tensor combined, int nSeq, int dim, int mlpHidden)
        => throw new NotSupportedException();

    /// <summary>x = GELU(x + bias) for each row of <paramref name="dim"/> values, a multiple of four (tanh approximation, as <see cref="VisionGeluInPlace"/>).</summary>
    void BiasGeluInPlace(Tensor x, Tensor bias, int rows, int dim)
        => throw new NotSupportedException();

    /// <summary>
    /// Unpack fused QKV [nTokens, 3*dim] into separate Q, K, V buffers [nSeq, dim] at dstTokenOffset.
    /// </summary>
    void FluxUnpackQkv(Tensor qkv, Tensor q, Tensor k, Tensor v, int nTokens, int dim, int dstTokenOffset)
        => throw new NotSupportedException();

    /// <summary>
    /// Unpack fused Linear1 [nSeq, 7*dim] into Q, K, V [nSeq, dim] and MLP [nSeq, 4*dim].
    /// </summary>
    void FluxUnpackSingleLin1(Tensor lin1, Tensor q, Tensor k, Tensor v, Tensor mlp, int nSeq, int dim)
        => throw new NotSupportedException();

    /// <summary>
    /// Unpack fused 5-way differential self-attention QKV [nTokens, 5*dim] into Q, K, V, QDiff, KDiff [nTokens, dim].
    /// </summary>
    void DiffUnpack5(Tensor src, Tensor q, Tensor k, Tensor v, Tensor qDiff, Tensor kDiff, int nTokens, int dim, int dstTokenOffset = 0)
        => throw new NotSupportedException();

    /// <summary>
    /// Unpack fused 2-way differential cross-attention Q [nTokens, 2*dim] into Q, QDiff [nTokens, dim].
    /// </summary>
    void DiffUnpack2(Tensor src, Tensor q, Tensor qDiff, int nTokens, int dim, int dstTokenOffset = 0)
        => throw new NotSupportedException();

    /// <summary>
    /// Interleaves Attention output [nSeq, dim] and MLP output [nSeq, 4*dim] per token into Combined [nSeq, 5*dim].
    /// </summary>
    void FluxConcatAttnMlp(Tensor attnOut, Tensor mlp, Tensor combined, int nSeq, int dim)
        => throw new NotSupportedException();

    /// <summary>
    /// Concatenates text [nTxt, dim] and image [nImg, dim] token sequences into x [nSeq, dim].
    /// </summary>
    void FluxConcatTxtImg(Tensor txt, Tensor img, Tensor x, int nTxt, int nImg, int dim)
        => throw new NotSupportedException();

    /// <summary>
    /// Slices out the image portion [nImg, dim] from combined sequence x [nSeq, dim] (skipping nTxt tokens).
    /// </summary>
    void FluxSliceImg(Tensor x, Tensor img, int nTxt, int nImg, int dim)
        => throw new NotSupportedException();

    /// <summary>
    /// In-place Euler flow matching step on GPU: x[i] += signDt * v[i].
    /// </summary>
    void FluxEulerStep(Tensor x, Tensor v, float signDt, int count)
        => throw new NotSupportedException();

    /// <summary>
    /// T5 multi-head self-attention with relative position bias:
    /// scores[h, i, j] = dot(q, k) * (1/sqrt(headDim)) + relBias[h, i, j], output = softmax(scores) * v.
    /// Q, K, V are [seq, numHeads * headDim] (row-major per token).
    /// RelBias is [numHeads, qSeq, kvSeq].
    /// </summary>
    void T5MultiHeadAttentionRelBias(Tensor output, Tensor q, Tensor k, Tensor v, Tensor relBias, int qSeq, int kvSeq, int numHeads, int headDim)
        => throw new NotSupportedException();

    /// <summary>Rotates only the first <paramref name="numRopeHeads"/> attention heads of Q and K
    /// in place (interleaved-pair convention), leaving the rest unrotated -- F5-TTS's/CosyVoice3's
    /// real `pe_attn_head` config quirk.</summary>
    void PartialHeadRoPE(Tensor q, Tensor k, Tensor cos, Tensor sin, int numTokens, int dim, int headDim, int numRopeHeads)
        => throw new NotSupportedException();

    /// <summary>
    /// Batched RMSNorm over numTokens rows of dimension rowDim:
    /// output[t, :] = RMSNorm(x[t, :], weight, eps).
    /// </summary>
    void RmsNormBatched(Tensor output, Tensor x, Tensor weight, int rowDim, int numTokens, float eps = 1e-5f)
        => throw new NotSupportedException();

    /// <summary>
    /// Batched partial NEOX RoPE for Stable Audio 3 DiT and GPT-NeoX style partial rotary.
    /// Rotates the first ropeDim of each headDim in-place for numHeads over nTok rows.
    /// </summary>
    void RoPEPartialBatched(Tensor x, int basePosition, int headDim, int ropeDim,
        float ropeTheta, int numHeads, int nTok, bool neox = true)
        => throw new NotSupportedException();

    /// <summary>
    /// Unpacks fused QKV [nTokens, qDim + 2*kvDim] into Q [nTokens, qDim], K [nTokens, kvDim], and V [nTokens, kvDim].
    /// </summary>
    void UnpackQkvGqa(Tensor qkv, Tensor q, Tensor k, Tensor v, int nTokens, int qDim, int kvDim)
        => throw new NotSupportedException();

    /// <summary>
    /// SwiGLU activation on fused [nTokens, 2*ffnDim] buffer:
    /// output[t, i] = silu(gateup[t, i]) * gateup[t, ffnDim + i]
    /// where output is [nTokens, ffnDim].
    /// </summary>
    void SwiGluSplit(Tensor output, Tensor gateUp, int nTokens, int ffnDim)
        => throw new NotSupportedException();

    /// <summary>
    /// Copy an entire device-local tensor using compute/device-copy.
    /// </summary>
    void RecordComputeCopy(Tensor dst, Tensor src)
        => throw new NotSupportedException();

    /// <summary>x = x * sigmoid(gate), element by element.</summary>
    void SigmoidMulInPlace(Tensor x, Tensor gate)
        => throw new NotSupportedException();

    /// <summary>Copies a part of one device-local tensor into another. Offsets and size are in bytes, multiples of 4.</summary>
    void RecordComputeCopyRegion(Tensor dst, long dstOffsetBytes, Tensor src, long srcOffsetBytes, long sizeBytes)
        => throw new NotSupportedException();
}
