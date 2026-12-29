
namespace OpenTail.Stingray.Vision;

/// <summary>
/// The Gemma 4 E-model (E4B) <c>gemma4v</c> ViT encoder + token-reduction pooler +
/// projector. Turns a preprocessed image (<see cref="Gemma4VImagePreprocessor"/>) into LLM
/// soft-token embeddings.
///
/// Ported stage-by-stage from the real reference (<c>examples/llama.cpp/llama.cpp</c>,
/// <c>tools/mtmd/models/gemma4v.cpp</c> plus the shared <c>clip_graph::build_vit</c>/
/// <c>build_attn</c>/<c>build_ffn</c>/<c>build_mm</c> helpers in <c>tools/mtmd/clip.cpp</c>), NOT
/// guessed from tensor names -- see <c>docs/2-coverage/03-gemma4-e4b-vision-plan.md</c> for the full
/// derivation and the direct verification against the real E4B mmproj
/// (<c>models/gemma-4-E4B-it-mmproj.gguf</c>) that pinned every constant below.
///
/// <para>Per-patch pipeline: <c>patches = 2*x-1</c> (the mmproj's declared mean=[0,0,0]/std=[1,1,1]
/// preprocessing emits [0,1]; the encoder itself does the range fix) -&gt; conv2d patch embed
/// (stride=patch_size, no bias) -&gt; add learned 2D position embeddings (two stacked per-axis
/// lookup tables, NOT a square grid or RoPE) -&gt; 16 transformer blocks -&gt; average-pool
/// token reduction -&gt; scale by sqrt(embd) -&gt; unweighted RMSNorm -&gt; linear projection.</para>
///
/// <para>Per block (sandwich-normed, NOT CLIP-standard pre-norm-only): RMSNorm(ln1) -&gt; separate
/// (not fused) Q/K/V projections, each a real INT8-range-clamped linear (<c>build_mm</c>'s
/// <c>clamp_info_map</c> -- confirmed present for every one of the seven per-block linears in the
/// real mmproj) -&gt; per-head QK-norm (weighted RMSNorm, applied AFTER splitting into heads)
/// -&gt; 2D RoPE on Q/K only (NEOX convention, <c>rope_theta=100</c> -- a `gemma4v`-specific
/// hardcoded constant, NOT the paired text model's own theta -- leading half of each head's
/// dim rotated using the patch's COLUMN as position, trailing half using its ROW) -&gt; RMSNorm on
/// V (gemma4v-specific, unweighted, applied per-head -- easy to miss since it lives in the SHARED
/// <c>build_vit</c> helper gated on projector type, not in <c>gemma4v.cpp</c> itself) -&gt;
/// UNSCALED attention (<c>kq_scale=1.0</c>, not the usual <c>1/sqrt(head_dim)</c>) -&gt; output
/// projection (clamped) -&gt; RMSNorm(attn_post_norm) -&gt; residual -&gt; RMSNorm(ln2) -&gt;
/// gated FFN (clamped gate/up/down; quick-GELU <c>x*sigmoid(1.702x)</c>, NOT the tanh-approximation
/// <see cref="SimdKernels.GeluInPlace"/> already used elsewhere in this codebase -- the mmproj
/// declares neither <c>use_gelu</c> nor <c>use_silu</c>, so <c>clip.cpp</c>'s
/// <c>FFN_GELU_QUICK</c> default applies) -&gt; RMSNorm(ffn_post_norm) -&gt; residual. There is no
/// final post-layernorm for this projector (no <c>v.post_ln</c> tensor).</para>
///
/// <para><b>Parity-verified 2026-09-27</b> against the vendored <c>llama-mtmd-debug</c> (which now runs
/// <c>gemma4v</c>): rainbow 224x224, projector output row 0 within 0.003 of the reference
/// (<c>LlamaMtmdVisionParityTests.Gemma4V_Rainbow224_MatchesLlamaMtmdDebug</c>).</para>
/// </summary>
public sealed unsafe class Gemma4VVisionEncoder
{
    private readonly Gemma4VVisionModel _m;
    private readonly int _embd, _heads, _headDim, _halfHeadDim, _quarterHeadDim, _ffLen, _blockCount, _patch, _imageSize, _projDim;
    private readonly float _eps;
    private readonly int _gridSize;   // patches per side (imageSize / patch)
    private readonly int _posSize;    // per-axis learned position-table length
    private readonly int _nMerge;

    private readonly byte* _patchEmbdW;    // F32 [embd, patchVec], patchVec = patch*patch*3
    private readonly float[] _posTable;    // [2 * posSize * embd] : x-table then y-table
    private readonly byte* _mmProjW;       // BF16 [embd, projDim] -- NOT clamped

    private sealed class BlockData
    {
        public required float[] Ln1, Ln2, AttnQNorm, AttnKNorm, AttnPostNorm, FfnPostNorm;
        public required byte* AttnQ, AttnK, AttnV, AttnOut, FfnGate, FfnUp, FfnDown;
        public required Gemma4VClamp AttnQClamp, AttnKClamp, AttnVClamp, AttnOutClamp, FfnGateClamp, FfnUpClamp, FfnDownClamp;
    }

    private readonly BlockData[] _blocks;

    /// <remarks>
    /// Borrows <paramref name="model"/>'s memory-mapped weights (caches raw pointers into them),
    /// so <paramref name="model"/> must outlive this encoder and must not be disposed before the
    /// last <see cref="Forward"/> call. <see cref="Forward"/> guards via
    /// <see cref="Gemma4VVisionModel.EnsureNotDisposed"/>.
    /// </remarks>
    public Gemma4VVisionEncoder(Gemma4VVisionModel model)
    {
        _m = model;
        _embd = model.EmbeddingLength;
        _heads = model.HeadCount;
        _headDim = _embd / _heads;
        _halfHeadDim = _headDim / 2;
        _quarterHeadDim = _headDim / 4;
        _ffLen = model.FeedForwardLength;
        _blockCount = model.BlockCount;
        _patch = model.PatchSize;
        _imageSize = model.ImageSize;
        _projDim = model.ProjectionDim;
        _eps = model.LayerNormEps;
        _gridSize = _imageSize / _patch;
        _posSize = (int)model.PositionEmbedding.Dimensions[1];
        _nMerge = model.NMerge;

        _patchEmbdW = model.Gguf.GetTensorDataPtr(model.PatchEmbedding);
        _posTable = model.LoadFloats(model.PositionEmbedding);
        _mmProjW = model.Gguf.GetTensorDataPtr(model.InputProjection);

        _blocks = new BlockData[_blockCount];
        for (var i = 0; i < _blockCount; i++)
        {
            var b = model.Blocks[i];
            _blocks[i] = new BlockData
            {
                Ln1 = model.LoadFloats(b.Ln1),
                Ln2 = model.LoadFloats(b.Ln2),
                AttnQNorm = model.LoadFloats(b.AttnQNorm),
                AttnKNorm = model.LoadFloats(b.AttnKNorm),
                AttnPostNorm = model.LoadFloats(b.AttnPostNorm),
                FfnPostNorm = model.LoadFloats(b.FfnPostNorm),
                AttnQ = model.Gguf.GetTensorDataPtr(b.AttnQ),
                AttnK = model.Gguf.GetTensorDataPtr(b.AttnK),
                AttnV = model.Gguf.GetTensorDataPtr(b.AttnV),
                AttnOut = model.Gguf.GetTensorDataPtr(b.AttnOut),
                FfnGate = model.Gguf.GetTensorDataPtr(b.FfnGate),
                FfnUp = model.Gguf.GetTensorDataPtr(b.FfnUp),
                FfnDown = model.Gguf.GetTensorDataPtr(b.FfnDown),
                AttnQClamp = b.AttnQClamp,
                AttnKClamp = b.AttnKClamp,
                AttnVClamp = b.AttnVClamp,
                AttnOutClamp = b.AttnOutClamp,
                FfnGateClamp = b.FfnGateClamp,
                FfnUpClamp = b.FfnUpClamp,
                FfnDownClamp = b.FfnDownClamp,
            };
        }
    }

    /// <summary>Soft-token count this encoder produces for its fixed input grid.</summary>
    public int TokenCount => ((_gridSize - _nMerge) / _nMerge + 1) * ((_gridSize - _nMerge) / _nMerge + 1);

    /// <summary>
    /// Run the encoder. <paramref name="chw"/> is <see cref="Gemma4VImagePreprocessor"/>'s output:
    /// planar CHW, already resized to <c>ImageSize x ImageSize</c> and channel-normalized (values
    /// in [0,1] for this mmproj's declared mean=[0,0,0]/std=[1,1,1]). Returns
    /// <see cref="TokenCount"/> x <c>ProjectionDim</c> soft-token embeddings, row-major.
    /// </summary>
    public float[] Forward(ReadOnlySpan<float> chw) => Forward(chw, _imageSize, _imageSize);

    /// <summary>Number of output rows for an aligned rectangular image.</summary>
    public int TokenCountFor(int width, int height)
    {
        if (width < _patch * _nMerge || height < _patch * _nMerge || width % _patch != 0 || height % _patch != 0)
            throw new ArgumentException("Image dimensions must contain a complete merge and be multiples of patch size.");
        if (width / _patch > _posSize || height / _patch > _posSize)
            throw new ArgumentOutOfRangeException(nameof(width), "Image exceeds the learned position tables.");
        return checked((width / (_patch * _nMerge)) * (height / (_patch * _nMerge)));
    }

    /// <summary>Encode a normalized CHW image on its actual aligned grid.</summary>
    public float[] Forward(ReadOnlySpan<float> chw, int width, int height)
    {
        _ = TokenCountFor(width, height);
        _m.EnsureNotDisposed();
        int gridW = width / _patch, gridH = height / _patch;
        var plane = checked(width * height);
        if (chw.Length < 3L * plane)
            throw new ArgumentException($"chw length ({chw.Length}) is too small for a 3x{height}x{width} image.");

        var nPatches = checked(gridW * gridH);
        var patchVec = _patch * _patch * 3;

        // 1. range fix (2*x-1) + im2col: per patch a patchVec vector, order [c*patch*patch + ky*patch + kx]
        //    (matches patch_embd.weight's ne=[patch,patch,3,embd] -- kx fastest, then ky, then c --
        //    so each output row (one embd channel) is contiguous over exactly this order).
        var patches = new float[nPatches * patchVec];
        for (var p = 0; p < nPatches; p++)
        {
            var pr = p / gridW;
            var pc = p % gridW;
            var baseY = pr * _patch;
            var baseX = pc * _patch;
            var dst = p * patchVec;
            for (var c = 0; c < 3; c++)
            {
                var cPlane = c * plane;
                var cOff = dst + c * _patch * _patch;
                for (var ky = 0; ky < _patch; ky++)
                {
                    var srcRow = cPlane + (baseY + ky) * width + baseX;
                    var dstRow = cOff + ky * _patch;
                    for (var kx = 0; kx < _patch; kx++)
                        patches[dstRow + kx] = 2f * chw[srcRow + kx] - 1f;
                }
            }
        }

        // 2. patch embed (F32 matvec, no bias) + learned 2D position embeddings
        var hidden = new float[nPatches * _embd];
        var yBase = _posSize * _embd;
        fixed (float* pPatches = patches, pHidden = hidden, pPos = _posTable)
        {
            nint patchesBase = (nint)pPatches, hiddenBase = (nint)pHidden, posBase = (nint)pPos;
            var patchEmbdW = _patchEmbdW;
            int embd = _embd, rowWidth = gridW;
            Parallel.For(0, nPatches, p =>
            {
                float* curP = (float*)patchesBase + (long)p * patchVec;
                float* curH = (float*)hiddenBase + (long)p * embd;
                SimdKernels.MatVec(curH, patchEmbdW, curP, embd, patchVec, DType.Float32);

                int pr = p / rowWidth;
                int pc = p % rowWidth;
                float* xRow = (float*)posBase + (long)pc * embd;
                float* yRow = (float*)posBase + (long)(yBase + pr * embd);
                for (var c = 0; c < embd; c++)
                    curH[c] += xRow[c] + yRow[c];
            });
        }

        // 3. transformer blocks
        var q = new float[nPatches * _embd];
        var k = new float[nPatches * _embd];
        var v = new float[nPatches * _embd];
        var attnConcat = new float[nPatches * _embd];
        var normed = new float[nPatches * _embd];
        float[] gate = new float[nPatches * _ffLen], up = new float[nPatches * _ffLen];

        fixed (float* pQ = q, pK = k, pV = v)
        {
            for (var layer = 0; layer < _blockCount; layer++)
            {
                var blk = _blocks[layer];
                fixed (float* qNorm = blk.AttnQNorm, kNorm = blk.AttnKNorm)
                {
                    // ln1 -> Q/K/V (each independently clamped) -> per-head QK-norm -> 2D RoPE on Q/K
                    // -> unweighted per-head V-norm.
                    // Each weight matrix meets all patches in one product.
                    RmsNormRows(hidden, normed, blk.Ln1);
                    ClampedProduct(normed, blk.AttnQ, blk.AttnQClamp, _embd, q);
                    ClampedProduct(normed, blk.AttnK, blk.AttnKClamp, _embd, k);
                    ClampedProduct(normed, blk.AttnV, blk.AttnVClamp, _embd, v);
                    {
                        nint qBase = (nint)pQ, kBase = (nint)pK, vBase = (nint)pV;
                        nint qNormBase = (nint)qNorm, kNormBase = (nint)kNorm;
                        int embd = _embd, rowWidth = gridW, heads = _heads, headDim = _headDim;
                        int quarterHeadDim = _quarterHeadDim, halfHeadDim = _halfHeadDim;
                        float eps = _eps;

                        Parallel.For(0, nPatches, p =>
                        {
                            float* qp = (float*)qBase + (long)p * embd;
                            float* kp = (float*)kBase + (long)p * embd;
                            float* vp = (float*)vBase + (long)p * embd;
                            int col = p % rowWidth;
                            int row = p / rowWidth;
                            for (var h = 0; h < heads; h++)
                            {
                                float* qh = qp + (long)h * headDim;
                                float* khh = kp + (long)h * headDim;
                                float* vh = vp + (long)h * headDim;

                                SimdKernels.RmsNorm(qh, qh, (float*)qNormBase, headDim, eps);
                                SimdKernels.RmsNorm(khh, khh, (float*)kNormBase, headDim, eps);

                                ApplyRope2DHalf(qh, quarterHeadDim, col, Gemma4VVisionModel.RopeTheta);
                                ApplyRope2DHalf(qh + halfHeadDim, quarterHeadDim, row, Gemma4VVisionModel.RopeTheta);
                                ApplyRope2DHalf(khh, quarterHeadDim, col, Gemma4VVisionModel.RopeTheta);
                                ApplyRope2DHalf(khh + halfHeadDim, quarterHeadDim, row, Gemma4VVisionModel.RopeTheta);

                                SimdKernels.PureRmsNorm(vh, vh, headDim, eps);
                            }
                        });
                    }

                    // Bidirectional multi-head attention, unscaled (kq_scale = 1.0 for gemma4v).
                    PackedAttention.Run(q, k, v, attnConcat, nPatches, nPatches, _heads, _headDim, scale: 1f);

                    // Output projection (clamped) -> attn_post_norm -> residual.
                    ClampedProduct(attnConcat, blk.AttnOut, blk.AttnOutClamp, _embd, normed);
                    RmsNormRows(normed, normed, blk.AttnPostNorm);
                    TensorPrimitives.Add(hidden, normed, hidden);

                    // ln2 -> gated FFN (quick-GELU, clamped gate/up/down) -> ffn_post_norm -> residual.
                    RmsNormRows(hidden, normed, blk.Ln2);
                    ClampedProduct(normed, blk.FfnGate, blk.FfnGateClamp, _embd, gate);
                    ClampedProduct(normed, blk.FfnUp, blk.FfnUpClamp, _embd, up);
                    Parallel.For(0, nPatches, p =>
                    {
                        fixed (float* row = &gate[p * _ffLen])
                        {
                            if (_m.LinearType == DType.Q8_0) SimdKernels.GeluInPlace(row, _ffLen);
                            else SimdKernels.GeluQuickInPlace(row, _ffLen);
                        }
                        var g = gate.AsSpan(p * _ffLen, _ffLen);
                        TensorPrimitives.Multiply(g, up.AsSpan(p * _ffLen, _ffLen), g);
                    });
                    ClampedProduct(gate, blk.FfnDown, blk.FfnDownClamp, _ffLen, normed);
                    RmsNormRows(normed, normed, blk.FfnPostNorm);
                    TensorPrimitives.Add(hidden, normed, hidden);
                }
            }
        }

        // 4. token-reduction average pool (kernel = stride = NMerge, no padding -- a non-divisible
        // grid silently drops the trailing patches per axis, matching ggml_pool_2d exactly) ->
        // scale by sqrt(embd) -> unweighted RMSNorm (embedding_pre_projection_norm) -> projection
        // (NOT clamped -- mm.input_projection has no clamp tensors).
        var outW = gridW / _nMerge;
        var outH = gridH / _nMerge;
        var nOut = outW * outH;
        var pooled = new float[nOut * _embd];
        var scale = MathF.Sqrt(_embd);
        var kernelArea = (float)(_nMerge * _nMerge);
        Parallel.For(0, outH, oy =>
        {
            for (var ox = 0; ox < outW; ox++)
            {
                var dst = (oy * outW + ox) * _embd;
                for (var ky = 0; ky < _nMerge; ky++)
                {
                    for (var kx = 0; kx < _nMerge; kx++)
                    {
                        var srcPatch = (oy * _nMerge + ky) * gridW + (ox * _nMerge + kx);
                        var src = srcPatch * _embd;
                        for (var c = 0; c < _embd; c++)
                            pooled[dst + c] += hidden[src + c];
                    }
                }
                for (var c = 0; c < _embd; c++)
                    pooled[dst + c] = pooled[dst + c] / kernelArea * scale;
            }
        });

        var result = new float[nOut * _projDim];
        fixed (float* pPooled = pooled, pResult = result)
        {
            nint pooledBase = (nint)pPooled, resultBase = (nint)pResult;
            var mmProjW = _mmProjW;
            int embd = _embd, projDim = _projDim;
            float eps = _eps;
            Parallel.For(0, nOut, t =>
            {
                float* curP = (float*)pooledBase + (long)t * embd;
                float* curR = (float*)resultBase + (long)t * projDim;
                SimdKernels.PureRmsNorm(curP, curP, embd, eps);
                SimdKernels.MatVec(curR, mmProjW, curP, projDim, embd, _m.ProjectionType);
            });
        }
        return result;
    }

    /// <summary>
    /// One <c>build_mm</c> linear over all patches: input clamped to [InputMin, InputMax], the BF16 product, output clamped to
    /// [OutputMin, OutputMax].
    /// </summary>
    private void ClampedProduct(float[] input, byte* weights, in Gemma4VClamp clamp, int inDim, float[] output)
    {
        int n = input.Length / inDim, outDim = output.Length / n;
        var clamped = new float[input.Length];
        TensorPrimitives.Clamp(input, clamp.InputMin, clamp.InputMax, clamped);
        VisionOps.MatVecAny(clamped, weights, _m.LinearType, null, n, inDim, outDim, output);
        TensorPrimitives.Clamp(output, clamp.OutputMin, clamp.OutputMax, output);
    }

    private void RmsNormRows(float[] from, float[] to, float[] weight) => Parallel.For(0, from.Length / _embd, p =>
    {
        fixed (float* x = &from[p * _embd], y = &to[p * _embd], w = weight) SimdKernels.RmsNorm(y, x, w, _embd, _eps);
    });

    /// <summary>
    /// 2D-RoPE half: NEOX pairs <c>(j, j+quarterDim)</c> for <c>j in [0, quarterDim)</c>, rotated
    /// by <c>position * ropeTheta^(-2j/(2*quarterDim))</c>. Applied twice per head -- once to the
    /// leading half with the patch's column as <paramref name="position"/>, once to the trailing
    /// half with its row -- never to V.
    /// </summary>
    private static void ApplyRope2DHalf(float* half, int quarterDim, int position, float ropeTheta)
    {
        var nDims = quarterDim * 2;
        for (var j = 0; j < quarterDim; j++)
        {
            var thetaScale = MathF.Pow(ropeTheta, -2f * j / nDims);
            var angle = position * thetaScale;
            var cos = MathF.Cos(angle);
            var sin = MathF.Sin(angle);
            var x0 = half[j];
            var x1 = half[j + quarterDim];
            half[j] = x0 * cos - x1 * sin;
            half[j + quarterDim] = x0 * sin + x1 * cos;
        }
    }
}
