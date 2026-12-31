namespace OpenTail.Stingray.Core;

/// <summary>
/// Extended compute-backend interface for image-processing operations (conv2d, activations,
/// spatial rearrangements). Implemented by backends that can run a full convolutional forward
/// pass without CPU round-trips.
///
/// Inherits from <see cref="IComputeBackend"/> so callers receive Upload/Download/Free/AddInPlace
/// from the same object.
///
/// Tensor layout convention: all spatial tensors are CHW (channels-first), flat float32.
/// </summary>
public interface IImageOpsBackend : IComputeBackend
{
    /// <summary>Whether full, non-causal grouped-query attention is available for this shape.</summary>
    bool SupportsJointGqa(int heads, int kvHeads, int headDim) => false;

    /// <summary>Full attention over all keys, with each group of query heads sharing one KV head.</summary>
    void JointGqa(Tensor output, Tensor q, Tensor k, Tensor v, int rows, int heads, int kvHeads, int headDim)
        => throw new NotSupportedException();

    /// <summary>
    /// 2D convolution (stride=1, same padding by default).
    /// input  [inCh, H, W], weight [outCh, inCh, k, k], bias [outCh]
    /// → output [outCh, H, W]
    /// </summary>
    Tensor Conv2d(Tensor input, Tensor weight, Tensor bias,
                  int inCh, int outCh, int h, int w, int ksize, int padding = -1);

    /// <summary>
    /// 2D convolution via a tiled "implicit GEMM" kernel (im2col computed on the fly inside the
    /// kernel, GEMM-style shared-memory blocking) instead of <see cref="Conv2d"/>'s naive
    /// one-thread-per-pixel accumulation. Same input/weight/bias/output layout and semantics as
    /// <see cref="Conv2d"/> -- combines GEMM-style compute efficiency with zero CPU-side im2col.
    /// </summary>
    Tensor Conv2dImplicitGemm(Tensor input, Tensor weight, Tensor bias,
                              int inCh, int outCh, int h, int w, int ksize, int padding = -1, int stride = 1);

    /// <summary>
    /// A 3x3 convolution like <see cref="Conv2dImplicitGemm"/>, or a quicker one whose results are off by about a thousandth of their size. For the pictures of a clip,
    /// where coding them as video changes more than that.
    /// </summary>
    Tensor Conv3x3Quick(Tensor input, Tensor weight, Tensor bias, int inCh, int outCh, int h, int w) => Conv2dImplicitGemm(input, weight, bias, inCh, outCh, h, w, 3);

    /// <summary>
    /// A 3x3 convolution over the channels of three pictures [inCh, h, w] side by side, oldest first: weight [outCh, 3 * inCh, 3, 3]. It is one output picture of a
    /// 3x3x3 convolution that looks back in time, as the video converters have them. As exact as <see cref="Conv3x3Quick"/>.
    /// </summary>
    Tensor Conv3x3OverTime(Tensor older, Tensor newer, Tensor x, Tensor weight, Tensor bias, int inCh, int outCh, int h, int w)
    {
        var joined = JoinThree(older, newer, x, inCh, h * w);
        var y = Conv3x3Quick(joined, weight, bias, 3 * inCh, outCh, h, w);
        Free(joined);
        return y;
    }

    /// <summary>The channels of three pictures [channels, places], one after the other.</summary>
    Tensor JoinThree(Tensor a, Tensor b, Tensor c, int channels, int places)
    {
        var two = CatChannels(a, channels, b, channels, places);
        var three = CatChannels(two, 2 * channels, c, channels, places);
        Free(two);
        return three;
    }

    /// <summary>
    /// A 3x3 convolution of stride 2 that pads one row at the bottom and one column at the right only: [inCh, H, W] to [outCh, H/2, W/2] for even H and W.
    /// The picture converters halve a picture with it. Only where <see cref="HasGroupNorm"/>.
    /// </summary>
    Tensor Conv2dHalve(Tensor input, Tensor weight, Tensor bias, int inCh, int outCh, int h, int w) => throw new NotSupportedException();

    /// <summary>Whether <see cref="GroupNormSilu"/> and <see cref="Conv2dHalve"/> are there: with them the Stable Diffusion family's picture converters run on this device.</summary>
    bool HasGroupNorm => false;

    /// <summary>
    /// Fused GroupNorm + SiLU for a GPU-resident [C,H,W] tensor -- input/weight/bias/output all
    /// stay on-device, no CPU round-trip. Exists specifically so a ResBlock's conv→norm→silu→conv
    /// chain can run entirely GPU-resident (see VaeDecoder's ResBlockGpu) instead of downloading
    /// to CPU between every op purely to run GroupNorm/SiLU there.
    /// </summary>
    Tensor GroupNormSilu(Tensor x, Tensor weight, Tensor bias, int c, int hw, int groups = 32, float eps = 1e-5f);

    /// <summary>Plain GPU-resident GroupNorm, no activation fused in -- for blocks (like
    /// SpatialTransformer's pre-proj_in norm) whose real model has no SiLU here, unlike ResBlock's
    /// norms where <see cref="GroupNormSilu"/> is correct.</summary>
    Tensor GroupNormGpu(Tensor x, Tensor weight, Tensor bias, int c, int hw, int groups = 32, float eps = 1e-5f);

    /// <summary>
    /// In-place per-channel scalar broadcast-add: x[c,h,w] += bias[c] for every spatial position.
    /// Added for the SDXL UNet GPU-residency rewrite (docs/067) -- ResBlock's timestep-embedding
    /// injection needs this and no existing op covers it (not same-shape, not GroupNorm/SiLU).
    /// </summary>
    void AddChannelBroadcastInPlace(Tensor x, Tensor perChannelBias, int c, int hw);

    /// <summary>
    /// In-place row broadcast-add: x[row,d] += bias[d] for every row -- the standard Linear-layer
    /// bias for a GPU-resident [N,D] Lin()/GEMM output. Distinct from
    /// <see cref="AddChannelBroadcastInPlace"/> (transposed broadcast axis, see that shader's doc
    /// comment) -- not interchangeable.
    /// </summary>
    void AddRowBroadcastInPlace(Tensor x, Tensor rowBias, int n, int d);

    /// <summary>GPU-resident LayerNorm over the last axis: input/output [N,C], weight/bias [C].</summary>
    Tensor LayerNormGpu(Tensor x, Tensor weight, Tensor bias, int n, int c, float eps = 1e-5f);

    /// <summary>GPU-resident LayerNorm writing directly to preallocated output tensor.</summary>
    void LayerNormGpu(Tensor output, Tensor x, Tensor weight, Tensor bias, int n, int c, float eps = 1e-5f)
        => throw new NotSupportedException();

    /// <summary>GEGLU gate: input [N,2*D] (val half, gate half) -> output [N,D] = val * gelu(gate).</summary>
    Tensor GeGlu(Tensor x, int n, int d);

    /// <summary>Permute [C,H*W] -> [H*W,C] (channels-first to sequence-first).</summary>
    Tensor PermuteChwToHwc(Tensor x, int c, int hw);

    /// <summary>Inverse of <see cref="PermuteChwToHwc"/>: [H*W,C] -> [C,H*W].</summary>
    Tensor PermuteHwcToChw(Tensor x, int c, int hw);

    /// <summary>
    /// Multi-head scaled-dot-product attention (bidirectional, no causal mask, no KV cache) for
    /// vision-transformer-shaped self/cross attention. Q [qSeq, numHeads*headDim], K/V
    /// [kvSeq, numHeads*headDim] -> output [qSeq, numHeads*headDim]. Math matches
    /// DiffusionOps.MultiHeadAttention exactly (scale=1/sqrt(headDim), stable softmax, no mask).
    /// headDim must be &lt;=128 (fixed-size shader accumulator; every real caller uses 64).
    /// </summary>
    Tensor MultiHeadAttention(Tensor q, Tensor k, Tensor v, int qSeq, int kvSeq, int numHeads, int headDim);

    /// <summary>
    /// In-place output variant of <see cref="MultiHeadAttention"/> to avoid allocations.
    /// </summary>
    void MultiHeadAttention(Tensor output, Tensor q, Tensor k, Tensor v, int qSeq, int kvSeq, int numHeads, int headDim)
        => throw new NotSupportedException();

    /// <summary>
    /// Tiled ("flash-attention"-style) variant of <see cref="MultiHeadAttention"/> -- same math,
    /// same input/output layout, replaces the naive shader's one-thread-per-(query,head) design
    /// with row/column tiling and shared memory reuse of K/V. Supports headDim=64 and headDim=128.
    /// </summary>
    Tensor MultiHeadAttentionTiled(Tensor q, Tensor k, Tensor v, int qSeq, int kvSeq, int numHeads, int headDim)
        => throw new NotSupportedException();

    /// <summary>
    /// Tiled ("flash-attention"-style) multi-head attention writing into preallocated output tensor.
    /// Supports headDim=64 and headDim=128.
    /// </summary>
    void MultiHeadAttentionTiled(Tensor output, Tensor q, Tensor k, Tensor v, int qSeq, int kvSeq, int numHeads, int headDim)
        => throw new NotSupportedException();

    /// <summary>LeakyReLU in-place: x[i] = x[i] >= 0 ? x[i] : negSlope * x[i]</summary>
    void LeakyReluInPlace(Tensor x, float negSlope);

    /// <summary>Scale in-place: x[i] *= scale</summary>
    void ScaleInPlace(Tensor x, float scale);

    /// <summary>Scaled add in-place: dst[i] += src[i] * scale</summary>
    void AddScaledInPlace(Tensor dst, Tensor src, float scale);

    /// <summary>Clamp in-place: x[i] = clamp(x[i], min, max)</summary>
    void ClampInPlace(Tensor x, float min, float max);

    /// <summary>
    /// Channel concatenation along C axis.
    /// a [aCh, hw], b [bCh, hw] → output [(aCh+bCh), hw]
    /// </summary>
    Tensor CatChannels(Tensor a, int aCh, Tensor b, int bCh, int hw);

    /// <summary>
    /// Pixel shuffle: [inCh, H, W] → [inCh/r², H*r, W*r]
    /// where r = upscaleFactor.
    /// </summary>
    Tensor PixelShuffleGpu(Tensor input, int inCh, int h, int w, int upscaleFactor);

    /// <summary>
    /// Pixel unshuffle (inverse of pixel shuffle): [inCh, H*r, W*r] → [inCh*r², H, W]
    /// where r = downscaleFactor.
    /// </summary>
    Tensor PixelUnshuffleGpu(Tensor input, int inCh, int h, int w, int downscaleFactor);

    /// <summary>
    /// Nearest-neighbor 2× upsample: [ch, H, W] → [ch, 2H, 2W]
    /// </summary>
    Tensor Upsample2xGpu(Tensor input, int ch, int h, int w);

    /// <summary>Whether <see cref="ChannelRmsNorm"/> and <see cref="AddUpsampledShortcut"/> are there: with them the Wan family's picture converters run on this device.</summary>
    bool HasChannelNorm => false;

    /// <summary>Divides the c channels of each of the hw places of a picture [c, hw] by their root mean square and multiplies them by <paramref name="gamma"/> [c],
    /// with SiLU after it if asked. <paramref name="output"/> may be <paramref name="x"/>.</summary>
    void ChannelRmsNorm(Tensor output, Tensor x, Tensor gamma, int c, int hw, float eps, bool silu) => throw new NotSupportedException();

    /// <summary>Adds a picture [inCh, h, w] to one of twice the size [outCh, 2h, 2w]. Every input channel is repeated, and the copies are dealt out as (frame, row,
    /// column) places of an output channel; of <paramref name="frames"/> frames only the last one counts.</summary>
    void AddUpsampledShortcut(Tensor picture, Tensor x, int inCh, int outCh, int frames, int h, int w) => throw new NotSupportedException();

    /// <summary>Whether <see cref="SnakeInPlace"/> and <see cref="Widen"/> are there: with them ACE-Music's sound converter runs on this device.</summary>
    bool HasSnake => false;

    /// <summary>x += sin(alpha x)² * inverseBeta over a picture x [c, h, w], with one <paramref name="alpha"/> and one <paramref name="inverseBeta"/> for each of the w columns.</summary>
    void SnakeInPlace(Tensor x, Tensor alpha, Tensor inverseBeta, int c, int h, int w) => throw new NotSupportedException();

    /// <summary>
    /// A picture x [c * down * across, h, w] as one of [c, h * down, w * across]: a place becomes down x across places, whose values are neighbouring channels,
    /// row by row. Each of them also gets the value of <paramref name="shortcut"/> [c, h, w] there.
    /// </summary>
    void Widen(Tensor output, Tensor x, Tensor shortcut, int c, int h, int w, int down, int across) => throw new NotSupportedException();

    // ── Batch recording ──────────────────────────────────────────────────────
    // BeginBatch/EndBatch enable dispatching the entire forward pass as a single
    // GPU command buffer submission, eliminating per-dispatch queue-submit overhead.
    // Free() calls between Begin/EndBatch are automatically deferred until after submit.

    /// <summary>Begin recording: subsequent dispatches are batched into one submission.</summary>
    void BeginBatch();

    /// <summary>
    /// Insert a compute→compute memory barrier (all prior writes visible to subsequent reads).
    /// Required between dispatches that have data dependencies in batch recording mode.
    /// No-op when not batching.
    /// </summary>
    void BatchBarrier();

    /// <summary>End batch: submit all recorded dispatches, wait for completion, process deferred frees.</summary>
    void EndBatch();
}
