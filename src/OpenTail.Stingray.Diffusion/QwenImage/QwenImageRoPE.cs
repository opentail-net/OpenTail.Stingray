using OpenTail.Stingray.Diffusion.Primitives;

namespace OpenTail.Stingray.Diffusion.QwenImage;

/// <summary>
/// 3D Rotary Positional Embedding (3D-RoPE) for Qwen Image.
/// Decomposes 128 head dimension into 3 axes: {16, 56, 56} for (time, height, width) with theta = 10000.
/// Reference: examples/stable-diffusion.cpp's `Rope::gen_qwen_image_ids`/`gen_vid_ids`
/// (src/model/common/rope.hpp) -- confirmed in-repo 2026-09-18 during the checkerboard-artifact
/// investigation (docs/089).
///
/// <para><b>REAL BUG FOUND AND FIXED here</b>: the previous version treated text tokens with a
/// completely different scheme from image tokens (full-128-dim single-axis RoPE at sequential
/// positions 0..txtLen-1) -- but the real reference gives text tokens the SAME 3-axis scheme as
/// image tokens, with the SAME position value repeated across all 3 axes (t=h=w=txt_ids[j]),
/// starting at `txt_id_start = max(h_len, w_len) / 2` (integer division), NOT 0. Image tokens
/// also use a CENTERED offset (`scale_rope=true` in the real `gen_vid_ids` call): row/col
/// positions range from `-len/2` to `len-1-len/2`, not `0..len-1`. Mixing an incompatible text
/// position scheme with the image scheme corrupts every joint (image-text) attention term while
/// leaving local image-image relative-RoPE relationships intact -- consistent with the observed
/// severe, periodic checkerboard/tiling artifact (locally-coherent texture, no global structure).
/// </para>
///
/// <para><b>SECOND REAL BUG FOUND AND FIXED 2026-09-19 (docs/092)</b>: this file also delegated to
/// <see cref="SplitHalfRoPE"/> (split-half/"NEOX" pairing), but the real reference uses
/// adjacent-pair ("interleaved"/"GPT-J") pairing. Confirmed against
/// `examples/diffusers/src/diffusers/models/transformers/transformer_qwenimage.py`'s
/// `apply_rotary_emb_qwen` -- every real call site (`img_query`/`img_key`/`txt_query`/`txt_key`)
/// passes `use_real=False`, taking the complex-number path:
/// `x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))` -- still adjacent
/// pairs, just via complex multiplication instead of explicit cos/sin. Same bug class already
/// found and fixed for Wan (2026-08-31) and FLUX.2 (2026-09-18) this session. Axis-dim split
/// (t=16, h=56, w=56), theta, and the txt/img position-scheme fix above are UNCHANGED by this fix
/// -- only the pairing/table-layout convention.</para>
/// </summary>
public static class QwenImageRoPE
{
    public static (float[] cos, float[] sin) Compute3DRoPE(
        int txtLen,
        int imgH,
        int imgW,
        int headDim = 128,
        float theta = 10000.0f)
    {
        var table = new Table(txtLen + imgH * imgW, headDim, theta);

        // Real `txt_id_start = max(h_len, w_len) / 2` (integer division) -- NOT 0.
        int txtIdStart = Math.Max(imgH, imgW) / 2;

        // 1. Text tokens: real scheme -- SAME 3-axis split as image tokens, SAME position value
        //    on all 3 axes, linspace-sequential starting at txtIdStart (real `gen_qwen_image_ids`:
        //    `txt_ids = linspace(txt_id_start, txt_id_start + context_len - 1, context_len)`,
        //    each token gets `{txt_ids[j], txt_ids[j], txt_ids[j]}`).
        for (int i = 0; i < txtLen; i++)
        {
            int pos = txtIdStart + i;
            table.Fill(i, pos, pos, pos);
        }

        // 2. Image tokens: real scheme -- `scale_rope=true` in the real `gen_vid_ids` call means
        //    row/col offsets are CENTERED (`h_offset = -h_len/2`, `w_offset = -w_len/2`, integer
        //    division), not starting at 0. Time axis is a single frame (t=0, this port doesn't
        //    yet support Qwen-Image-Layered's multi-frame variant).
        int hOffset = -(imgH / 2);
        int wOffset = -(imgW / 2);
        for (int row = 0; row < imgH; row++)
        {
            for (int col = 0; col < imgW; col++)
            {
                int tokenIdx = txtLen + row * imgW + col;
                table.Fill(tokenIdx, 0, hOffset + row, wOffset + col);
            }
        }

        return (table.Cos, table.Sin);
    }

    /// <summary>
    /// Mage-Flow's positions: prompt tokens are not turned at all, and each picture is centred on its own, with its number on the first axis: 0 for the one being
    /// drawn, 1 and up for given ones. For an odd size the centre lies one cell further than Qwen-Image's.
    /// Reference: ComfyUI ldm/mage_flow/model.py (process_img) and stable-diffusion.cpp rope.hpp (gen_mage_flow_pe).
    /// </summary>
    internal static (float[] cos, float[] sin) ComputeMageFlow(int txtLen, IReadOnlyList<(int H, int W)> pictures)
    {
        var table = new Table(txtLen + pictures.Sum(p => p.H * p.W), headDim: 128, theta: 10000f);
        int token = 0;
        for (; token < txtLen; token++) table.Fill(token, 0, 0, 0);
        for (int n = 0; n < pictures.Count; n++)
        {
            var (h, w) = pictures[n];
            for (int row = 0; row < h; row++)
                for (int col = 0; col < w; col++) table.Fill(token++, n, row - (h - h / 2), col - (w - w / 2));
        }
        return (table.Cos, table.Sin);
    }

    /// <summary>The cosines and sines for each token, over three axes that take 16, 56 and 56 of a head's 128 numbers.</summary>
    private sealed class Table(int tokens, int headDim, float theta)
    {
        private const int DimT = 16, DimH = 56, DimW = 56;

        private readonly float[] _t = InterleavedRoPE.ComputeInvFreqs(DimT, theta), _h = InterleavedRoPE.ComputeInvFreqs(DimH, theta), _w = InterleavedRoPE.ComputeInvFreqs(DimW, theta);

        public float[] Cos { get; } = new float[tokens * headDim];
        public float[] Sin { get; } = new float[tokens * headDim];

        public void Fill(int token, int t, int row, int col)
        {
            Span<float> cos = Cos.AsSpan(token * headDim, headDim), sin = Sin.AsSpan(token * headDim, headDim);
            InterleavedRoPE.FillAxisFreqs(cos[..DimT], sin[..DimT], t, _t);
            InterleavedRoPE.FillAxisFreqs(cos.Slice(DimT, DimH), sin.Slice(DimT, DimH), row, _h);
            InterleavedRoPE.FillAxisFreqs(cos.Slice(DimT + DimH, DimW), sin.Slice(DimT + DimH, DimW), col, _w);
        }
    }

    /// <summary>
    /// Applies 3D RoPE in-place to Q or K tensor [seqLen, numHeads, headDim].
    /// </summary>
    public static void ApplyRoPE(float[] qk, float[] cos, float[] sin, int seqLen, int numHeads, int headDim)
        => InterleavedRoPE.ApplyRoPE(qk, cos, sin, seqLen, numHeads, headDim);
}
