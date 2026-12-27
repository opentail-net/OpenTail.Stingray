
namespace OpenTail.Stingray.Diffusion.TextEncoders;

/// <summary>
/// OpenCLIP (ViT-bigG/14) text encoder for SDXL.
/// Supports both native OpenCLIP naming (transformer.resblocks) and HuggingFace naming (text_model.encoder.layers).
/// </summary>
public sealed class OpenClipGEncoder : IDisposable
{
    private const int Layers    = 32;
    private const int Dim       = 1280;
    // ViT-bigG-14 text tower: 20 heads x 64 (stable-diffusion.cpp clip.hpp OPEN_CLIP_VIT_BIGG_14,
    // n_head = 20). This was 16 x 80 until 2026-09-24; row 0 still matched the reference (a
    // single-key softmax ignores Q/K), later rows drifted to ~0.5 cosine.
    private const int Heads     = 20;
    private const int HeadDim   = 64;
    private const int MlpDim    = 5120;
    private const int MaxSeqLen = 77;

    private readonly IWeightLoader _st;
    private readonly string _prefix;
    private readonly bool _isOpenClipFormat;

    // Perf (2026-09-11): same fix as ClipLEncoder -- _st.ReadF32 does a real disk read every call,
    // no caching, and Encode() runs twice per generation (cond+uncond) re-reading the same ~200
    // weight tensors (32 layers x ~6 each) both times.
    private readonly Dictionary<string, float[]> _weightCache = new(StringComparer.Ordinal);
    private float[] Wt(string name)
    {
        if (_weightCache.TryGetValue(name, out var w)) return w;
        w = _st.ReadF32(name);
        _weightCache[name] = w;
        return w;
    }

    public OpenClipGEncoder(IWeightLoader st, string prefix = "")
    {
        _st = st;
        _prefix = prefix;
        _isOpenClipFormat = st.Contains($"{prefix}token_embedding.weight") || st.Contains($"{prefix}transformer.resblocks.0.ln_1.weight");
    }

    /// <param name="clipSkip">How many final transformer blocks to skip for the selected hidden state. 1 keeps the SDXL penultimate-state behavior.</param>
    public (float[] penultimateHidden, float[] pooled) Encode(int[] tokens, int clipSkip = 1)
    {
        int conditioningLayer = OpenTail.Stingray.Diffusion.SDXL.SdxlClipSkip.LayerIndex(Layers, clipSkip);
        int seq = MaxSeqLen;
        var ids = new int[seq];
        int copy = Math.Min(tokens.Length, seq);
        Array.Copy(tokens, ids, copy);

        // Real bug found and fixed 2026-09-21 (SD3.5 composition-bug investigation, found via a
        // real token-ID dump against the reference): Sd3Pipeline shares ONE ClipTokenizer's
        // output (which pads trailing positions with EOS/49407 repeated, the real CLIP-L/HF
        // convention) for BOTH CLIP-L and CLIP-G. But the real reference's separate CLIP-G
        // tokenizer pads trailing positions with 0, not repeated EOS -- confirmed directly:
        // reference clip_g token dump is "...,2175,49407,0,0,0,...", not "...,49407,49407,...".
        // Zero out everything after the first EOS occurrence to match (content + the one real EOS
        // stay untouched).
        const int EosTokenId = 49407;
        int firstEosPos = Array.IndexOf(ids, EosTokenId, 0, copy);
        if (firstEosPos >= 0)
            Array.Clear(ids, firstEosPos + 1, seq - (firstEosPos + 1));

        float[] tokEmb, posEmb;
        if (_isOpenClipFormat)
        {
            tokEmb = Wt($"{_prefix}token_embedding.weight");
            posEmb = Wt($"{_prefix}positional_embedding");
        }
        else
        {
            tokEmb = Wt($"{_prefix}embeddings.token_embedding.weight");
            posEmb = Wt($"{_prefix}embeddings.position_embedding.weight");
        }

        var x = new float[seq * Dim];
        for (int t = 0; t < seq; t++)
        {
            int tokOff = ids[t] * Dim;
            int posOff = t * Dim;
            int xOff   = t * Dim;
            for (int d = 0; d < Dim; d++)
                x[xOff + d] = tokEmb[tokOff + d] + posEmb[posOff + d];
        }

        float[]? penultimateState = null;

        // 32 encoder layers
        for (int i = 0; i < Layers; i++)
        {
            x = _isOpenClipFormat ? OpenClipLayer(x, seq, i) : HuggingFaceLayer(x, seq, i);
            if (i == conditioningLayer)
            {
                penultimateState = (float[])x.Clone();
            }
        }

        // Final layer norm
        string lnFinalKey = _isOpenClipFormat ? $"{_prefix}ln_final.weight" : $"{_prefix}final_layer_norm.weight";
        string lnFinalBiasKey = _isOpenClipFormat ? $"{_prefix}ln_final.bias" : $"{_prefix}final_layer_norm.bias";
        var lnW = Wt(lnFinalKey);
        var lnB = Wt(lnFinalBiasKey);
        DiffusionOps.LayerNorm(x, lnW, lnB, Dim);

        // Find EOS token position (49407)
        int eosPos = copy - 1;
        for (int t = 0; t < copy; t++)
        {
            if (ids[t] == 49407) { eosPos = t; break; }
        }

        var eosVector = x.AsSpan(eosPos * Dim, Dim).ToArray();

        // text_projection [1280, 1280]
        float[] pooled;
        string projKey = $"{_prefix}text_projection";
        if (!_st.Contains(projKey)) projKey = $"{_prefix}text_projection.weight";

        if (_st.Contains(projKey))
        {
            pooled = DiffusionOps.Linear(eosVector, Projection(projKey), null, 1, Dim, Dim);
        }
        else
        {
            pooled = eosVector;
        }

        return (penultimateState ?? x, pooled);
    }

    private float[]? _projection;

    private float[] Projection(string key) =>
        _projection ??= ToLinearLayout(Wt(key), Dim, transposedByName: !key.EndsWith(".weight", StringComparison.Ordinal));

    /// <summary>
    /// The pooled projection as rows of output weights, which <see cref="DiffusionOps.Linear"/> takes. OpenCLIP multiplies <c>x @ W</c>, so SDXL's
    /// single files store the transpose of the diffusers matrix (<c>single_file_utils.py</c> transposes it on load). Until 2026-12-22 it was used as
    /// stored, which gave SDXL a wrong pooled prompt vector. Some fine-tunes (RealVisXL 5.0) keep the diffusers layout under the OpenCLIP name, so the
    /// name alone does not decide: eight pairs of values of this encoder do, and the name is used only when they fit neither layout.
    /// </summary>
    internal static float[] ToLinearLayout(float[] w, int dim, bool transposedByName)
    {
        bool transposed = transposedByName;
        if (dim == Dim)
        {
            float asLinear = 0, asTranspose = 0;
            foreach (var (i, j, ij, ji) in s_projectionPairs)
            {
                float a = w[i * dim + j], b = w[j * dim + i];
                asLinear += MathF.Abs(a - ij) + MathF.Abs(b - ji);
                asTranspose += MathF.Abs(a - ji) + MathF.Abs(b - ij);
            }
            if (MathF.Min(asLinear, asTranspose) < 0.25f * MathF.Max(asLinear, asTranspose)) transposed = asTranspose < asLinear;
        }
        if (!transposed) return w;

        var linear = new float[w.Length];
        for (int i = 0; i < dim; i++)
            for (int j = 0; j < dim; j++)
                linear[j * dim + i] = w[i * dim + j];
        return linear;
    }

    /// <summary>Elements (i, j) and (j, i) of OpenCLIP bigG's projection in the diffusers layout, from SD 3.5's <c>text_encoder_2</c>.</summary>
    internal static readonly (int I, int J, float Ij, float Ji)[] s_projectionPairs =
    [
        (433, 401, -0.003f, 0.231f), (1224, 928, 0.164f, -0.038f), (408, 183, 0.042f, -0.141f), (475, 266, 0.007f, -0.16f),
        (1241, 542, 0.04f, -0.126f), (1141, 654, 0.147f, -0.017f), (1274, 716, 0.159f, 0.002f), (897, 668, 0.069f, -0.086f),
    ];

    private float[] OpenClipLayer(float[] x, int seq, int layerIdx)
    {
        string p = $"{_prefix}transformer.resblocks.{layerIdx}";

        // LN1 + Attention
        var lnW1 = Wt($"{p}.ln_1.weight");
        var lnB1 = Wt($"{p}.ln_1.bias");
        var xNorm = (float[])x.Clone();
        DiffusionOps.LayerNorm(xNorm, lnW1, lnB1, Dim);

        var inProjB = Wt($"{p}.attn.in_proj_bias");
        var outProjB = Wt($"{p}.attn.out_proj.bias");

        // in_proj projects to 3 * Dim (Q, K, V)
        var qkv = HalfInFile.Linear(_st, $"{p}.attn.in_proj_weight", Wt, xNorm, inProjB, seq, Dim, 3 * Dim);
        var q = new float[seq * Dim];
        var k = new float[seq * Dim];
        var v = new float[seq * Dim];
        for (int t = 0; t < seq; t++)
        {
            int tOff = t * 3 * Dim;
            Array.Copy(qkv, tOff, q, t * Dim, Dim);
            Array.Copy(qkv, tOff + Dim, k, t * Dim, Dim);
            Array.Copy(qkv, tOff + 2 * Dim, v, t * Dim, Dim);
        }

        // CLIP's text model is causal, like GPT.
        var attnOut = new float[seq * Dim];
        PackedAttention.Run(q, k, v, attnOut, seq, seq, Heads, HeadDim, parallel: DiffusionParallel.Options(), range: i => (0, i + 1));

        var attnProj = HalfInFile.Linear(_st, $"{p}.attn.out_proj.weight", Wt, attnOut, outProjB, seq, Dim, Dim);
        for (int i = 0; i < x.Length; i++) x[i] += attnProj[i];

        // LN2 + MLP
        var lnW2 = Wt($"{p}.ln_2.weight");
        var lnB2 = Wt($"{p}.ln_2.bias");
        var xNorm2 = (float[])x.Clone();
        DiffusionOps.LayerNorm(xNorm2, lnW2, lnB2, Dim);

        var cFcB = Wt($"{p}.mlp.c_fc.bias");
        var cProjB = Wt($"{p}.mlp.c_proj.bias");

        var mlpH = HalfInFile.Linear(_st, $"{p}.mlp.c_fc.weight", Wt, xNorm2, cFcB, seq, Dim, MlpDim);
        DiffusionOps.GeluInPlace(mlpH);
        var mlpOut = HalfInFile.Linear(_st, $"{p}.mlp.c_proj.weight", Wt, mlpH, cProjB, seq, MlpDim, Dim);

        for (int i = 0; i < x.Length; i++) x[i] += mlpOut[i];

        return x;
    }

    private float[] HuggingFaceLayer(float[] x, int seq, int layerIdx)
    {
        string p = $"{_prefix}encoder.layers.{layerIdx}";

        var lnW1 = Wt($"{p}.layer_norm1.weight");
        var lnB1 = Wt($"{p}.layer_norm1.bias");
        var xNorm = (float[])x.Clone();
        DiffusionOps.LayerNorm(xNorm, lnW1, lnB1, Dim);

        var qB = Wt($"{p}.self_attn.q_proj.bias");
        var kB = Wt($"{p}.self_attn.k_proj.bias");
        var vB = Wt($"{p}.self_attn.v_proj.bias");
        var oB = Wt($"{p}.self_attn.out_proj.bias");

        var q = HalfInFile.Linear(_st, $"{p}.self_attn.q_proj.weight", Wt, xNorm, qB, seq, Dim, Dim);
        var k = HalfInFile.Linear(_st, $"{p}.self_attn.k_proj.weight", Wt, xNorm, kB, seq, Dim, Dim);
        var v = HalfInFile.Linear(_st, $"{p}.self_attn.v_proj.weight", Wt, xNorm, vB, seq, Dim, Dim);

        // CLIP's text model is causal, like GPT.
        var attnOut = new float[seq * Dim];
        PackedAttention.Run(q, k, v, attnOut, seq, seq, Heads, HeadDim, parallel: DiffusionParallel.Options(), range: i => (0, i + 1));

        var attnProj = HalfInFile.Linear(_st, $"{p}.self_attn.out_proj.weight", Wt, attnOut, oB, seq, Dim, Dim);
        for (int i = 0; i < x.Length; i++) x[i] += attnProj[i];

        var lnW2 = Wt($"{p}.layer_norm2.weight");
        var lnB2 = Wt($"{p}.layer_norm2.bias");
        var xNorm2 = (float[])x.Clone();
        DiffusionOps.LayerNorm(xNorm2, lnW2, lnB2, Dim);

        var fc1B = Wt($"{p}.mlp.fc1.bias");
        var fc2B = Wt($"{p}.mlp.fc2.bias");

        var mlpH = HalfInFile.Linear(_st, $"{p}.mlp.fc1.weight", Wt, xNorm2, fc1B, seq, Dim, MlpDim);
        DiffusionOps.GeluInPlace(mlpH);
        var mlpOut = HalfInFile.Linear(_st, $"{p}.mlp.fc2.weight", Wt, mlpH, fc2B, seq, MlpDim, Dim);

        for (int i = 0; i < x.Length; i++) x[i] += mlpOut[i];

        return x;
    }

    public void Dispose() => _st.Dispose();
}
