using System.Threading.Tasks;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.Flux2;

/// <summary>
/// Text encoder for FLUX.2 Klein 4B: the Qwen3-4B causal LM (<c>Qwen3ForCausalLM</c>, the Klein
/// repository's <c>text_encoder/</c>, BF16 safetensors) run on the CPU in FP32, returning the
/// concatenated hidden states of three layers as the DiT's text context.
/// </summary>
/// <remarks>
/// <para>What the reference does (diffusers <c>pipeline_flux2_klein.py</c>, <c>_get_qwen3_prompt_embeds</c>):
/// the prompt goes through the Qwen3 chat template with one user turn, <c>add_generation_prompt=True</c> and
/// <c>enable_thinking=False</c>, then is padded on the right to 512 tokens with <c>&lt;|endoftext|&gt;</c> and
/// run with an attention mask. It takes <c>output_hidden_states[9]</c>, <c>[18]</c> and <c>[27]</c>
/// (HF's <c>hidden_states[k]</c> is the output after k layers, before the final norm), stacks them and
/// reshapes to <c>[512, 3 x 2560]</c>, so the first 2560 channels are layer 9.</para>
/// <para>The DiT consumes all 512 positions, including the padding positions, so this encoder returns all
/// of them. With right padding and causal attention, real-token rows do not depend on the padding, and
/// the tests check that.</para>
/// <para>Golden status: there is no Python reference on this machine, so no golden is recorded for these
/// embeddings. They are checked by structural tests here and by the end-to-end image in plan item 3.3.</para>
/// </remarks>
public sealed class Flux2KleinTextEncoder : IDisposable
{
    public const int MaxSequenceLength = 512;
    public const int Hidden = 2560;
    public const int Layers = 36;
    public const int Vocab = 151936;
    public const int QueryHeads = 32;
    public const int KvHeads = 8;
    public const int HeadDim = 128;
    public const int Intermediate = 9728;
    public const int OutDim = 3 * Hidden;

    /// <summary>diffusers <c>hidden_states[k]</c> indices: the output after k layers.</summary>
    public static readonly int[] TapHiddenStates = [9, 18, 27];

    private const float Eps = 1e-6f;
    private const float RopeTheta = 1_000_000f;
    private const int PadTokenId = 151643;   // <|endoftext|>
    private const int ImEndTokenId = 151645; // <|im_end|>

    private readonly IWeightLoader _weights;
    private readonly GgufTokenizer _tokenizer;
    private readonly float[] _invFreq = new float[HeadDim / 2];
    private readonly Lazy<float[]> _embedTable;

    public Flux2KleinTextEncoder(string textEncoderDir, string tokenizerDir)
    {
        _weights = SafetensorsLoader.OpenDirectory(textEncoderDir);
        var (tokens, merges, added) = HfBpeTokenizerLoader.Load(tokenizerDir);
        _tokenizer = GgufTokenizer.FromSource(new TokenizerSource
        {
            Tokens = tokens,
            Merges = merges,
            AdditionalSpecialTokens = added,
            BosTokenId = PadTokenId,
            EosTokenId = ImEndTokenId,
            UnknownTokenId = PadTokenId,
            PadTokenId = PadTokenId,
            AddBosToken = false,
            ModelFamily = "gpt2",
        });
        for (int i = 0; i < HeadDim / 2; i++)
            _invFreq[i] = MathF.Pow(RopeTheta, -2f * i / HeadDim);
        _embedTable = new Lazy<float[]>(() => _weights.ReadF32("model.embed_tokens.weight"));
    }

    /// <summary>The Qwen3 chat template for one user turn with thinking disabled.</summary>
    public static string RenderPrompt(string userText) =>
        "<|im_start|>user\n" + userText + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    /// <summary>Token ids of the rendered prompt, truncated to <paramref name="maxLength"/> like the reference.</summary>
    public int[] Tokenize(string prompt, int maxLength = MaxSequenceLength)
    {
        var ids = _tokenizer.Encode(RenderPrompt(prompt)).ToArray();
        return ids.Length <= maxLength ? ids : ids[..maxLength];
    }

    /// <summary>
    /// Returns the text context, row-major <c>[maxLength, 3 x 2560]</c>: row t is
    /// <c>[layer 9 (t) | layer 18 (t) | layer 27 (t)]</c>. Positions past the prompt are padding and are
    /// included, as the DiT expects.
    /// </summary>
    public float[] Encode(string prompt, int maxLength = MaxSequenceLength)
    {
        int[] ids = Tokenize(prompt, maxLength);
        float[][] taps = RunLayers(ids, maxLength, out _);
        var result = new float[maxLength * OutDim];
        for (int t = 0; t < maxLength; t++)
            for (int ti = 0; ti < TapHiddenStates.Length; ti++)
                Array.Copy(taps[ti], t * Hidden, result, t * OutDim + ti * Hidden, Hidden);
        return result;
    }

    /// <summary>
    /// Diagnostic: the <paramref name="k"/> most likely next tokens after the rendered prompt, from the final RMSNorm and
    /// the tied embedding at the last real position. A correct causal LM continues the prompt plausibly, so this checks
    /// the forward pass without any reference implementation.
    /// </summary>
    public (int Id, string Text, float Logit)[] PredictNextTokens(string prompt, int k)
    {
        int[] ids = Tokenize(prompt);
        RunLayers(ids, MaxSequenceLength, out float[] normed);
        float[] embed = _embedTable.Value;
        var logits = new float[Vocab];
        for (int v = 0; v < Vocab; v++)
        {
            float s = 0f;
            int b = v * Hidden;
            for (int d = 0; d < Hidden; d++) s += normed[d] * embed[b + d];
            logits[v] = s;
        }
        return Enumerable.Range(0, Vocab)
            .OrderByDescending(v => logits[v])
            .Take(k)
            .Select(v => (v, _tokenizer.Decode(new[] { v }), logits[v]))
            .ToArray();
    }

    /// <summary>Decodes one token id to its text (diagnostics).</summary>
    public string Decode(int tokenId) => _tokenizer.Decode(new[] { tokenId });

    /// <summary>Runs the 36 layers. Returns the three tapped layer outputs (before the final norm) and the final-normed
    /// row at the last real position.</summary>
    private float[][] RunLayers(int[] ids, int len, out float[] lastNormed)
    {
        int realCount = ids.Length;

        var tokens = new int[len];
        for (int t = 0; t < len; t++) tokens[t] = t < realCount ? ids[t] : PadTokenId;

        float[] x = new float[len * Hidden];
        float[] embed = _embedTable.Value;
        for (int t = 0; t < len; t++)
            Array.Copy(embed, tokens[t] * Hidden, x, t * Hidden, Hidden);

        var taps = new float[TapHiddenStates.Length][];
        for (int layer = 0; layer < Layers; layer++)
        {
            x = DecoderLayer(x, layer, len, realCount);
            // DecoderLayer updates x in place and returns it, so a tap must be a copy: storing the reference would leave every
            // tap holding the final layer's values.
            for (int ti = 0; ti < TapHiddenStates.Length; ti++)
                if (TapHiddenStates[ti] == layer + 1) taps[ti] = (float[])x.Clone();
        }

        var lastRow = new float[Hidden];
        Array.Copy(x, (realCount - 1) * Hidden, lastRow, 0, Hidden);
        lastNormed = RmsNormRows(lastRow, 1, Hidden, _weights.ReadF32("model.norm.weight"));
        return taps;
    }
    private float[] DecoderLayer(float[] x, int layer, int len, int realCount)
    {
        string p = $"model.layers.{layer}.";
        int qDim = QueryHeads * HeadDim;
        int kvDim = KvHeads * HeadDim;

        // Self-attention block.
        var h = RmsNormRows(x, len, Hidden, _weights.ReadF32(p + "input_layernorm.weight"));
        var q = Linear(h, len, Hidden, _weights.ReadF32(p + "self_attn.q_proj.weight"), qDim);
        var k = Linear(h, len, Hidden, _weights.ReadF32(p + "self_attn.k_proj.weight"), kvDim);
        var v = Linear(h, len, Hidden, _weights.ReadF32(p + "self_attn.v_proj.weight"), kvDim);
        q = RmsNormRows(q, len * QueryHeads, HeadDim, _weights.ReadF32(p + "self_attn.q_norm.weight"));
        k = RmsNormRows(k, len * KvHeads, HeadDim, _weights.ReadF32(p + "self_attn.k_norm.weight"));
        ApplyRope(q, len, QueryHeads);
        ApplyRope(k, len, KvHeads);
        var attn = CausalAttention(q, k, v, len, realCount);
        var o = Linear(attn, len, qDim, _weights.ReadF32(p + "self_attn.o_proj.weight"), Hidden);
        for (int i = 0; i < x.Length; i++) x[i] += o[i];

        // SwiGLU MLP block.
        var h2 = RmsNormRows(x, len, Hidden, _weights.ReadF32(p + "post_attention_layernorm.weight"));
        var gate = Linear(h2, len, Hidden, _weights.ReadF32(p + "mlp.gate_proj.weight"), Intermediate);
        var up = Linear(h2, len, Hidden, _weights.ReadF32(p + "mlp.up_proj.weight"), Intermediate);
        for (int i = 0; i < gate.Length; i++)
        {
            float g = gate[i];
            gate[i] = g / (1f + MathF.Exp(-g)) * up[i];
        }
        var down = Linear(gate, len, Intermediate, _weights.ReadF32(p + "mlp.down_proj.weight"), Hidden);
        for (int i = 0; i < x.Length; i++) x[i] += down[i];
        return x;
    }

    /// <summary>y[r, :] = x[r, :] * rsqrt(mean(x[r]^2) + eps) * weight. Also applied per head (rows of 128).</summary>
    private static float[] RmsNormRows(float[] x, int rows, int dim, float[] weight)
    {
        var y = new float[rows * dim];
        for (int r = 0; r < rows; r++)
        {
            int b = r * dim;
            float ss = 0f;
            for (int i = 0; i < dim; i++) ss += x[b + i] * x[b + i];
            float inv = 1f / MathF.Sqrt(ss / dim + Eps);
            for (int i = 0; i < dim; i++) y[b + i] = x[b + i] * inv * weight[i];
        }
        return y;
    }

    /// <summary>y[rows, outDim] = x[rows, inDim] · W^T, with W stored out x in (row-major).</summary>
    private static unsafe float[] Linear(float[] x, int rows, int inDim, float[] w, int outDim)
    {
        var y = new float[rows * outDim];
        fixed (float* xp = x, wp = w, yp = y)
        {
            CpuSgemm.Gemm(rows, outDim, inDim, 1f,
                xp, inDim, 1,
                wp, 1, inDim,
                0f, yp, outDim);
        }
        return y;
    }

    /// <summary>Rotate-half RoPE (the Qwen3 layout): for each head, pairs (i, i+64) turn by t * theta^(-2i/128).</summary>
    private void ApplyRope(float[] x, int len, int heads)
    {
        int half = HeadDim / 2;
        for (int t = 0; t < len; t++)
        {
            for (int hd = 0; hd < heads; hd++)
            {
                int b = (t * heads + hd) * HeadDim;
                for (int i = 0; i < half; i++)
                {
                    float angle = t * _invFreq[i];
                    float c = MathF.Cos(angle), s = MathF.Sin(angle);
                    float a = x[b + i], bb = x[b + i + half];
                    x[b + i] = a * c - bb * s;
                    x[b + i + half] = bb * c + a * s;
                }
            }
        }
    }

    /// <summary>
    /// Causal attention with grouped KV heads (4 query heads per KV head). Keys are limited to positions
    /// that are both at or before the query and inside the prompt, which is the causal mask plus the
    /// padding mask.
    /// </summary>
    private static float[] CausalAttention(float[] q, float[] k, float[] v, int len, int realCount)
    {
        int qDim = QueryHeads * HeadDim;
        int kvDim = KvHeads * HeadDim;
        int group = QueryHeads / KvHeads;
        float scale = 1f / MathF.Sqrt(HeadDim);
        var output = new float[len * qDim];
        int lastKey = realCount - 1;

        DiffusionParallel.For(0, QueryHeads, h =>
        {
            int kvh = h / group;
            var scores = new float[len];
            for (int t = 0; t < len; t++)
            {
                int qb = t * qDim + h * HeadDim;
                int jEnd = Math.Min(t, lastKey);
                float max = float.NegativeInfinity;
                for (int j = 0; j <= jEnd; j++)
                {
                    int kb = j * kvDim + kvh * HeadDim;
                    float dot = 0f;
                    for (int d = 0; d < HeadDim; d++) dot += q[qb + d] * k[kb + d];
                    dot *= scale;
                    scores[j] = dot;
                    if (dot > max) max = dot;
                }
                float sum = 0f;
                for (int j = 0; j <= jEnd; j++)
                {
                    float e = MathF.Exp(scores[j] - max);
                    scores[j] = e;
                    sum += e;
                }
                float inv = 1f / sum;
                int ob = t * qDim + h * HeadDim;
                for (int d = 0; d < HeadDim; d++) output[ob + d] = 0f;
                for (int j = 0; j <= jEnd; j++)
                {
                    float w = scores[j] * inv;
                    int vb = j * kvDim + kvh * HeadDim;
                    for (int d = 0; d < HeadDim; d++) output[ob + d] += w * v[vb + d];
                }
            }
        });
        _ = kvDim;
        return output;
    }

    public void Dispose()
    {
        _weights.Dispose();
    }
}
