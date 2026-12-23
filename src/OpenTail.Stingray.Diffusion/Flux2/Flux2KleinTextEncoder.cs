using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Diffusion.Flux2;

/// <summary>
/// Text encoder for FLUX.2 Klein: the Qwen3 causal LM (<c>Qwen3ForCausalLM</c>, 4B for Klein 4B and 8B for Klein 9B) run on the
/// CPU over FP32 activations, returning the concatenated hidden states of three layers as the DiT's text context. The weights are
/// the Klein repository's <c>text_encoder/</c> folder (safetensors) or a Qwen3 GGUF; the sizes come from the weights.
/// </summary>
/// <remarks>
/// <para>What the reference does (diffusers <c>pipeline_flux2_klein.py</c>, <c>_get_qwen3_prompt_embeds</c>):
/// the prompt goes through the Qwen3 chat template with one user turn, <c>add_generation_prompt=True</c> and
/// <c>enable_thinking=False</c>, then is padded on the right to 512 tokens with <c>&lt;|endoftext|&gt;</c> and
/// run with an attention mask. It takes <c>output_hidden_states[9]</c>, <c>[18]</c> and <c>[27]</c>
/// (HF's <c>hidden_states[k]</c> is the output after k layers, before the final norm), stacks them and
/// reshapes to <c>[512, 3 x hidden]</c>, so the first channels are layer 9.</para>
/// <para>The DiT consumes all 512 positions, including the padding positions, so this encoder returns all
/// of them. With right padding and causal attention, real-token rows do not depend on the padding, and
/// the tests check that.</para>
/// <para>The weights and the word table are read where the files are mapped, so a prompt takes no memory for them, and a picture's
/// prompt stops at the last layer the DiT is given.</para>
/// <para>Golden status: there is no Python reference on this machine, so no golden is recorded for these
/// embeddings. They are checked by structural tests here and by the end-to-end image in plan item 3.3.</para>
/// </remarks>
public sealed class Flux2KleinTextEncoder : IDisposable
{
    public const int MaxSequenceLength = 512;
    public int Hidden { get; }
    public int Layers { get; }
    public int Vocab { get; }
    public int QueryHeads { get; }
    public int KvHeads { get; }
    public int HeadDim { get; }
    public int Intermediate { get; }
    public int OutDim => TapHiddenStates.Length * Hidden;

    /// <summary>diffusers <c>hidden_states[k]</c> indices: the output after k layers.</summary>
    public static readonly int[] TapHiddenStates = [9, 18, 27];

    private const float Eps = 1e-6f;
    private const float RopeTheta = 1_000_000f;
    private const int PadTokenId = 151643;   // <|endoftext|>
    private const int ImEndTokenId = 151645; // <|im_end|>
    private const string WordTable = "model.embed_tokens.weight";
    private const string OutputTable = "lm_head.weight";

    // The class uses the safetensors names; this is what a GGUF calls the same tensors.
    private static readonly (string Name, string Gguf)[] LayerNames =
    [
        ("input_layernorm", "attn_norm"), ("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"),
        ("self_attn.o_proj", "attn_output"), ("self_attn.q_norm", "attn_q_norm"), ("self_attn.k_norm", "attn_k_norm"),
        ("post_attention_layernorm", "ffn_norm"), ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down"),
    ];

    private readonly IWeightLoader _file;
    private readonly IWeightLoader _weights;
    private readonly QuantizedWeightCache _products;
    private readonly GgufTokenizer _tokenizer;
    private readonly float[] _invFreq;

    /// <param name="textEncoder">The <c>text_encoder/</c> folder, or a Qwen3 GGUF, which brings its own tokenizer.</param>
    /// <param name="tokenizerDir">The <c>tokenizer/</c> folder; not used with a GGUF.</param>
    public Flux2KleinTextEncoder(string textEncoder, string tokenizerDir)
    {
        if (textEncoder.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            var model = GgufModel.Open(textEncoder);
            _file = new GgufWeightLoader(model);
            _weights = WithSafetensorsNames(_file);
            _tokenizer = GgufTokenizer.FromGgufModel(model);
        }
        else
        {
            _file = _weights = SafetensorsLoader.OpenDirectory(textEncoder);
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
        }
        _products = new QuantizedWeightCache(_weights, budgetBytes: 0);

        Hidden = _weights.ReadF32("model.layers.0.input_layernorm.weight").Length;
        HeadDim = _weights.ReadF32("model.layers.0.self_attn.q_norm.weight").Length;
        QueryHeads = RowsOf("model.layers.0.self_attn.q_proj.weight") / HeadDim;
        KvHeads = RowsOf("model.layers.0.self_attn.k_proj.weight") / HeadDim;
        Intermediate = RowsOf("model.layers.0.mlp.up_proj.weight");
        Vocab = RowsOf(WordTable);
        while (_weights.Contains($"model.layers.{Layers}.input_layernorm.weight")) Layers++;

        _invFreq = new float[HeadDim / 2];
        for (int i = 0; i < _invFreq.Length; i++)
            _invFreq[i] = MathF.Pow(RopeTheta, -2f * i / HeadDim);
    }

    private static PrefixWeightLoader WithSafetensorsNames(IWeightLoader gguf)
    {
        var named = new PrefixWeightLoader(gguf, "");
        named.AddAlias(WordTable, "token_embd.weight");
        named.AddAlias(OutputTable, "output.weight");
        named.AddAlias("model.norm.weight", "output_norm.weight");
        for (int layer = 0; gguf.Contains($"blk.{layer}.attn_norm.weight"); layer++)
            foreach (var (name, ggufName) in LayerNames)
                named.AddAlias($"model.layers.{layer}.{name}.weight", $"blk.{layer}.{ggufName}.weight");
        return named;
    }

    private int RowsOf(string matrix) =>
        _weights is SafetensorsLoader file ? (int)file.GetShape(matrix)[0]
        : _weights.TryGetRaw(matrix, out _, out _, out _, out int rows, out _) ? rows
        : throw new KeyNotFoundException($"{matrix} not found");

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
    /// Returns the text context, row-major <c>[maxLength, 3 x hidden]</c>: row t is
    /// <c>[layer 9 (t) | layer 18 (t) | layer 27 (t)]</c>. Positions past the prompt are padding and are
    /// included, as the DiT expects.
    /// </summary>
    public float[] Encode(string prompt, int maxLength = MaxSequenceLength)
    {
        int[] ids = Tokenize(prompt, maxLength);
        float[][] taps = RunLayers(ids, maxLength, TapHiddenStates[^1], out _);
        var result = new float[maxLength * OutDim];
        for (int t = 0; t < maxLength; t++)
            for (int ti = 0; ti < TapHiddenStates.Length; ti++)
                Array.Copy(taps[ti], t * Hidden, result, t * OutDim + ti * Hidden, Hidden);
        _weights.ReleasePages();   // gigabytes that nothing reads while the picture is drawn
        return result;
    }

    /// <summary>
    /// Diagnostic: the <paramref name="k"/> most likely next tokens after the rendered prompt, from the final RMSNorm and
    /// the output table (the 4B's is its word table) at the last real position. A correct causal LM continues the prompt plausibly, so this checks
    /// the forward pass without any reference implementation.
    /// </summary>
    public (int Id, string Text, float Logit)[] PredictNextTokens(string prompt, int k)
    {
        int[] ids = Tokenize(prompt);
        RunLayers(ids, MaxSequenceLength, Layers, out float[] last);
        RowKernels.RmsNormRows(last, last, 1, Hidden, _weights.ReadF32("model.norm.weight"), Eps);
        var logits = new float[Vocab];
        var word = new float[Hidden];
        string table = _weights.Contains(OutputTable) ? OutputTable : WordTable;
        for (int v = 0; v < Vocab; v++)
        {
            ReadRow(table, v, word);
            logits[v] = TensorPrimitives.Dot<float>(last, word);
        }
        return Enumerable.Range(0, Vocab)
            .OrderByDescending(v => logits[v])
            .Take(k)
            .Select(v => (v, _tokenizer.Decode(new[] { v }), logits[v]))
            .ToArray();
    }

    /// <summary>Decodes one token id to its text (diagnostics).</summary>
    public string Decode(int tokenId) => _tokenizer.Decode(new[] { tokenId });

    /// <summary>One token's row of the word or output table, read from the mapped file.</summary>
    private unsafe void ReadRow(string table, int token, Span<float> row)
    {
        if ((uint)token >= (uint)Vocab) throw new ArgumentOutOfRangeException(nameof(token), token, "not in the word table");
        byte* data;
        long bytes;
        DType dtype;
        if (_weights is SafetensorsLoader file)
        {
            if (!file.TryGetMappedPointer(table, out data, out bytes, out string type)) throw new KeyNotFoundException($"{table} not found");
            dtype = type switch
            {
                "BF16" => DType.BFloat16,
                "F16" => DType.Float16,
                "F32" => DType.Float32,
                _ => throw new NotSupportedException($"{table} is {type}"),
            };
        }
        else
        {
            if (!_weights.TryGetRaw(table, out nint raw, out bytes, out dtype, out _, out _)) throw new KeyNotFoundException($"{table} not found");
            data = (byte*)raw;
        }
        int rowBytes = (int)(bytes / Vocab);
        Dequantize.ToFloat32(new ReadOnlySpan<byte>(data + (long)token * rowBytes, rowBytes), row, dtype, Hidden);
    }

    /// <summary>Runs the first <paramref name="layers"/> layers. Returns the tapped layer outputs (before the final norm) and the last
    /// layer's row at the last real position.</summary>
    private float[][] RunLayers(int[] ids, int len, int layers, out float[] lastRow)
    {
        var x = new float[len * Hidden];
        for (int t = 0; t < len; t++) ReadRow(WordTable, t < ids.Length ? ids[t] : PadTokenId, x.AsSpan(t * Hidden, Hidden));

        int half = HeadDim / 2;
        float[] cos = new float[len * half], sin = new float[len * half];
        for (int t = 0; t < len; t++)
            for (int i = 0; i < half; i++)
                (sin[t * half + i], cos[t * half + i]) = MathF.SinCos(t * _invFreq[i]);

        var taps = new float[TapHiddenStates.Length][];
        for (int layer = 0; layer < layers; layer++)
        {
            DecoderLayer(x, layer, len, ids.Length, cos, sin);
            // x is updated in place, so a tap must be a copy.
            for (int ti = 0; ti < TapHiddenStates.Length; ti++)
                if (TapHiddenStates[ti] == layer + 1) taps[ti] = (float[])x.Clone();
        }
        lastRow = x.AsSpan((ids.Length - 1) * Hidden, Hidden).ToArray();
        return taps;
    }

    private void DecoderLayer(float[] x, int layer, int len, int realCount, float[] cos, float[] sin)
    {
        string p = $"model.layers.{layer}.";
        int qDim = QueryHeads * HeadDim;
        int kvDim = KvHeads * HeadDim;

        // Self-attention block.
        var h = new float[x.Length];
        Norm(x, h, len, Hidden, p + "input_layernorm.weight");
        var q = Linear(h, len, Hidden, p + "self_attn.q_proj.weight", qDim);
        var k = Linear(h, len, Hidden, p + "self_attn.k_proj.weight", kvDim);
        var v = Linear(h, len, Hidden, p + "self_attn.v_proj.weight", kvDim);
        Norm(q, q, len * QueryHeads, HeadDim, p + "self_attn.q_norm.weight");
        Norm(k, k, len * KvHeads, HeadDim, p + "self_attn.k_norm.weight");
        ApplyRope(q, len, QueryHeads, cos, sin);
        ApplyRope(k, len, KvHeads, cos, sin);
        // A query sees the keys up to its own position that are inside the prompt: the causal mask and the padding mask.
        var attn = new float[len * qDim];
        PackedAttention.Run(q, k, v, attn, len, len, QueryHeads, HeadDim, KvHeads, parallel: DiffusionParallel.Options(),
            range: t => (0, Math.Min(t + 1, realCount)));
        TensorPrimitives.Add(x, Linear(attn, len, qDim, p + "self_attn.o_proj.weight", Hidden), x);

        // SwiGLU MLP block.
        Norm(x, h, len, Hidden, p + "post_attention_layernorm.weight");
        var gate = Linear(h, len, Hidden, p + "mlp.gate_proj.weight", Intermediate);
        var up = Linear(h, len, Hidden, p + "mlp.up_proj.weight", Intermediate);
        DiffusionOps.SiluInPlace(gate);
        TensorPrimitives.Multiply(gate, up, gate);
        TensorPrimitives.Add(x, Linear(gate, len, Intermediate, p + "mlp.down_proj.weight", Hidden), x);
    }

    private void Norm(float[] x, float[] y, int rows, int dim, string weight) => RowKernels.RmsNormRows(x, y, rows, dim, _weights.ReadF32(weight), Eps);

    private float[] Linear(float[] x, int rows, int inDim, string weight, int outDim)
    {
        var y = new float[rows * outDim];
        // FP32 activations with a GGUF's packed weights too: this is what the picture is drawn from.
        _products.Linear(weight, x, default, y, rows, inDim, outDim, allowQ8: false);
        return y;
    }

    /// <summary>Rotate-half RoPE (the Qwen3 layout): for each head, pairs (i, i + half) turn by t * theta^(-2i/headDim).</summary>
    private void ApplyRope(float[] x, int len, int heads, float[] cos, float[] sin)
    {
        int headDim = HeadDim, half = headDim / 2;
        DiffusionParallel.For(0, len, t =>
        {
            ReadOnlySpan<float> c = cos.AsSpan(t * half, half), s = sin.AsSpan(t * half, half);
            Span<float> was = stackalloc float[half];
            for (int hd = 0; hd < heads; hd++)
            {
                var a = x.AsSpan((t * heads + hd) * headDim, half);
                var b = x.AsSpan((t * heads + hd) * headDim + half, half);
                a.CopyTo(was);
                for (int i = 0; i < half; i++)
                {
                    a[i] = was[i] * c[i] - b[i] * s[i];
                    b[i] = b[i] * c[i] + was[i] * s[i];
                }
            }
        });
    }

    public void Dispose()
    {
        _products.Dispose();
        _file.Dispose();
    }
}
