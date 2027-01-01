using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.TextEncoders;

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
/// the tests check that. The layers themselves are <see cref="Qwen3HiddenStates"/>, which FLUX.3 also uses.</para>
/// <para>The weights and the word table are read where the files are mapped, so a prompt takes no memory for them, and a picture's
/// prompt stops at the last layer the DiT is given.</para>
/// <para>Golden status: there is no Python reference on this machine, so no golden is recorded for these
/// embeddings. They are checked by structural tests here and by the end-to-end image in plan item 3.3.</para>
/// </remarks>
public sealed class Flux2KleinTextEncoder : IDisposable
{
    public const int MaxSequenceLength = 512;
    public int Hidden => _layers.Hidden;
    public int Layers => _layers.Layers;
    public int Vocab => _layers.Vocab;
    public int QueryHeads => _layers.QueryHeads;
    public int KvHeads => _layers.KvHeads;
    public int HeadDim => _layers.HeadDim;
    public int Intermediate => _layers.Intermediate;
    public int OutDim => TapHiddenStates.Length * Hidden;

    /// <summary>diffusers <c>hidden_states[k]</c> indices: the output after k layers.</summary>
    public static readonly int[] TapHiddenStates = [9, 18, 27];

    /// <summary>Whether the prompt's way to <see cref="TapHiddenStates"/> passes this tensor of a safetensors file; the layers after the last of them and the output table are not read.</summary>
    internal static bool IsUsed(string tensor) =>
        tensor != OutputTable && !(tensor.StartsWith("model.layers.", StringComparison.Ordinal) && int.Parse(tensor.Split('.')[2]) >= TapHiddenStates[^1]);

    private const float RopeTheta = 1_000_000f;
    private const int PadTokenId = 151643;   // <|endoftext|>
    private const int ImEndTokenId = 151645; // <|im_end|>
    private const string WordTable = "model.embed_tokens.weight";
    private const string OutputTable = "lm_head.weight";

    private readonly IWeightLoader _file;
    private readonly Qwen3HiddenStates _layers;
    private readonly GgufTokenizer _tokenizer;

    /// <param name="textEncoder">The <c>text_encoder/</c> folder, or a Qwen3 GGUF, which brings its own tokenizer.</param>
    /// <param name="tokenizerDir">The <c>tokenizer/</c> folder; not used with a GGUF.</param>
    /// <param name="device">Takes the filling rows, where that pays.</param>
    public Flux2KleinTextEncoder(string textEncoder, string tokenizerDir, IComputeBackend? device = null)
    {
        if (textEncoder.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            var model = GgufModel.Open(textEncoder);
            _file = new GgufWeightLoader(model);
            _tokenizer = GgufTokenizer.FromGgufModel(model);
        }
        else
        {
            _file = SafetensorsLoader.OpenDirectory(textEncoder);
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
        _layers = new Qwen3HiddenStates(_file, RopeTheta) { Device = device };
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
    /// Returns the text context, row-major <c>[maxLength, 3 x hidden]</c>: row t is
    /// <c>[layer 9 (t) | layer 18 (t) | layer 27 (t)]</c>. Positions past the prompt are padding and are
    /// included, as the DiT expects.
    /// </summary>
    public float[] Encode(string prompt, int maxLength = MaxSequenceLength)
    {
        int[] ids = Tokenize(prompt, maxLength);
        float[][] taps = _layers.Run(ids, maxLength - ids.Length, PadTokenId, padPosition: null, TapHiddenStates, out _);
        var result = new float[maxLength * OutDim];
        for (int t = 0; t < maxLength; t++)
            for (int ti = 0; ti < TapHiddenStates.Length; ti++)
                Array.Copy(taps[ti], t * Hidden, result, t * OutDim + ti * Hidden, Hidden);
        _file.ReleasePages();   // gigabytes that nothing reads while the picture is drawn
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
        _layers.Run(ids, MaxSequenceLength - ids.Length, PadTokenId, padPosition: null, [Layers], out float[] last);
        _layers.ApplyFinalNorm(last);
        var logits = new float[Vocab];
        var word = new float[Hidden];
        string table = _layers.Contains(OutputTable) ? OutputTable : WordTable;
        for (int v = 0; v < Vocab; v++)
        {
            _layers.ReadRow(table, v, word);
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

    public void Dispose()
    {
        _layers.Dispose();
        _file.Dispose();
    }
}
