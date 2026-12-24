using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Diffusion.TextEncoders;

/// <summary>
/// The decoder layers of a Qwen3 text model, run on the processor over FP32 activations, returning the hidden states after chosen layers.
/// Diffusion models read these as their text context: FLUX.2 Klein takes layers 9, 18 and 27 of its Qwen3 4B, FLUX.3 takes layers 4 to 32 of Qwen3-VL 4B.
/// Rotate-half RoPE; each real token attends to the real tokens before it; a filling row attends to the real tokens only.
/// </summary>
/// <remarks>The weights are read where the file is mapped, so a prompt takes no memory for them. The loader is not owned here: the caller disposes it.</remarks>
public sealed class Qwen3HiddenStates : IDisposable
{
    public const float Eps = 1e-6f;

    private const string WordTable = "model.embed_tokens.weight";
    private const string FinalNorm = "model.norm.weight";

    // The class uses the safetensors names; this is what a GGUF calls the same tensors.
    private static readonly (string Name, string Gguf)[] LayerNames =
    [
        ("input_layernorm", "attn_norm"), ("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"),
        ("self_attn.o_proj", "attn_output"), ("self_attn.q_norm", "attn_q_norm"), ("self_attn.k_norm", "attn_k_norm"),
        ("post_attention_layernorm", "ffn_norm"), ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down"),
    ];

    private readonly IWeightLoader _weights;
    private readonly QuantizedWeightCache _products;
    private readonly float[] _invFreq;

    public int Hidden { get; }
    public int Layers { get; }
    public int Vocab { get; }
    public int QueryHeads { get; }
    public int KvHeads { get; }
    public int HeadDim { get; }
    public int Intermediate { get; }

    /// <param name="weights">The model's tensors under their safetensors names, or a Qwen3 GGUF's, whose names are added here.</param>
    /// <param name="ropeTheta">The rotary base: 1e6 for FLUX.2's Qwen3 4B, 5e6 for FLUX.3's Qwen3-VL 4B.</param>
    public Qwen3HiddenStates(IWeightLoader weights, float ropeTheta)
    {
        _weights = weights is GgufWeightLoader ? WithSafetensorsNames(weights) : weights;

        Hidden = _weights.ReadF32("model.layers.0.input_layernorm.weight").Length;
        HeadDim = _weights.ReadF32("model.layers.0.self_attn.q_norm.weight").Length;
        QueryHeads = RowsOf("model.layers.0.self_attn.q_proj.weight") / HeadDim;
        KvHeads = RowsOf("model.layers.0.self_attn.k_proj.weight") / HeadDim;
        Intermediate = RowsOf("model.layers.0.mlp.up_proj.weight");
        Vocab = RowsOf(WordTable);
        while (_weights.Contains($"model.layers.{Layers}.input_layernorm.weight")) Layers++;

        _invFreq = new float[HeadDim / 2];
        for (int i = 0; i < _invFreq.Length; i++)
            _invFreq[i] = MathF.Pow(ropeTheta, -2f * i / HeadDim);
        _products = new QuantizedWeightCache(_weights, budgetBytes: 0);
    }

    private static PrefixWeightLoader WithSafetensorsNames(IWeightLoader gguf)
    {
        var named = new PrefixWeightLoader(gguf, "");
        named.AddAlias(WordTable, "token_embd.weight");
        named.AddAlias("lm_head.weight", "output.weight");
        named.AddAlias(FinalNorm, "output_norm.weight");
        for (int layer = 0; gguf.Contains($"blk.{layer}.attn_norm.weight"); layer++)
            foreach (var (name, ggufName) in LayerNames)
                named.AddAlias($"model.layers.{layer}.{name}.weight", $"blk.{layer}.{ggufName}.weight");
        return named;
    }

    private int RowsOf(string matrix) =>
        _weights is SafetensorsLoader file ? (int)file.GetShape(matrix)[0]
        : _weights.TryGetRaw(matrix, out _, out _, out _, out int rows, out _) ? rows
        : throw new KeyNotFoundException($"{matrix} not found");

    /// <summary>Whether a tensor of this name is in the model (under the safetensors names).</summary>
    public bool Contains(string name) => _weights.Contains(name);

    /// <summary>
    /// Runs the first <paramref name="after"/> layers over the real tokens and then the filling rows.
    /// </summary>
    /// <param name="ids">The real tokens. They stand at positions 0, 1, ...</param>
    /// <param name="padRows">How many filling rows follow them. Each is <paramref name="padToken"/>, and sees the real tokens but not itself or other filling rows.</param>
    /// <param name="padToken">The token id of each filling row.</param>
    /// <param name="padPosition">The rotary position of every filling row; null gives each row its own number.</param>
    /// <param name="after">The layer counts to return, ascending from 1 to <see cref="Layers"/>: 9 is the hidden state after nine layers.</param>
    /// <param name="lastRow">The last real token's row after the last layer in <paramref name="after"/>.</param>
    /// <returns>For each entry of <paramref name="after"/>, the hidden states [ids.Length + padRows, Hidden], before the final norm.</returns>
    public float[][] Run(ReadOnlySpan<int> ids, int padRows, int padToken, int? padPosition, ReadOnlySpan<int> after, out float[] lastRow)
    {
        if (ids.IsEmpty) throw new ArgumentException("There are no tokens.", nameof(ids));
        if (padRows < 0) throw new ArgumentOutOfRangeException(nameof(padRows), padRows, "Filling rows cannot be negative.");
        if (after.IsEmpty) throw new ArgumentException("No layer is asked for.", nameof(after));
        for (int i = 0; i < after.Length; i++)
            if (after[i] < 1 || after[i] > Layers || i > 0 && after[i] <= after[i - 1])
                throw new ArgumentException($"The layer counts must rise from 1 to {Layers}; got {after[i]} at place {i}.", nameof(after));

        int real = ids.Length, len = real + padRows, last = after[^1];
        var x = new float[len * Hidden];
        for (int t = 0; t < len; t++) ReadRow(WordTable, t < real ? ids[t] : padToken, x.AsSpan(t * Hidden, Hidden));

        int half = HeadDim / 2;
        float[] cos = new float[len * half], sin = new float[len * half];
        for (int t = 0; t < len; t++)
        {
            int position = t < real ? t : (padPosition ?? t);
            for (int i = 0; i < half; i++)
                (sin[t * half + i], cos[t * half + i]) = MathF.SinCos(position * _invFreq[i]);
        }

        var states = new float[after.Length][];
        int next = 0;
        for (int layer = 0; layer < last; layer++)
        {
            DecoderLayer(x, layer, len, real, cos, sin);
            // x is updated in place, so a state must be a copy.
            while (next < after.Length && after[next] == layer + 1)
                states[next++] = (float[])x.Clone();
        }
        lastRow = x.AsSpan((real - 1) * Hidden, Hidden).ToArray();
        return states;
    }

    /// <summary>Applies the model's final RMS norm to one row, in place.</summary>
    public void ApplyFinalNorm(float[] row) => RowKernels.RmsNormRows(row, row, 1, Hidden, _weights.ReadF32(FinalNorm), Eps);

    /// <summary>One row of a weight table (a token's embedding, or the output table), read from the mapped file.</summary>
    public unsafe void ReadRow(string table, int token, Span<float> row)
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

    public void Dispose() => _products.Dispose();
}
