using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Diffusion.TextEncoders;

/// <summary>
/// The decoder layers of a Qwen3 text model, run on the processor over FP32 activations, returning the hidden states after chosen layers.
/// Diffusion models read these as their text context: FLUX.2 Klein takes layers 9, 18 and 27 of its Qwen3 4B, FLUX.3 takes layers 4 to 32 of Qwen3-VL 4B.
/// Rotate-half RoPE; each real token attends to the real tokens before it; a filling row attends to the real tokens only.
/// <see cref="RunRows"/> runs the layers over rows that are not tokens, after rows whose keys and values are kept: YuE2's sound model.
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
    private readonly string _prefix;
    // Queries, keys and values from one matrix, and the MLP's gate and up from another.
    private readonly bool _merged;

    /// <summary>Helps with the filling rows of <see cref="Run"/> where that pays, in the same precision.</summary>
    internal IComputeBackend? Device { get; init; }

    public int Hidden { get; }
    public int Layers { get; }
    public int Vocab { get; }
    public int QueryHeads { get; }
    public int KvHeads { get; }
    public int HeadDim { get; }
    public int Intermediate { get; }

    /// <param name="weights">The model's tensors under their safetensors names, or a Qwen3 GGUF's, whose names are added here.</param>
    /// <param name="ropeTheta">The rotary base: 1e6 for FLUX.2's Qwen3 4B, 5e6 for FLUX.3's Qwen3-VL 4B.</param>
    /// <param name="prefix">What stands before "model.layers.0..." in the file.</param>
    public Qwen3HiddenStates(IWeightLoader weights, float ropeTheta, string prefix = "")
    {
        _weights = weights is GgufWeightLoader ? WithSafetensorsNames(weights) : weights;
        _prefix = prefix;

        Hidden = Read("model.layers.0.input_layernorm.weight").Length;
        HeadDim = Read("model.layers.0.self_attn.q_norm.weight").Length;
        _merged = Contains("model.layers.0.self_attn.qkv_proj.weight");
        if (_merged)
        {
            int down = RowsOf("model.layers.0.mlp.gate_up_proj.weight"), all = RowsOf("model.layers.0.self_attn.qkv_proj.weight");
            Intermediate = down / 2;
            QueryHeads = Hidden / HeadDim;
            KvHeads = (all / HeadDim - QueryHeads) / 2;
        }
        else
        {
            QueryHeads = RowsOf("model.layers.0.self_attn.q_proj.weight") / HeadDim;
            KvHeads = RowsOf("model.layers.0.self_attn.k_proj.weight") / HeadDim;
            Intermediate = RowsOf("model.layers.0.mlp.up_proj.weight");
        }
        Vocab = Contains(WordTable) ? RowsOf(WordTable) : 0;
        while (Contains($"model.layers.{Layers}.input_layernorm.weight")) Layers++;

        _invFreq = new float[HeadDim / 2];
        for (int i = 0; i < _invFreq.Length; i++)
            _invFreq[i] = MathF.Pow(ropeTheta, -2f * i / HeadDim);
        _products = new QuantizedWeightCache(_weights, prefix, budgetBytes: 0);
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
        _weights is SafetensorsLoader file ? (int)file.GetShape(_prefix + matrix)[0]
        : _weights.TryGetRaw(_prefix + matrix, out _, out _, out _, out int rows, out _) ? rows
        : throw new KeyNotFoundException($"{_prefix}{matrix} not found");

    private float[] Read(string name) => _weights.ReadF32(_prefix + name);

    /// <summary>Whether a tensor of this name is in the model (under the safetensors names).</summary>
    public bool Contains(string name) => _weights.Contains(_prefix + name);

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

        int real = ids.Length, last = after[^1];
        // A device takes the last filling rows, while the processor does the others and the words.
        var shape = _merged ? null : Shape;
        int onDevice = shape is null ? 0 : Qwen3FillingRows.RowsOn(Device, _weights, shape, padRows, last), len = real + padRows - onDevice;
        var x = new float[len * Hidden];
        for (int t = 0; t < len; t++) ReadRow(WordTable, t < real ? ids[t] : padToken, x.AsSpan(t * Hidden, Hidden));

        var (cos, sin) = Turns(len, t => t < real ? t : (padPosition ?? t));
        // A query sees the keys up to its own position that are inside the prompt: the causal mask and the padding mask.
        Func<int, (int, int)> sees = t => (0, Math.Min(t + 1, real));

        int[] taps = after.ToArray();
        var states = Array.ConvertAll(taps, _ => new float[(real + padRows) * Hidden]);
        if (onDevice == 0) Here(null, null);
        else Both(ids.Length);
        lastRow = x.AsSpan((real - 1) * Hidden, Hidden).ToArray();
        return states;

        void Here(Memory? kept, TaskCompletionSource[]? ready)
        {
            for (int layer = 0, next = 0; layer < last; layer++)
            {
                DecoderLayer(x, layer, len, cos, sin, sees, kept, seen: real);
                ready?[layer].SetResult();
                // x is updated in place, so a state must be a copy.
                if (taps[next] == layer + 1) x.CopyTo(states[next++], 0);
            }
        }

        void Both(int words)
        {
            var memory = NewMemory(words);
            var ready = Array.ConvertAll(new int[last], _ => new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
            var here = Task.Run(() =>
            {
                try { Here(memory, ready); }
                catch (Exception e) { foreach (var layer in ready) layer.TrySetException(e); throw; }
            });
            try
            {
                var filling = new float[onDevice * Hidden];
                for (int t = 0; t < onDevice; t++) ReadRow(WordTable, padToken, filling.AsSpan(t * Hidden, Hidden));
                var rope = shape!.Rope(onDevice, (row, angles) =>
                {
                    for (int i = 0; i < angles.Length; i++) angles[i] = (padPosition ?? len + row) * _invFreq[i];
                });
                Qwen3FillingRows.Run(Device!, _weights, shape, filling, rope, words, layer =>
                {
                    ready[layer].Task.GetAwaiter().GetResult();
                    return (memory.Keys[layer], memory.Values[layer]);
                }, taps, (tap, rows) => rows.CopyTo(states[tap], len * Hidden));
            }
            finally
            {
                ((IAsyncResult)here).AsyncWaitHandle.WaitOne();
            }
            here.GetAwaiter().GetResult();
        }
    }

    private GatedBlocks.GatedBlockShape Shape => new(_prefix + "model.layers", Layers, Hidden, QueryHeads, HeadDim, Intermediate, HeadDim / 2, Eps,
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "self_attn.o_proj", ["mlp.gate_proj", "mlp.up_proj"], "mlp.down_proj",
        "self_attn.q_norm.weight", "self_attn.k_norm.weight", QkvByHead: false, Bias: false) { KeyHeads = KvHeads };

    /// <summary>The keys and values that rows leave behind in every layer, for the rows after them.</summary>
    public sealed class Memory
    {
        internal readonly float[][] Keys, Values;

        /// <summary>The rows kept so far; the next row stands at this position.</summary>
        public int Length { get; internal set; }

        public int Capacity { get; }

        internal Memory(int layers, int capacity, int width)
        {
            Capacity = capacity;
            Keys = new float[layers][];
            Values = new float[layers][];
            for (int l = 0; l < layers; l++) (Keys[l], Values[l]) = (new float[capacity * width], new float[capacity * width]);
        }
    }

    /// <param name="rows">The most rows that may stand in it, those of <see cref="RunRows"/> that are not kept included.</param>
    public Memory NewMemory(int rows) => new(Layers, rows, KvHeads * HeadDim);

    /// <summary>All layers over rows that come after the kept ones; <paramref name="x"/> [rows, Hidden] is changed in place, without the final norm.</summary>
    /// <param name="causal">Each row sees the kept rows, itself and the rows before it; if not, it sees all of them.</param>
    /// <param name="keep">Whether these rows are kept for later ones.</param>
    public void RunRows(float[] x, int rows, Memory past, bool causal, bool keep)
    {
        int from = past.Length;
        if (from + rows > past.Capacity) throw new ArgumentException($"{rows} rows after {from}, with room for {past.Capacity}.", nameof(rows));
        var (cos, sin) = Turns(rows, t => from + t);
        Func<int, (int, int)>? sees = causal ? t => (0, from + t + 1) : null;
        for (int layer = 0; layer < Layers; layer++) DecoderLayer(x, layer, rows, cos, sin, sees, past, seen: rows);
        if (keep) past.Length += rows;
    }

    /// <summary>The rotation of each row, at its position.</summary>
    private (float[] Cos, float[] Sin) Turns(int rows, Func<int, int> position)
    {
        int half = HeadDim / 2;
        float[] cos = new float[rows * half], sin = new float[rows * half];
        for (int t = 0; t < rows; t++)
            for (int i = 0; i < half; i++)
                (sin[t * half + i], cos[t * half + i]) = MathF.SinCos(position(t) * _invFreq[i]);
        return (cos, sin);
    }

    /// <summary>Applies the model's final RMS norm to every row, in place.</summary>
    public void ApplyFinalNorm(float[] rows) => RowKernels.RmsNormRows(rows, rows, rows.Length / Hidden, Hidden, Read(FinalNorm), Eps);

    /// <summary>One row of a weight table (a token's embedding, or the output table), read from the mapped file.</summary>
    public void ReadRow(string table, int token, Span<float> row) => WeightRows.Read(_weights, _prefix + table, token, row);

    /// <param name="sees">The keys that a row sees, those of <paramref name="past"/> first; null for all.</param>
    /// <param name="seen">How many of the rows, from the first on, any row sees. The others need no keys and values.</param>
    private void DecoderLayer(float[] x, int layer, int len, float[] cos, float[] sin, Func<int, (int From, int To)>? sees, Memory? past, int seen)
    {
        string p = $"model.layers.{layer}.";
        int qDim = QueryHeads * HeadDim;
        int kvDim = KvHeads * HeadDim;

        // Self-attention block.
        var h = new float[x.Length];
        Norm(x, h, len, Hidden, p + "input_layernorm.weight");
        float[] q, k, v;
        if (_merged)
        {
            int width = qDim + 2 * kvDim;
            var all = Linear(h, len, Hidden, p + "self_attn.qkv_proj.weight", width);
            (q, k, v) = (Columns(all, len, width, 0, qDim), Columns(all, seen, width, qDim, kvDim), Columns(all, seen, width, qDim + kvDim, kvDim));
        }
        else
        {
            q = Linear(h, len, Hidden, p + "self_attn.q_proj.weight", qDim);
            k = Linear(h, seen, Hidden, p + "self_attn.k_proj.weight", kvDim);
            v = Linear(h, seen, Hidden, p + "self_attn.v_proj.weight", kvDim);
        }
        Norm(q, q, len * QueryHeads, HeadDim, p + "self_attn.q_norm.weight");
        Norm(k, k, seen * KvHeads, HeadDim, p + "self_attn.k_norm.weight");
        ApplyRope(q, len, QueryHeads, cos, sin);
        ApplyRope(k, seen, KvHeads, cos, sin);
        int keys = seen;
        if (past is not null)
        {
            k.CopyTo(past.Keys[layer], past.Length * kvDim);
            v.CopyTo(past.Values[layer], past.Length * kvDim);
            (k, v, keys) = (past.Keys[layer], past.Values[layer], past.Length + seen);
        }
        var attn = new float[len * qDim];
        PackedAttention.Run(q, k, v, attn, len, keys, QueryHeads, HeadDim, KvHeads, parallel: DiffusionParallel.Options(), range: sees);
        TensorPrimitives.Add(x, Linear(attn, len, qDim, p + "self_attn.o_proj.weight", Hidden), x);

        // SwiGLU MLP block.
        Norm(x, h, len, Hidden, p + "post_attention_layernorm.weight");
        float[] gate, up;
        if (_merged)
        {
            var both = Linear(h, len, Hidden, p + "mlp.gate_up_proj.weight", 2 * Intermediate);
            (gate, up) = (Columns(both, len, 2 * Intermediate, 0, Intermediate), Columns(both, len, 2 * Intermediate, Intermediate, Intermediate));
        }
        else
        {
            gate = Linear(h, len, Hidden, p + "mlp.gate_proj.weight", Intermediate);
            up = Linear(h, len, Hidden, p + "mlp.up_proj.weight", Intermediate);
        }
        DiffusionOps.SiluInPlace(gate);
        TensorPrimitives.Multiply(gate, up, gate);
        TensorPrimitives.Add(x, Linear(gate, len, Intermediate, p + "mlp.down_proj.weight", Hidden), x);
    }

    /// <summary>Some columns of [rows, width] as a matrix of their own.</summary>
    private static float[] Columns(float[] x, int rows, int width, int from, int count)
    {
        var part = new float[rows * count];
        for (int t = 0; t < rows; t++) x.AsSpan(t * width + from, count).CopyTo(part.AsSpan(t * count));
        return part;
    }

    private void Norm(float[] x, float[] y, int rows, int dim, string weight) => RowKernels.RmsNormRows(x, y, rows, dim, Read(weight), Eps);

    private float[] Linear(float[] x, int rows, int inDim, string weight, int outDim)
    {
        var y = new float[rows * outDim];
        // FP32 activations with a GGUF's packed weights too: this is what the picture is drawn from.
        _products.Linear(weight, x.AsSpan(0, rows * inDim), default, y, rows, inDim, outDim);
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
