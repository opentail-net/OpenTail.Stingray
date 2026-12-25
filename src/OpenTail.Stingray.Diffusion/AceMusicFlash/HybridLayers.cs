using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.AceMusicFlash;

/// <summary>
/// The layers of a small Qwen3.5: three that carry a running summary of the rows so far (a gated delta net), then one with attention, and so on.
/// ACE-Music V1 Flash has four sets of them: its language model, the readers of the description and of the lyrics, and the sound model.
/// Reference: ComfyUI comfy/text_encoders/qwen35.py.
/// </summary>
/// <remarks>The weights are read where the file is mapped. The loader is not owned here.</remarks>
internal sealed class HybridLayers : IDisposable
{
    public const float RopeTheta = 10_000_000f, Eps = 1e-6f;

    private const int Kernel = 4;

    private readonly IWeightLoader _weights;
    private readonly QuantizedWeightCache _products;
    private readonly Layer[] _layers;
    private readonly string _prefix;
    // The gated delta net's heads are half as wide as attention's, a quarter of whose numbers turn with the position.
    private readonly int _deltaHeads, _deltaWidth, _heads, _keyHeads, _headWidth, _turned;

    public int Hidden { get; }
    public int Inner { get; }
    public int Count => _layers.Length;

    /// <summary>All the queries of one row, in either kind of layer.</summary>
    public int QueryWidth => _heads * _headWidth;

    /// <summary>The small tensors of a layer, unpacked; its matrices stay in the file.</summary>
    private sealed record Layer(float[] Before, float[] Between, float[]? QueryNorm, float[]? KeyNorm, float[]? Taps, float[]? Decay, float[]? Step, float[]? Gain)
    {
        public bool Attends => QueryNorm is not null;
    }

    /// <param name="prefix">What stands before "layers.0..." in the file.</param>
    /// <param name="budget">Bytes for matrices unpacked to 32 bits, for models that many rows go through many times.</param>
    public HybridLayers(IWeightLoader weights, string prefix, long budget = 0)
    {
        (_weights, _prefix) = (weights, prefix);
        _products = new QuantizedWeightCache(weights, prefix, budget);
        List<Layer> layers = [];
        for (int l = 0; weights.Contains($"{prefix}layers.{l}.input_layernorm.weight"); l++)
        {
            string p = $"layers.{l}.", delta = p + "linear_attn.", attention = p + "self_attn.";
            layers.Add(weights.Contains(prefix + attention + "q_norm.weight")
                ? new Layer(Norm(p + "input_layernorm.weight"), Norm(p + "post_attention_layernorm.weight"), Norm(attention + "q_norm.weight"), Norm(attention + "k_norm.weight"), null, null, null, null)
                : new Layer(Norm(p + "input_layernorm.weight"), Norm(p + "post_attention_layernorm.weight"), null, null, Taps(delta + "conv1d.weight"),
                    Array.ConvertAll(Read(delta + "A_log"), a => -MathF.Exp(a)), Read(delta + "dt_bias"), Read(delta + "norm.weight")));
        }
        _layers = [.. layers];
        int recurrent = Array.FindIndex(_layers, l => !l.Attends), attending = Array.FindIndex(_layers, l => l.Attends);
        if (recurrent < 0 || attending < 0) throw new InvalidDataException($"{prefix}layers: not the layers of a small Qwen3.5.");
        Hidden = _layers[0].Before.Length;
        Inner = Rows($"layers.0.mlp.up_proj.weight");
        (_deltaHeads, _deltaWidth) = (_layers[recurrent].Decay!.Length, _layers[recurrent].Gain!.Length);
        _headWidth = _layers[attending].QueryNorm!.Length;
        _heads = Rows($"layers.{attending}.self_attn.q_proj.weight") / 2 / _headWidth;
        _keyHeads = Rows($"layers.{attending}.self_attn.k_proj.weight") / _headWidth;
        _turned = _headWidth / 4;
        if (Rows($"layers.{recurrent}.linear_attn.in_proj_qkv.weight") != 3 * _deltaHeads * _deltaWidth || _deltaHeads * _deltaWidth != QueryWidth)
            throw new InvalidDataException($"{prefix}layers: keys and values of different numbers are not supported.");
    }

    private float[] Read(string name) => _weights.ReadF32(_prefix + name);

    /// <summary>These norms are stored as what they add to one.</summary>
    public float[] Norm(string name) => Array.ConvertAll(Read(name), w => 1 + w);

    private int Rows(string matrix) => _weights.TryGetRaw(_prefix + matrix, out _, out _, out _, out int rows, out _) ? rows : throw new InvalidDataException($"{_prefix}{matrix} is not in the file.");

    /// <summary>The convolution's weights [channels, Kernel], oldest row first, as [Kernel, channels].</summary>
    private float[] Taps(string name)
    {
        var taps = Read(name);
        return DiffusionOps.Transpose(taps, taps.Length / Kernel, Kernel);
    }

    public bool Attends(int layer) => _layers[layer].Attends;

    /// <summary>What a layer keeps of the rows it has seen: keys and values, or the summary and the last rows of the convolution.</summary>
    public sealed class Memory
    {
        internal float[] Keys = [], Values = [], Summary = [], Recent = [];
    }

    public Memory NewMemory(int layer) => Attends(layer) ? new Memory()
        : new Memory { Summary = new float[_deltaHeads * _deltaWidth * _deltaWidth], Recent = new float[(Kernel - 1) * 3 * QueryWidth] };

    /// <summary>Something that is added to a layer's output before its MLP, made from the layer's queries [rows, <see cref="QueryWidth"/>].</summary>
    public delegate void FromQueries(ReadOnlySpan<float> queries, int heads, Span<float> output);

    /// <summary>One layer over rows [rows, Hidden], in place.</summary>
    /// <param name="from">The position of the first row.</param>
    /// <param name="memory">Of this layer and the rows before; null when these are all.</param>
    /// <param name="causal">Whether attention looks back only. The summary always does.</param>
    /// <param name="backwards">The summary goes from the last row to the first.</param>
    public void Run(int layer, float[] x, int rows, int from = 0, Memory? memory = null, bool causal = true, bool backwards = false, FromQueries? also = null)
    {
        var l = _layers[layer];
        var h = new float[rows * Hidden];
        RowKernels.RmsNormRows(x, h, rows, Hidden, l.Before, Eps);
        var y = l.Attends ? Attention(layer, h, rows, from, memory, causal, also) : Summarise(layer, h, rows, memory, backwards, also);
        TensorPrimitives.Add(x.AsSpan(0, y.Length), y, x);

        RowKernels.RmsNormRows(x, h, rows, Hidden, l.Between, Eps);
        string p = $"layers.{layer}.mlp.";
        float[] gate = Product(p + "gate_proj.weight", h, rows, Hidden, Inner), up = Product(p + "up_proj.weight", h, rows, Hidden, Inner);
        DiffusionOps.SiluInPlace(gate);
        TensorPrimitives.Multiply(gate, up, gate);
        TensorPrimitives.Add(x.AsSpan(0, rows * Hidden), Product(p + "down_proj.weight", gate, rows, Inner, Hidden), x);
    }

    private float[] Product(string weight, float[] x, int rows, int width, int made) => _products.Linear(weight, x, default, rows, width, made, allowQ8: false);

    private float[] Attention(int layer, float[] h, int rows, int from, Memory? memory, bool causal, FromQueries? also)
    {
        var l = _layers[layer];
        string p = $"layers.{layer}.self_attn.";
        int width = QueryWidth, keyWidth = _keyHeads * _headWidth;

        // Each head's query is followed by its gate.
        var both = Product(p + "q_proj.weight", h, rows, Hidden, 2 * width);
        float[] q = new float[rows * width], gate = new float[rows * width];
        for (int i = 0; i < rows * _heads; i++)
        {
            both.AsSpan(2 * i * _headWidth, _headWidth).CopyTo(q.AsSpan(i * _headWidth));
            both.AsSpan((2 * i + 1) * _headWidth, _headWidth).CopyTo(gate.AsSpan(i * _headWidth));
        }
        float[] k = Product(p + "k_proj.weight", h, rows, Hidden, keyWidth), v = Product(p + "v_proj.weight", h, rows, Hidden, keyWidth);
        RowKernels.RmsNormRows(q, q, rows * _heads, _headWidth, l.QueryNorm!, Eps);
        RowKernels.RmsNormRows(k, k, rows * _keyHeads, _headWidth, l.KeyNorm!, Eps);
        Turn(q, rows, _heads, from);
        Turn(k, rows, _keyHeads, from);
        if (memory is not null)
        {
            if (memory.Keys.Length < (from + rows) * keyWidth)
            {
                int room = Math.Max(from + rows, 2 * from) * keyWidth;
                Array.Resize(ref memory.Keys, room);
                Array.Resize(ref memory.Values, room);
            }
            k.CopyTo(memory.Keys, from * keyWidth);
            v.CopyTo(memory.Values, from * keyWidth);
            (k, v) = (memory.Keys, memory.Values);
        }
        int before = memory is null ? 0 : from;
        var seen = new float[rows * width];
        PackedAttention.Run(q, k, v, seen, rows, before + rows, _heads, _headWidth, _keyHeads, parallel: DiffusionParallel.Options(),
            range: causal && rows > 1 ? t => (0, before + t + 1) : null);
        TensorPrimitives.Sigmoid(gate, gate);
        TensorPrimitives.Multiply(seen, gate, seen);
        var y = Product(p + "o_proj.weight", seen, rows, width, Hidden);
        also?.Invoke(q, _heads, y);
        return y;
    }

    /// <summary>Turns the first quarter of each head by its row's position, pairs (i, i + half) of that quarter.</summary>
    private void Turn(float[] x, int rows, int heads, int from)
    {
        int half = _turned / 2;
        for (int t = 0; t < rows; t++)
            for (int i = 0; i < half; i++)
            {
                var (sin, cos) = MathF.SinCos((from + t) * MathF.Pow(RopeTheta, -2f * i / _turned));
                for (int head = 0; head < heads; head++)
                {
                    int at = (t * heads + head) * _headWidth + i;
                    (float a, float b) = (x[at], x[at + half]);
                    (x[at], x[at + half]) = (a * cos - b * sin, b * cos + a * sin);
                }
            }
    }

    private float[] Summarise(int layer, float[] h, int rows, Memory? memory, bool backwards, FromQueries? also)
    {
        if (backwards) h = Reversed(h, rows, Hidden);
        var l = _layers[layer];
        string p = $"layers.{layer}.linear_attn.";
        int width = QueryWidth, all = 3 * width;
        var given = Product(p + "in_proj_qkv.weight", h, rows, Hidden, all);
        var mixed = new float[rows * all];
        GdnKernels.CausalDepthwiseConv1dPrefill(given, memory?.Recent ?? new float[(Kernel - 1) * all], l.Taps, mixed, rows, all, Kernel);

        float[] q = new float[rows * width], k = new float[rows * width], v = new float[rows * width];
        DiffusionParallel.For(0, rows, t =>
        {
            var row = mixed.AsSpan(t * all, all);
            GdnKernels.SiLu(row, row);
            row[..width].CopyTo(q.AsSpan(t * width));
            row.Slice(width, width).CopyTo(k.AsSpan(t * width));
            row[(2 * width)..].CopyTo(v.AsSpan(t * width));
        });
        var asked = also is null ? null : (float[])q.Clone();
        DiffusionParallel.For(0, rows, t =>
        {
            GdnKernels.L2NormPerHead(q.AsSpan(t * width, width), _deltaHeads, _deltaWidth);
            GdnKernels.L2NormPerHead(k.AsSpan(t * width, width), _deltaHeads, _deltaWidth);
        });
        float[] fade = Product(p + "in_proj_a.weight", h, rows, Hidden, _deltaHeads), learn = Product(p + "in_proj_b.weight", h, rows, Hidden, _deltaHeads), gate = Product(p + "in_proj_z.weight", h, rows, Hidden, width);
        var seen = new float[rows * width];
        GdnKernels.GdnRecurrenceChunkedPrefill(rows, q, k, v, fade, learn, l.Decay, l.Step, l.Gain, gate, memory?.Summary ?? new float[_deltaHeads * _deltaWidth * _deltaWidth],
            seen, _deltaHeads, _deltaWidth, Eps);
        var y = Product(p + "out_proj.weight", seen, rows, width, Hidden);
        if (backwards) y = Reversed(y, rows, Hidden);
        if (asked is not null) also!(backwards ? Reversed(asked, rows, width) : asked, _deltaHeads, y);
        return y;
    }

    private static float[] Reversed(float[] x, int rows, int width)
    {
        var turned = new float[rows * width];
        for (int t = 0; t < rows; t++) x.AsSpan(t * width, width).CopyTo(turned.AsSpan((rows - 1 - t) * width));
        return turned;
    }

    public void Dispose() => _products.Dispose();
}
