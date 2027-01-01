namespace OpenTail.Stingray.Audio.Supertonic;

/// <summary>Characters to rows: ConvNeXt layers, then layers in which each row looks at all others and knows how far those within four rows are. The result is the sum of both parts.</summary>
internal sealed class SupertonicCharacters
{
    private const int Near = 4;

    private sealed record Layer(PackedLinearF32 Q, PackedLinearF32 K, PackedLinearF32 V, PackedLinearF32 Out, float[] NearKeys, float[] NearValues, (float[] Scale, float[] Bias) Norm1,
        PackedLinearF32 Up, PackedLinearF32 Down, (float[] Scale, float[] Bias) Norm2);

    private readonly ConvNextBlock[] _filters;
    private readonly Layer[] _layers;
    private readonly int _dim, _heads;

    public SupertonicCharacters(SupertonicWeights weights, string name, int dim, int heads, int layers, int[] dilations)
    {
        (_dim, _heads) = (dim, heads);
        _filters = weights.Blocks(name + ".convnext", dim, dilations);
        string attention = name + ".attn_encoder.";
        _layers = [.. Enumerable.Range(0, layers).Select(i =>
        {
            string look = $"{attention}attn_layers.{i}.", feed = $"{attention}ffn_layers.{i}.";
            int near = (2 * Near + 1) * dim / heads;
            return new Layer(weights.Linear(look + "conv_q", dim, dim), weights.Linear(look + "conv_k", dim, dim), weights.Linear(look + "conv_v", dim, dim), weights.Linear(look + "conv_o", dim, dim),
                weights.Values(look + "emb_rel_k", near), weights.Values(look + "emb_rel_v", near), weights.Norm($"{attention}norm_layers_1.{i}", dim), weights.Linear(feed + "conv_1", 4 * dim, dim),
                weights.Linear(feed + "conv_2", dim, 4 * dim), weights.Norm($"{attention}norm_layers_2.{i}", dim));
        })];
    }

    /// <summary>Changes <paramref name="x"/> [rows, dim] in place.</summary>
    public void Run(float[] x, int rows)
    {
        var room = new SupertonicWeights.Room(rows, _dim);
        foreach (var filter in _filters) filter.Apply(x, rows, room.Filtered, room.Wide, room.Result);
        float[] filtered = [.. x];
        foreach (var w in _layers)
        {
            float[] q = SupertonicWeights.Apply(w.Q, x, rows), k = SupertonicWeights.Apply(w.K, x, rows), v = SupertonicWeights.Apply(w.V, x, rows);
            VitsAttentionKernels.AttendKnowingDistance(q, k, v, room.Filtered, rows, _heads, _dim / _heads, Near, w.NearKeys, w.NearValues);
            w.Out.Forward(room.Filtered, room.Result, rows);
            TensorPrimitives.Add(x, room.Result, x);
            RowKernels.LayerNormRows(x, x, rows, _dim, w.Norm1.Scale, w.Norm1.Bias, SupertonicWeights.Eps);
            w.Up.Forward(x, room.Wide, rows);
            TensorPrimitives.Max(room.Wide, 0f, room.Wide);
            w.Down.Forward(room.Wide, room.Result, rows);
            TensorPrimitives.Add(x, room.Result, x);
            RowKernels.LayerNormRows(x, x, rows, _dim, w.Norm2.Scale, w.Norm2.Bias, SupertonicWeights.Eps);
        }
        TensorPrimitives.Add(x, filtered, x);
    }

    /// <summary>The rows of a table for <paramref name="ids"/>, after <paramref name="before"/> empty ones.</summary>
    public static float[] Embed(float[] table, int dim, int[] ids, int before = 0)
    {
        var rows = new float[(before + ids.Length) * dim];
        for (int i = 0; i < ids.Length; i++) table.AsSpan(ids[i] * dim, dim).CopyTo(rows.AsSpan((before + i) * dim));
        return rows;
    }
}

/// <summary>What is said and how this voice says it: 256 values for each character.</summary>
internal sealed class SupertonicTextEncoder
{
    public const int Dim = 256, Letters = 8322, StyleRows = 50;
    private const int StyleHeads = 2;

    private readonly float[] _letters;
    private readonly SupertonicCharacters _characters;
    private readonly SupertonicAttention _first, _second;
    private readonly float[] _styleKeys;
    private readonly (float[] Scale, float[] Bias) _norm;

    public SupertonicTextEncoder(SupertonicWeights weights)
    {
        const string Name = "text_encoder.tts.ttl.", Prompted = Name + "speech_prompted_text_encoder.";
        _letters = weights.Values(Name + "text_encoder.text_embedder.char_embedder.weight", Letters * Dim);
        _characters = new(weights, Name + "text_encoder", Dim, heads: 4, layers: 4, [1, 1, 2, 2, 4, 4]);
        _first = new(weights, Prompted + "attention1", Dim, Dim, Dim, StyleHeads);
        _second = new(weights, Prompted + "attention2", Dim, Dim, Dim, StyleHeads);
        _styleKeys = weights.Values(Name + "style_encoder.style_token_layer.style_key", StyleRows * Dim);
        _norm = weights.Norm(Prompted + "norm", Dim);
    }

    public float[] Run(int[] ids, float[] style)
    {
        float[] x = SupertonicCharacters.Embed(_letters, Dim, ids);
        _characters.Run(x, ids.Length);
        float[] y = _first.Ask(x, ids.Length, _first.OfVoice(_styleKeys, style, StyleRows), addTo: x);
        y = _second.Ask(y, ids.Length, _second.OfVoice(_styleKeys, style, StyleRows), addTo: x);
        RowKernels.LayerNormRows(y, y, ids.Length, Dim, _norm.Scale, _norm.Bias, SupertonicWeights.Eps);
        return y;
    }
}

/// <summary>How many seconds a text takes in this voice.</summary>
internal sealed class SupertonicDuration
{
    public const int StyleSize = 128;
    private const int Dim = 64;

    private readonly float[] _letters, _sentence;
    private readonly SupertonicCharacters _characters;
    private readonly PackedLinearF32 _pooled, _first, _second;
    private readonly float _slope;

    public SupertonicDuration(SupertonicWeights weights)
    {
        const string Name = "duration_predictor.tts.dp.", Encoder = Name + "sentence_encoder";
        _letters = weights.Values(Encoder + ".text_embedder.char_embedder.weight", SupertonicTextEncoder.Letters * Dim);
        _sentence = weights.Values(Encoder + ".sentence_token", Dim);
        _characters = new(weights, Encoder, Dim, heads: 2, layers: 2, [1, 1, 1, 1, 1, 1]);
        _pooled = weights.Linear(Encoder + ".proj_out.net", Dim, Dim, bias: false);
        _first = weights.Linear(Name + "predictor.layers.0", StyleSize, Dim + StyleSize);
        _second = weights.Linear(Name + "predictor.layers.1", 1, StyleSize);
        _slope = weights.Values(Name + "predictor.activation.weight", 1)[0];
    }

    public float Run(int[] ids, float[] style)
    {
        float[] x = SupertonicCharacters.Embed(_letters, Dim, ids, before: 1);
        _sentence.CopyTo(x, 0); // a row that stands for the whole text
        _characters.Run(x, ids.Length + 1);
        float[] h = SupertonicWeights.Apply(_first, [.. SupertonicWeights.Apply(_pooled, x[..Dim], 1), .. style], 1);
        for (int i = 0; i < h.Length; i++) if (h[i] < 0) h[i] *= _slope;
        return MathF.Exp(SupertonicWeights.Apply(_second, h, 1)[0]);
    }
}
