namespace OpenTail.Stingray.Audio.Supertonic;

/// <summary>
/// The flow network of Supertonic 3: turns noise into the 144 numbers of each fourteenth of a second in a few steps. Every step works out the change twice, with the text and the voice and
/// without them, and goes four times the first less three times the second. After audio.cpp's <c>supertonic/runtime.cpp</c>, checked against the makers' <c>vector_estimator.onnx</c>.
/// </summary>
internal sealed class SupertonicFlow
{
    public const int Latent = 144;
    private const int Dim = 512, TextDim = SupertonicTextEncoder.Dim, StyleRows = SupertonicTextEncoder.StyleRows, TimeDim = 64, Waves = 32;

    private sealed record Group(ConvNextBlock[] Wide, PackedLinearF32 Time, ConvNextBlock[] BeforeText, SupertonicAttention Text, (float[] Scale, float[] Bias) TextNorm, float[] WithoutText,
        ConvNextBlock[] BeforeStyle, SupertonicAttention Style, (float[] Scale, float[] Bias) StyleNorm, SupertonicAttention.Memory WithoutStyle);

    private readonly PackedLinearF32 _in, _out, _time1, _time2;
    private readonly Group[] _groups;
    private readonly ConvNextBlock[] _last;
    private readonly float[] _styleKeys, _turns;

    public SupertonicFlow(SupertonicWeights weights)
    {
        const string Name = "vector_estimator.vector_estimator.", Field = Name + "tts.ttl.vector_field.", Masker = Name + "tts.ttl.uncond_masker.";
        _in = weights.Linear(Field + "proj_in.net", Dim, Latent, bias: false);
        _out = weights.Linear(Field + "proj_out.net", Latent, Dim, bias: false);
        _time1 = weights.Linear(Field + "time_encoder.mlp.0.linear", 256, TimeDim);
        _time2 = weights.Linear(Field + "time_encoder.mlp.2.linear", TimeDim, 256);
        _styleKeys = weights.Values(Name + "Expand_output_0", StyleRows * TextDim);
        _turns = weights.Values(Field + "main_blocks.3.attn.theta", Waves);
        float[] noText = weights.Values(Masker + "text_special_token", TextDim), noStyleKeys = weights.Values(Masker + "style_key_special_token", StyleRows * TextDim),
            noStyle = weights.Values(Masker + "style_value_special_token", StyleRows * TextDim);
        _groups = [.. Enumerable.Range(0, 4).Select(g =>
        {
            string Part(int i) => $"{Field}main_blocks.{6 * g + i}";
            var text = new SupertonicAttention(weights, Part(3) + ".attn", Dim, TextDim, Dim, heads: 8);
            var style = new SupertonicAttention(weights, Part(5) + ".attention", Dim, TextDim, TextDim, heads: 2);
            return new Group(weights.Blocks(Part(0), Dim, [1, 2, 4, 8]), weights.Turned(Part(1) + ".linear", Dim, TimeDim), weights.Blocks(Part(2), Dim, [1]), text, weights.Norm(Part(3) + ".norm", Dim),
                text.AnswerOf(noText), weights.Blocks(Part(4), Dim, [1]), style, weights.Norm(Part(5) + ".norm", Dim), style.OfVoice(noStyleKeys, noStyle, StyleRows));
        })];
        _last = weights.Blocks(Field + "last_convnext", Dim, [1, 1, 1, 1]);
    }

    /// <summary>Changes <paramref name="latent"/> [rows, 144] from noise to sound in place. <paramref name="done"/> hears of each step.</summary>
    public void Run(float[] latent, float[] text, float[] style, int steps, Action<int>? done = null)
    {
        int rows = latent.Length / Latent, letters = text.Length / TextDim, both = 2 * rows;
        var places = new CodecTransformerKernels.Rope(rows, _turns, rows, interleaved: false);
        var textPlaces = new CodecTransformerKernels.Rope(letters, _turns, letters, interleaved: false);
        var texts = _groups.Select(g => g.Text.OfText(text, letters, textPlaces)).ToArray();
        var styles = _groups.Select(g => g.Style.OfVoice(_styleKeys, style, StyleRows)).ToArray();
        var room = new SupertonicWeights.Room(both, Dim);
        float[] x = new float[both * Dim], questions = new float[both * Dim], seen = new float[both * Dim], change = new float[both * Latent];

        void Filter(ConvNextBlock[] blocks)
        {
            foreach (var block in blocks) block.Apply(x, both, room.Filtered, room.Wide, room.Result, sequences: 2);
        }

        for (int step = 0; step < steps; step++)
        {
            float[] time = Time((float)step / steps);
            _in.Forward(latent, x, rows);
            x.AsSpan(0, rows * Dim).CopyTo(x.AsSpan(rows * Dim));
            for (int g = 0; g < _groups.Length; g++)
            {
                var group = _groups[g];
                Filter(group.Wide);
                AddRow(x, both, SupertonicWeights.Apply(group.Time, time, 1));
                Filter(group.BeforeText);

                group.Text.Question(x, questions, rows);
                group.Text.Turn(questions, rows, places);
                group.Text.Look(questions, 0, rows, texts[g], seen);
                group.Text.Answer(seen, room.Result, rows);
                TensorPrimitives.Add(x.AsSpan(0, rows * Dim), room.Result.AsSpan(0, rows * Dim), x.AsSpan(0, rows * Dim));
                AddRow(x.AsSpan(rows * Dim), rows, group.WithoutText);
                RowKernels.LayerNormRows(x, x, both, Dim, group.TextNorm.Scale, group.TextNorm.Bias, SupertonicWeights.Eps);
                Filter(group.BeforeStyle);

                group.Style.Question(x, questions, both);
                group.Style.Look(questions, 0, rows, styles[g], seen);
                group.Style.Look(questions, rows, rows, group.WithoutStyle, seen);
                group.Style.Answer(seen, room.Result, both);
                TensorPrimitives.Add(x, room.Result, x);
                RowKernels.LayerNormRows(x, x, both, Dim, group.StyleNorm.Scale, group.StyleNorm.Bias, SupertonicWeights.Eps);
            }
            Filter(_last);
            _out.Forward(x, change, both);
            int half = rows * Latent;
            for (int i = 0; i < half; i++) latent[i] += (4f * change[i] - 3f * change[half + i]) / steps;
            done?.Invoke(step + 1);
        }
    }

    /// <summary>How far the work is, as waves of 32 lengths and then 64 numbers.</summary>
    private float[] Time(float part)
    {
        var waves = new float[2 * Waves];
        for (int i = 0; i < Waves; i++) (waves[i], waves[Waves + i]) = MathF.SinCos(1000f * part * MathF.Pow(10000f, -i / (Waves - 1f)));
        float[] h = SupertonicWeights.Apply(_time1, waves, 1);
        for (int i = 0; i < h.Length; i++) h[i] *= MathF.Tanh(MathF.Log(1f + MathF.Exp(h[i]))); // Mish
        return SupertonicWeights.Apply(_time2, h, 1);
    }

    private static void AddRow(Span<float> x, int rows, float[] row)
    {
        for (int r = 0; r < rows; r++) TensorPrimitives.Add(x.Slice(r * row.Length, row.Length), row, x.Slice(r * row.Length, row.Length));
    }
}
