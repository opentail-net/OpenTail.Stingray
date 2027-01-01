using static OpenTail.Stingray.Audio.Zonos.ZonosWeights;

namespace OpenTail.Stingray.Audio.Zonos;

/// <summary>
/// ZONOS3 Mini's network, row by row: 11 layers, each a mixer over time (a gated delta network, or attention in every fourth layer) and a feed-forward (from the second layer on two of
/// 64 experts). There is no running sum between them: each part asks all earlier outputs which of them it wants ("attention residuals"), and gets their weighted mean.
/// After audio.cpp's <c>zonos3/backbone.cpp</c>. One instance holds the state of one piece of speech.
/// </summary>
/// <remarks>All memory is made with the first and longest reading, the prompt. One row passes some 200 buffers, and new ones each time cost it a tenth of its time.</remarks>
internal sealed class ZonosBackbone
{
    private const int DeltaState = DeltaHeads * DeltaHeadDim * DeltaHeadDim, Channels = 3 * DeltaWidth, DeltaInputs = 4 * DeltaWidth + 2 * DeltaHeads, AttentionWidth = Heads * HeadDim, KeyWidth = KeyHeads * HeadDim;
    private const float SoftCap = 15f, QueryEps = 1e-6f;

    private readonly ZonosWeights _weights;
    private readonly int _capacity;
    private readonly HeadKvCache?[] _rows;
    private readonly float[]?[] _states, _recent; // of the delta networks; recent are the last inputs of their convolution
    private readonly CodecTransformerKernels.Rope _rope;
    private readonly float[] _scores = new float[AudioVocab * Codebooks];
    private Room? _room;

    public ZonosBackbone(ZonosWeights weights, int capacity)
    {
        (_weights, _capacity) = (weights, capacity);
        _rows = [.. weights.Network.Select(l => l.Attention is null ? null : new HeadKvCache(KeyHeads, HeadDim, capacity, Heads))];
        _states = [.. weights.Network.Select(l => l.Delta is null ? null : new float[DeltaState])];
        _recent = [.. weights.Network.Select(l => l.Delta is null ? null : new float[(Taps - 1) * Channels])];
        _rope = new CodecTransformerKernels.Rope(capacity, HeadDim, 10000f, interleaved: true);
    }

    /// <summary>Rows read so far.</summary>
    public int Count { get; private set; }

    /// <summary>
    /// Reads the next rows and returns the scores that follow the last one, [codebook, code], which the next call overwrites. Each row is ten audio codes and one text code.
    /// <paramref name="replaced"/> gives the embedding of rows that stand for something else: the speaker and the three conditions.
    /// </summary>
    public float[] Read(ReadOnlySpan<int> ids, IReadOnlyDictionary<int, float[]>? replaced = null)
    {
        const int width = Codebooks + 1;
        int rows = ids.Length / width;
        if (Count + rows > _capacity) throw new InvalidOperationException("ZONOS3: more rows than there is room for.");
        if (_room is null || _room.Rows < rows) _room = new Room(rows);
        var room = _room;

        float[] x = room.Sources[0], input = room.Input;
        Span<float> embedding = stackalloc float[Dim];
        for (int r = 0; r < rows; r++)
        {
            var row = x.AsSpan(r * Dim, Dim);
            row.Clear();
            if (replaced is not null && replaced.TryGetValue(Count + r, out float[]? given)) given.CopyTo(row);
            else
                for (int c = 0; c < width; c++)
                {
                    (c < Codebooks ? _weights.AudioEmbeddings[c] : _weights.TextEmbedding).Row(ids[r * width + c], embedding);
                    TensorPrimitives.Add(row, embedding, row);
                }
            Normalise(row, row, default);
        }
        Ask(0, rows);
        for (int l = 0; l < Layers; l++)
        {
            var layer = _weights.Network[l];
            int mixer = 2 * l + 1;
            Answer(mixer - 1, rows, input, layer.MixerNorm);
            if (layer.Delta is { } delta) RunDelta(delta, input, room.Sources[mixer], rows, _states[l]!, _recent[l]!);
            else Attend(layer.Attention!, input, room.Sources[mixer], rows, _rows[l]!);
            Ask(mixer, rows);
            Answer(mixer, rows, input, layer.FeedForwardNorm);
            if (layer.Dense is { } dense) RunDense(dense, input, room.Sources[mixer + 1], rows);
            else ZonosExperts.Run(layer.Mixture!, input, room.Sources[mixer + 1], rows, room);
            Ask(mixer + 1, rows);
        }
        Count += rows;

        Answer(Questions - 1, rows, input, _weights.OutputNorm);
        _weights.Head.ApplyRows(input.AsSpan((rows - 1) * Dim, Dim), _scores, 1);
        // cap * tanh(x / cap), written with the sigmoid: .NET works out tanh one value at a time, which took 2 ms of a row's 9.
        SimdKernels.ParallelForCapped(0, Codebooks, c =>
        {
            var scores = _scores.AsSpan(c * AudioVocab, AudioVocab);
            TensorPrimitives.Multiply(scores, 2f / SoftCap, scores);
            TensorPrimitives.Sigmoid(scores, scores);
            TensorPrimitives.Multiply(scores, 2f * SoftCap, scores);
            TensorPrimitives.Subtract(scores, SoftCap, scores);
        });
        return _scores;
    }

    /// <summary>The embedding of a speaker's 192 numbers.</summary>
    public static float[] SpeakerRow(ZonosWeights weights, float[] speaker)
    {
        float[] row = weights.SpeakerProjection.Apply(speaker);
        TensorPrimitives.Add(row, weights.SpeakerBias, row);
        return row;
    }

    /// <summary>The memory for reading up to this many rows at once.</summary>
    internal sealed class Room(int rows)
    {
        public int Rows => rows;
        /// <summary>The embedding and the output of each part, and how well each answers each question.</summary>
        public readonly float[][] Sources = Many(Questions, rows * Dim), Answers = Many(Questions, rows * Questions);
        public readonly float[] Input = new float[rows * Dim], DeltaInput = new float[rows * DeltaInputs], Window = new float[(Taps - 1 + rows) * Channels], Output = new float[rows * DeltaWidth];
        public readonly float[] Query = new float[rows * DeltaWidth], Key = new float[rows * DeltaWidth], Value = new float[rows * DeltaWidth], Gate = new float[rows * DeltaWidth];
        public readonly float[] Forget = new float[rows * DeltaHeads], Learn = new float[rows * DeltaHeads];
        public readonly float[] Latents = new float[rows * Latent], Router = new float[rows * Math.Max(Experts, Heads)], Hidden = new float[rows * ExpertsUsed * ExpertWidth], Thoughts = new float[rows * ExpertsUsed * Latent];
        public readonly int[] Chosen = new int[rows * ExpertsUsed];
        public readonly float[] Shares = new float[rows * ExpertsUsed];

        private static float[][] Many(int count, int size) => [.. Enumerable.Range(0, count).Select(_ => new float[size])];
    }

    /// <summary>Works out how well a new output answers each question.</summary>
    private void Ask(int source, int rows)
    {
        float[] x = _room!.Sources[source], answers = _room.Answers[source];
        ForRows(rows, r =>
        {
            Span<float> normed = stackalloc float[Dim];
            Normalise(x.AsSpan(r * Dim, Dim), normed, default);
            for (int q = source; q < Questions; q++) answers[r * Questions + q] = TensorPrimitives.Dot(_weights.SourceQuestions.AsSpan(q * Dim, Dim), normed);
        });
    }

    /// <summary>The mean of all outputs so far, each as much as it answers the question, normalised.</summary>
    private void Answer(int question, int rows, float[] y, float[] norm)
    {
        var (sources, answers) = (_room!.Sources, _room.Answers);
        ForRows(rows, r =>
        {
            int count = question + 1;
            Span<float> shares = stackalloc float[count];
            for (int s = 0; s < count; s++) shares[s] = answers[s][r * Questions + question];
            RowKernels.SoftmaxInPlace(shares);
            var row = y.AsSpan(r * Dim, Dim);
            TensorPrimitives.Multiply(sources[0].AsSpan(r * Dim, Dim), shares[0], row);
            for (int s = 1; s < count; s++) TensorPrimitives.MultiplyAdd(sources[s].AsSpan(r * Dim, Dim), shares[s], row, row);
            Normalise(row, row, norm);
        });
    }

    private void Attend(Attention w, float[] x, float[] y, int rows, HeadKvCache cache)
    {
        var room = _room!;
        float[] gate = room.Router, q = room.Query, k = room.Key, v = room.Value, output = room.Output;
        w.Gate.ApplyRows(x, gate, rows);
        w.Query.ApplyRows(x, q, rows);
        w.Key.ApplyRows(x, k, rows);
        w.Value.ApplyRows(x, v, rows);
        for (int h = 0; h < rows * Heads; h++) Scale(q.AsSpan(h * HeadDim, HeadDim), w.Temperature[h % Heads]);
        for (int h = 0; h < rows * KeyHeads; h++) Scale(k.AsSpan(h * HeadDim, HeadDim), 1f);
        _rope.Apply(q, rows, Heads, Count);
        _rope.Apply(k, rows, KeyHeads, Count);
        TensorPrimitives.Sigmoid(gate.AsSpan(0, rows * Heads), gate);
        output.AsSpan(0, rows * AttentionWidth).Clear();
        for (int r = 0; r < rows; r++)
        {
            cache.Append(k.AsSpan(r * KeyWidth, KeyWidth), v.AsSpan(r * KeyWidth, KeyWidth));
            cache.Attend(q, output, r * AttentionWidth);
        }
        for (int h = 0; h < rows * Heads; h++) TensorPrimitives.Multiply(output.AsSpan(h * HeadDim, HeadDim), gate[h], output.AsSpan(h * HeadDim, HeadDim));
        w.Output.ApplyRows(output, y, rows);

        // RMS norm of one head, times the head's temperature.
        static void Scale(Span<float> head, float by) => TensorPrimitives.Multiply(head, by / MathF.Sqrt(TensorPrimitives.SumOfSquares(head) / head.Length + QueryEps), head);
    }

    private unsafe void RunDelta(Delta w, float[] x, float[] y, int rows, float[] state, float[] recent)
    {
        var room = _room!;
        float[] mixed = room.DeltaInput, window = room.Window;
        w.Input.ApplyRows(x, mixed, rows);
        recent.CopyTo(window, 0);
        for (int r = 0; r < rows; r++) mixed.AsSpan(r * DeltaInputs, Channels).CopyTo(window.AsSpan((Taps - 1 + r) * Channels));
        window.AsSpan(rows * Channels, recent.Length).CopyTo(recent);
        ForRows(rows, r =>
        {
            Span<float> conv = stackalloc float[Channels];
            TensorPrimitives.Multiply(window.AsSpan(r * Channels, Channels), w.Taps.AsSpan(0, Channels), conv);
            for (int tap = 1; tap < Taps; tap++) TensorPrimitives.MultiplyAdd(window.AsSpan((r + tap) * Channels, Channels), w.Taps.AsSpan(tap * Channels, Channels), conv, conv);
            DenseKernels.SiluInPlace(conv);
            KdaKernels.L2NormPerHead(conv[..(2 * DeltaWidth)], 2 * DeltaHeads, DeltaHeadDim, QueryEps);
            conv[..DeltaWidth].CopyTo(room.Query.AsSpan(r * DeltaWidth));
            conv.Slice(DeltaWidth, DeltaWidth).CopyTo(room.Key.AsSpan(r * DeltaWidth));
            conv[(2 * DeltaWidth)..].CopyTo(room.Value.AsSpan(r * DeltaWidth));
            ReadOnlySpan<float> rest = mixed.AsSpan(r * DeltaInputs + Channels, DeltaInputs - Channels);
            rest[..DeltaWidth].CopyTo(room.Gate.AsSpan(r * DeltaWidth));
            rest.Slice(DeltaWidth, DeltaHeads).CopyTo(room.Forget.AsSpan(r * DeltaHeads));
            rest[(DeltaWidth + DeltaHeads)..].CopyTo(room.Learn.AsSpan(r * DeltaHeads));
        });
        fixed (float* q = room.Query, k = room.Key, v = room.Value, forget = room.Forget, learn = room.Learn, gate = room.Gate, output = room.Output)
            GdnKernels.GdnRecurrenceChunk(rows, q, k, v, forget, learn, w.Decay, w.DecayBias, w.Norm, gate, state, output, DeltaHeads, DeltaHeadDim, Eps, useSigmoidGate: false);
        w.Output.ApplyRows(room.Output, y, rows);
    }

    /// <summary>Only the first layer has it, so its two wide buffers are not kept.</summary>
    private static void RunDense(Dense w, float[] x, float[] y, int rows)
    {
        float[] gate = new float[rows * w.Gate.OutDim], up = new float[gate.Length];
        w.Gate.ApplyRows(x, gate, rows);
        w.Up.ApplyRows(x, up, rows);
        DenseKernels.SiluInPlace(gate);
        TensorPrimitives.Multiply(up, gate, up);
        w.Down.ApplyRows(up, y, rows);
    }

    /// <summary>RMS norm of one row; without weights only that.</summary>
    internal static void Normalise(ReadOnlySpan<float> x, Span<float> y, ReadOnlySpan<float> weight)
    {
        TensorPrimitives.Multiply(x, 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(x) / x.Length + Eps), y);
        if (!weight.IsEmpty) TensorPrimitives.Multiply(y, weight, y);
    }

    internal static void ForRows(int rows, Action<int> row)
    {
        if (rows == 1) row(0);
        else SimdKernels.ParallelForCapped(0, rows, row);
    }
}
