using System.Buffers;
using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// Inkling 2 with its loop (<c>inkling2_loop</c>) on the processor, ported from llama.cpp <c>src/models/inkling2.cpp</c> and <c>inkling2-loop.cpp</c>
/// (read at 5fb05ec). The numbered contracts are in docs/2-coverage/2026-12-26-inkling2-port-plan.md.
/// </summary>
/// <remarks>
/// A run of tokens goes through one layer after the other, so a prompt reads each weight once per chunk. One token is a chunk of one: there is no second code
/// path for writing. Every layer step ("slot") has its own keys, values and convolution inputs; the looped layers have one slot per pass.
/// </remarks>
internal sealed unsafe class Inkling2ForwardPass : IForwardPass
{
    internal const int Chunk = 256;
    private const int PageTokens = 256;
    private const float StateNormEps = 1e-6f; // the norm inside the mixes and controls is fixed in the reference, not read from the file

    private readonly Inkling2Hyperparams _hp;
    private readonly Inkling2Weights _w;
    private readonly Slot[] _slots;
    private readonly float[][] _biasByDistance; // per layer [relative][extent], the farthest distance first
    private readonly float[] _logits;
    private int _length;
    private Saved? _snapshot, _continuation;

    /// <summary>What one layer step remembers: keys and values in pages of <see cref="PageTokens"/> positions, and the last inputs of its four convolutions.</summary>
    private sealed class Slot(int historyFloats)
    {
        public readonly List<float[]?> Keys = [], Values = [];
        public readonly float[] History = new float[historyFloats];
    }

    private sealed record Saved(int Length, float[][] History);

    public Inkling2ForwardPass(GgufModel model, int maxContext)
    {
        _hp = Inkling2Hyperparams.From(model.Metadata);
        _w = Inkling2Weights.Load(model, _hp);
        MaxSeqLen = maxContext > 0 ? Math.Min(maxContext, _hp.ContextLength) : _hp.ContextLength;
        _logits = new float[_hp.Vocab];
        _slots = new Slot[_hp.Slots];
        for (int i = 0; i < _slots.Length; i++) _slots[i] = new Slot((_hp.ConvTaps - 1) * 2 * (_hp.KvWidth + _hp.Width));

        _biasByDistance = new float[_hp.Layers][];
        for (int il = 0; il < _hp.Layers; il++)
        {
            int extent = _hp.Extent(il), rel = _hp.RelativeLength;
            var table = new float[rel * extent];
            for (int d = 0; d < extent; d++)
                for (int r = 0; r < rel; r++)
                    table[r * extent + extent - 1 - d] = _w.Layers[il].RelativeBias[d * rel + r];
            _biasByDistance[il] = table;
        }
    }

    public int VocabSize => _hp.Vocab;
    public int MaxSeqLen { get; }

    public ReadOnlySpan<float> Forward(int token, int position) => Prefill([token], position);

    public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0)
    {
        if (startPos != _length) throw new InvalidOperationException($"inkling2: position {startPos} was asked for, but {_length} positions are in the cache.");
        if (tokens.Count == 0) throw new ArgumentException("No tokens.", nameof(tokens));
        if (startPos + tokens.Count > MaxSeqLen) throw new InvalidOperationException($"inkling2: {startPos + tokens.Count} tokens do not fit into a context of {MaxSeqLen}.");

        for (int done = 0; done < tokens.Count;)
        {
            int n = Math.Min(Chunk, tokens.Count - done);
            float[] states = RunChunk(tokens, done, n);
            done += n;
            if (done == tokens.Count) Logits(states.AsSpan((n - 1) * _hp.Width, _hp.Width));
            Return(states);
        }
        return _logits;
    }

    // ---------------------------------------------------------------- the whole model

    /// <summary>Runs <paramref name="n"/> tokens and returns their final states before the last norm.</summary>
    private float[] RunChunk(IReadOnlyList<int> tokens, int offset, int n)
    {
        var run = new Run(n, _length);
        float[] cur = Embed(tokens, offset, n);
        int loopStart = _hp.LoopCount > 1 ? _hp.LoopStart : _hp.Layers, loopEnd = _hp.LoopCount > 1 ? _hp.LoopEnd : _hp.Layers;

        for (int il = 0; il < loopStart; il++) cur = Next(run, il, il, cur, null, null);

        if (loopStart < loopEnd)
        {
            float[] before = cur;
            int blocksBefore = run.Blocks.Count;
            for (int pass = 0; pass < _hp.LoopCount; pass++)
            {
                List<float[]>? bank = null;
                if (pass > 0)
                {
                    // What the pass before found: its block states after the first one, and its output.
                    bank = run.Blocks.GetRange(blocksBefore + 1, run.Blocks.Count - blocksBefore - 1);
                    bank.Add(run.Keep(Normalised(cur, n)));
                    run.Blocks.RemoveRange(blocksBefore, run.Blocks.Count - blocksBefore);
                    Return(cur);
                    cur = before;
                }
                for (int il = loopStart; il < loopEnd; il++)
                    cur = Next(run, il, pass == 0 ? il : _hp.Layers + (pass - 1) * _hp.LoopLayers + il - loopStart, cur, before, bank);
            }
            Return(before);
            for (int il = loopEnd; il < _hp.Layers; il++) cur = Next(run, il, il, cur, null, null);
        }

        float[] last = Normalised(cur, n);
        float[] mixed = Mix([.. run.Blocks, last], _w.OutputMix, 1, n)[0];
        Return(last);
        Return(cur);
        run.ReturnKept();
        _length += n;
        ReleasePages();
        return mixed;
    }

    /// <summary>One layer step; hands the input's buffer back unless it is <paramref name="keep"/>.</summary>
    private float[] Next(Run run, int layer, int slot, float[] cur, float[]? keep, List<float[]>? bank)
    {
        float[][]? messages = bank is null ? null : Mix(bank, _w.Layers[layer].MessageQueries!, 4, run.Count);
        float[] next = Step(run, layer, _slots[slot], cur, messages);
        if (messages is not null)
            foreach (float[] m in messages) Return(m);
        if (!ReferenceEquals(cur, keep)) Return(cur);
        return next;
    }

    /// <summary>The state of one chunk: how many tokens from which position, and the normalised inputs of the blocks so far.</summary>
    private sealed class Run(int count, int start)
    {
        public readonly int Count = count, Start = start;
        public readonly List<float[]> Blocks = [];
        private readonly List<float[]> _kept = [];

        /// <summary>Holds a buffer until the chunk ends: a block state can still be in a later pass's bank after it left the list.</summary>
        public float[] Keep(float[] buffer)
        {
            _kept.Add(buffer);
            return buffer;
        }

        public void ReturnKept()
        {
            foreach (float[] b in _kept) Return(b);
        }
    }

    private float[] Step(Run run, int layer, Slot slot, float[] cur, float[][]? messages)
    {
        var w = _w.Layers[layer];
        int n = run.Count, e = _hp.Width, kv = _hp.KvWidth, qw = _hp.QueryWidth, taps = _hp.ConvTaps;
        bool window = _hp.Windowed[layer];

        // Inputs of Q, K and V: one mix over depth in a window layer, three in a full one. Messages make them differ in a window layer too.
        float[] curNorm = Normalised(cur, n);
        float[][] inputs;
        if (w.AttnMix is null) inputs = [Copy(cur, n * e)];
        else inputs = Mix([.. run.Blocks, curNorm], w.AttnMix, window ? 1 : 3, n);
        if (messages is not null)
        {
            if (inputs.Length == 1) inputs = [inputs[0], Copy(inputs[0], n * e), Copy(inputs[0], n * e)];
            for (int j = 0; j < 3; j++) Control(inputs[j], messages[j], w.Controls![j], n);
        }
        for (int j = 0; j < inputs.Length; j++) NormRows(inputs[j], w.InputNorms[window ? 0 : j], n);
        float[] forQ = inputs[0], forK = inputs[inputs.Length == 1 ? 0 : 1], forV = inputs[inputs.Length == 1 ? 0 : 2];

        float[] q = Mul(w.Q, forQ, n), k = Mul(w.K, forK, n), v = Mul(w.V, forV, n);
        float[] rel = Mul(w.Relative, forQ, n), sink = Mul(w.Sink, forQ, n), gate = Mul(w.Gate, forQ, n);
        float[]? kTaps = w.KTaps is { } kt ? Mul(kt, forK, n) : null, vTaps = w.VTaps is { } vt ? Mul(vt, forV, n) : null;
        foreach (float[] input in inputs) Return(input);

        int past = taps - 1;
        Convolve(k, kv, w.KConv, kTaps, slot.History.AsMemory(0, past * kv), n);
        Convolve(v, kv, w.VConv, vTaps, slot.History.AsMemory(past * kv, past * kv), n);
        if (kTaps is not null) Return(kTaps);
        if (vTaps is not null) Return(vTaps);

        int hd = _hp.HeadDim, rl = _hp.RelativeLength;
        ForTokens(n, t =>
        {
            float tau = window ? 1f : 1f + _hp.LogScaleAlpha * MathF.Log(MathF.Max(1f, (run.Start + t + 1f) / _hp.LogScaleFloor));
            var qRow = q.AsSpan(t * qw, qw);
            var rRow = rel.AsSpan(t * rl * _hp.Heads, rl * _hp.Heads);
            TensorPrimitives.Multiply(qRow, w.QScale, qRow);
            TensorPrimitives.Multiply(rRow, w.RelativeScale, rRow);
            for (int h = 0; h < _hp.Heads; h++)
            {
                Clip(qRow.Slice(h * hd, hd), _hp.QkClip, tau);
                Clip(rRow.Slice(h * rl, rl), _hp.RelativeClip, tau);
            }
            for (int h = 0; h < _hp.KvHeads; h++)
            {
                Clip(k.AsSpan(t * kv + h * hd, hd), _hp.QkClip, 1f);
                var value = v.AsSpan(t * kv + h * hd, hd);
                TensorPrimitives.Multiply(value, 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(value) / hd + _hp.NormEps), value);
            }
        });

        Store(slot, k, v, run.Start, n);
        Return(k);
        Return(v);
        float[] attended = Attend(slot, layer, q, rel, sink, run.Start, n);
        Return(q);
        Return(rel);
        Return(sink);
        ForTokens(n, t =>
        {
            var g = gate.AsSpan(t * qw, qw);
            TensorPrimitives.Sigmoid(g, g);
            var a = attended.AsSpan(t * qw, qw);
            TensorPrimitives.Multiply(a, g, a);
        });
        Return(gate);

        float[] mid = Mul(w.Out, attended, n);
        Return(attended);
        Convolve(mid, e, w.AttnConv, null, slot.History.AsMemory(past * 2 * kv, past * e), n);

        // The first layer of a block puts its input on the list and starts a new residual stream.
        if (layer % _hp.BlockSize == 0) run.Blocks.Add(run.Keep(curNorm));
        else
        {
            Return(curNorm);
            TensorPrimitives.Add(mid.AsSpan(0, n * e), cur.AsSpan(0, n * e), mid.AsSpan(0, n * e));
        }

        float[] midNorm = Normalised(mid, n);
        float[] ffn = Mix([.. run.Blocks, midNorm], w.FfnMix, 1, n)[0];
        Return(midNorm);
        if (messages is not null) Control(ffn, messages[3], w.Controls![3], n);
        NormRows(ffn, w.FfnNorm, n);
        float[] result = Experts(w, ffn, n);
        Return(ffn);
        Convolve(result, e, w.FfnConv, null, slot.History.AsMemory(past * (2 * kv + e), past * e), n);
        TensorPrimitives.Add(result.AsSpan(0, n * e), mid.AsSpan(0, n * e), result.AsSpan(0, n * e));
        Return(mid);
        return result;
    }

    private float[] Embed(IReadOnlyList<int> tokens, int offset, int n)
    {
        int e = _hp.Width;
        var table = _w.Embedding;
        long rowBytes = DTypeInfo.ByteSize(e, table.DType);
        float[] x = Rent(n * e);
        for (int t = 0; t < n; t++)
        {
            int token = tokens[offset + t];
            if ((uint)token >= (uint)_hp.Vocab) throw new ArgumentOutOfRangeException(nameof(tokens), $"Token {token} is outside the vocabulary of {_hp.Vocab}.");
            Dequantize.ToFloat32(new ReadOnlySpan<byte>(table.DataPtr + token * rowBytes, (int)rowBytes), x.AsSpan(t * e, e), table.DType, e);
        }
        NormRows(x, _w.EmbeddingNorm, n);
        return x;
    }

    private void Logits(Span<float> state)
    {
        fixed (float* x = state, norm = _w.OutputNorm) SimdKernels.RmsNorm(x, x, norm, _hp.Width, _hp.NormEps);
        // Only the real vocabulary: the padding rows lie behind it.
        fixed (float* x = state, y = _logits) SimdKernels.MatVec(y, _w.Output.DataPtr, x, _hp.Vocab, _hp.Width, _w.Output.DType);
        if (_hp.LogitCap == 0f) return;
        TensorPrimitives.Multiply(_logits, 1f / _hp.LogitCap, _logits);
        TensorPrimitives.Tanh(_logits, _logits);
        TensorPrimitives.Multiply(_logits, _hp.LogitCap, _logits);
    }

    // ---------------------------------------------------------------- the parts

    /// <summary>
    /// Attention over the depth: for each of <paramref name="queries"/> learned queries, the softmax of its products with the normalised states mixes those
    /// states. Returns one [tokens][width] buffer per query.
    /// </summary>
    internal float[][] Mix(List<float[]> states, float[] query, int queries, int n)
    {
        int e = _hp.Width;
        var outputs = new float[queries][];
        for (int j = 0; j < queries; j++) outputs[j] = Rent(n * e);
        float scale = 1f / MathF.Sqrt(e);
        ForTokens(n, t =>
        {
            Span<float> scores = stackalloc float[states.Count];
            for (int j = 0; j < queries; j++)
            {
                for (int i = 0; i < scores.Length; i++) scores[i] = TensorPrimitives.Dot(states[i].AsSpan(t * e, e), query.AsSpan(j * e, e)) * scale;
                TensorPrimitives.SoftMax(scores, scores);
                var row = outputs[j].AsSpan(t * e, e);
                TensorPrimitives.Multiply(states[0].AsSpan(t * e, e), scores[0], row);
                for (int i = 1; i < scores.Length; i++) TensorPrimitives.MultiplyAdd(states[i].AsSpan(t * e, e), scores[i], row, row);
            }
        });
        return outputs;
    }

    /// <summary>Mixes a message of the previous pass into a layer input: <c>(1 - forget) x + gain message</c>, both computed from the two.</summary>
    private void Control(float[] x, float[] message, Inkling2Control c, int n)
    {
        int e = _hp.Width;
        float[] pair = Rent(n * 2 * e);
        ForTokens(n, t =>
        {
            NormTo(x.AsSpan(t * e, e), pair.AsSpan(t * 2 * e, e));
            NormTo(message.AsSpan(t * e, e), pair.AsSpan(t * 2 * e + e, e));
        });
        float[] small = Mul(c.Down, pair, n);
        Return(pair);
        float[] gain = Mul(c.Gain, small, n), forget = Mul(c.Forget, small, n);
        Return(small);
        ForTokens(n, t =>
        {
            Span<float> row = x.AsSpan(t * e, e), g = gain.AsSpan(t * e, e), f = forget.AsSpan(t * e, e);
            TensorPrimitives.Tanh(g, g);
            TensorPrimitives.Tanh(f, f);
            TensorPrimitives.Multiply(f, row, f);
            TensorPrimitives.Subtract(row, f, row);
            TensorPrimitives.MultiplyAdd(g, message.AsSpan(t * e, e), row, row);
        });
        Return(gain);
        Return(forget);
    }

    /// <summary>
    /// The causal convolution with a residual, in place: <c>(x + conv(x)) / sqrt(taps + 1)</c>, or with taps from the input as well
    /// <c>(x + conv(x) + inputConv(x)) / sqrt(2 taps + 1)</c>. <paramref name="history"/> holds the inputs before this chunk and gets its last ones.
    /// </summary>
    /// <param name="weights">[tap][channel], the oldest input first.</param>
    /// <param name="inputTaps">[token][head][lag], lag 0 being the token itself.</param>
    internal void Convolve(float[] x, int channels, float[] weights, float[]? inputTaps, Memory<float> history, int n)
    {
        int taps = _hp.ConvTaps, past = taps - 1, heads = _hp.KvHeads;
        float[] all = Rent((past + n) * channels);
        history.Span.CopyTo(all);
        x.AsSpan(0, n * channels).CopyTo(all.AsSpan(past * channels));
        float scale = 1f / MathF.Sqrt((inputTaps is null ? 1 : 2) * taps + 1);
        ForTokens(n, t =>
        {
            var y = x.AsSpan(t * channels, channels);
            for (int i = 0; i < taps; i++)
                TensorPrimitives.MultiplyAdd(all.AsSpan((t + i) * channels, channels), weights.AsSpan(i * channels, channels), y, y);
            if (inputTaps is not null)
            {
                int width = channels / heads;
                for (int h = 0; h < heads; h++)
                    for (int lag = 0; lag < taps; lag++)
                    {
                        var part = y.Slice(h * width, width);
                        TensorPrimitives.MultiplyAdd(all.AsSpan((t + past - lag) * channels + h * width, width), inputTaps[(t * heads + h) * taps + lag], part, part);
                    }
            }
            TensorPrimitives.Multiply(y, scale, y);
        });
        all.AsSpan(n * channels, past * channels).CopyTo(history.Span);
        Return(all);
    }

    /// <summary>Shortens <paramref name="x"/> to a length of at most <paramref name="limit"/>, then multiplies it by <paramref name="factor"/>.</summary>
    internal static void Clip(Span<float> x, float limit, float factor)
    {
        float length = MathF.Sqrt(TensorPrimitives.SumOfSquares(x));
        TensorPrimitives.Multiply(x, factor * limit / MathF.Max(length, limit), x);
    }

    /// <summary>Sigmoid scores; the bias takes part in the choice only. The weights are divided by their sum and scaled.</summary>
    internal static void Route(Span<float> logits, float[]? bias, float scale, Span<int> chosen, Span<float> weights)
    {
        TensorPrimitives.Sigmoid(logits, logits);
        for (int k = 0; k < chosen.Length; k++)
        {
            int best = -1;
            float bestScore = float.NegativeInfinity;
            for (int x = 0; x < logits.Length; x++)
            {
                float s = bias is null ? logits[x] : logits[x] + bias[x];
                if (s > bestScore && !chosen[..k].Contains(x)) { bestScore = s; best = x; }
            }
            if (best < 0) throw new InvalidOperationException("inkling2: the router's scores are not numbers.");
            chosen[k] = best;
            weights[k] = logits[best];
        }
        float sum = TensorPrimitives.Sum(weights) + 1e-20f;
        TensorPrimitives.Multiply(weights, scale / sum, weights);
    }

    /// <summary>The activation of the experts, into <paramref name="gate"/>: <c>b tanh(g/b) sigmoid(g) * l tanh(u/l)</c>.</summary>
    internal static void Situ(Span<float> gate, Span<float> up, Span<float> scratch, float beta, float linearBeta)
    {
        TensorPrimitives.Sigmoid(gate, scratch);
        TensorPrimitives.Multiply(gate, 1f / beta, gate);
        TensorPrimitives.Tanh(gate, gate);
        TensorPrimitives.Multiply(gate, scratch, gate);
        TensorPrimitives.Multiply(up, 1f / linearBeta, up);
        TensorPrimitives.Tanh(up, up);
        TensorPrimitives.Multiply(gate, up, gate);
        TensorPrimitives.Multiply(gate, beta * linearBeta, gate);
    }

    private float[] Experts(Inkling2Layer w, float[] input, int n)
    {
        int e = _hp.Width, experts = _hp.Experts, topK = _hp.ExpertsUsed, inter = _hp.ExpertWidth, pairs = n * topK;
        var chosen = new int[pairs];
        var weight = new float[pairs];
        float[] scores = Mul(w.Router, input, n);
        ForTokens(n, t => Route(scores.AsSpan(t * experts, experts), w.RouterBias, _hp.ExpertScale, chosen.AsSpan(t * topK, topK), weight.AsSpan(t * topK, topK)));
        Return(scores);

        // Every used expert is one group: its tokens in order. Gate and up of all groups run in one parallel pass, then all downs.
        var start = new int[experts + 1];
        foreach (int x in chosen) start[x + 1]++;
        for (int x = 0; x < experts; x++) start[x + 1] += start[x];
        var fill = (int[])start.Clone();
        int[] tokenOf = new int[pairs], placeOf = new int[pairs];
        for (int p = 0; p < pairs; p++)
        {
            int place = fill[chosen[p]]++;
            placeOf[p] = place;
            tokenOf[place] = p / topK;
        }
        var used = new List<int>();
        for (int x = 0; x < experts; x++)
            if (start[x + 1] > start[x]) used.Add(x);
        used.Sort((a, b) => (start[b + 1] - start[b]).CompareTo(start[a + 1] - start[a])); // the busiest first, so that the parallel pass does not end on one

        int u = used.Count;
        long gateUpRow = DTypeInfo.ByteSize(e, w.GateUp.DType), downRow = DTypeInfo.ByteSize(inter, w.Down.DType);
        float[] gate = Rent(pairs * inter), up = Rent(pairs * inter), down = Rent(pairs * e);
        nint[] outs = new nint[2 * u], ws = new nint[2 * u], ins = new nint[2 * u];
        var counts = new int[2 * u];
        fixed (int* pTokenOf = tokenOf, pCounts = counts)
        fixed (float* pIn = input, pGate = gate, pUp = up, pDown = down)
        fixed (nint* pOuts = outs, pWs = ws, pIns = ins)
        {
            for (int i = 0; i < u; i++)
            {
                int x = used[i], p0 = start[x];
                counts[i] = counts[u + i] = start[x + 1] - p0;
                ins[i] = ins[u + i] = (nint)(pTokenOf + p0);
                outs[i] = (nint)(pGate + (long)p0 * inter);
                outs[u + i] = (nint)(pUp + (long)p0 * inter);
                ws[i] = (nint)(w.GateUp.DataPtr + (long)x * 2 * inter * gateUpRow);
                ws[u + i] = (nint)(w.GateUp.DataPtr + ((long)x * 2 + 1) * inter * gateUpRow);
            }
            MultiTokenMatVec.MatVecPicked((float**)pOuts, (byte**)pWs, pIn, n, (int**)pIns, pCounts, 2 * u, inter, e, w.GateUp.DType);

            SimdKernels.ParallelForCapped(0, pairs, p =>
            {
                Span<float> scratch = stackalloc float[inter];
                Situ(gate.AsSpan(p * inter, inter), up.AsSpan(p * inter, inter), scratch, _hp.SituBeta, _hp.SituLinearBeta);
            });

            for (int i = 0; i < u; i++)
            {
                int x = used[i], p0 = start[x];
                ins[i] = (nint)(pGate + (long)p0 * inter);
                outs[i] = (nint)(pDown + (long)p0 * e);
                ws[i] = (nint)(w.Down.DataPtr + (long)x * e * downRow);
            }
            MultiTokenMatVec.MatVecGroups((float**)pOuts, (byte**)pWs, (float**)pIns, pCounts, u, e, inter, w.Down.DType);
        }

        float[] result = Rent(n * e);
        ForTokens(n, t =>
        {
            var row = result.AsSpan(t * e, e);
            row.Clear();
            for (int k = 0; k < topK; k++)
                TensorPrimitives.MultiplyAdd(down.AsSpan(placeOf[t * topK + k] * e, e), weight[t * topK + k], row, row);
        });
        Return(gate);
        Return(up);
        Return(down);
        return result;
    }

    // ---------------------------------------------------------------- keys, values and attention

    private void Store(Slot slot, float[] k, float[] v, int start, int n)
    {
        int hd = _hp.HeadDim, heads = _hp.KvHeads, kv = _hp.KvWidth;
        for (int t = 0; t < n; t++)
        {
            int page = (start + t) / PageTokens, row = (start + t) % PageTokens;
            while (slot.Keys.Count <= page) { slot.Keys.Add(null); slot.Values.Add(null); }
            float[] keys = slot.Keys[page] ??= new float[PageTokens * kv], values = slot.Values[page] ??= new float[PageTokens * kv];
            for (int h = 0; h < heads; h++)
            {
                k.AsSpan(t * kv + h * hd, hd).CopyTo(keys.AsSpan((h * PageTokens + row) * hd));
                v.AsSpan(t * kv + h * hd, hd).CopyTo(values.AsSpan((h * PageTokens + row) * hd));
            }
        }
    }

    private float[] Attend(Slot slot, int layer, float[] q, float[] rel, float[] sink, int start, int n)
    {
        int heads = _hp.Heads, hd = _hp.HeadDim, qw = _hp.QueryWidth, rl = _hp.RelativeLength, group = heads / _hp.KvHeads, extent = _hp.Extent(layer);
        bool window = _hp.Windowed[layer];
        float[] table = _biasByDistance[layer], output = Rent(n * qw);
        float scale = 1f / MathF.Sqrt(hd);

        SimdKernels.ParallelForCapped(0, n * heads, item =>
        {
            int t = item / heads, h = item % heads, pos = start + t, head = h / group;
            int first = window ? Math.Max(0, pos - _hp.Window + 1) : 0, count = pos - first + 1;
            float[] rented = ArrayPool<float>.Shared.Rent(count);
            var scores = rented.AsSpan(0, count);
            fixed (float* pq = &q[t * qw + h * hd], ps = scores)
            {
                for (int p = first; p <= pos;)
                {
                    int row = p % PageTokens, rows = Math.Min(PageTokens - row, pos - p + 1);
                    fixed (float* keys = &slot.Keys[p / PageTokens]![(head * PageTokens + row) * hd]) Dots(keys, pq, ps + p - first, rows, hd);
                    p += rows;
                }
            }
            TensorPrimitives.Multiply(scores, scale, scores);

            // Distances beyond the table get no bias.
            int near = Math.Min(count, extent);
            var nearScores = scores[(count - near)..];
            for (int r = 0; r < rl; r++)
                TensorPrimitives.MultiplyAdd(table.AsSpan(r * extent + extent - near, near), rel[(t * heads + h) * rl + r], nearScores, nearScores);

            // The sink is one more logit in the softmax, with nothing to add to the result.
            float s = sink[t * heads + h], max = MathF.Max(s, TensorPrimitives.Max(scores));
            TensorPrimitives.Subtract(scores, max, scores);
            TensorPrimitives.Exp(scores, scores);
            TensorPrimitives.Multiply(scores, 1f / (TensorPrimitives.Sum(scores) + MathF.Exp(s - max)), scores);

            var y = output.AsSpan(t * qw + h * hd, hd);
            y.Clear();
            for (int p = first; p <= pos; p++)
                TensorPrimitives.MultiplyAdd(slot.Values[p / PageTokens].AsSpan((head * PageTokens + p % PageTokens) * hd, hd), scores[p - first], y, y);
            ArrayPool<float>.Shared.Return(rented);
        });
        return output;
    }

    private static void Dots(float* rows, float* x, float* result, int count, int cols)
    {
        int i = 0;
        for (; i + 4 <= count; i += 4)
        {
            float* r = rows + (long)i * cols;
            SimdKernels.MatVecF32_4Row(r, r + cols, r + 2 * cols, r + 3 * cols, x, cols, out result[i], out result[i + 1], out result[i + 2], out result[i + 3]);
        }
        for (; i < count; i++) result[i] = SimdKernels.DotF32(rows + (long)i * cols, x, cols);
    }

    /// <summary>Frees the pages of window layers that neither the next token nor a saved point can see.</summary>
    private void ReleasePages()
    {
        bool Seen(int page, int length, bool open) => (page + 1) * PageTokens > length - _hp.Window + 1 && (open || page * PageTokens < length);
        for (int i = 0; i < _slots.Length; i++)
        {
            if (!_hp.Windowed[LayerOf(i)]) continue;
            var slot = _slots[i];
            for (int page = 0; page < slot.Keys.Count; page++)
                if (slot.Keys[page] is not null && !Seen(page, _length, true)
                    && !(_snapshot is { } a && Seen(page, a.Length, false)) && !(_continuation is { } b && Seen(page, b.Length, false)))
                    slot.Keys[page] = slot.Values[page] = null;
        }
    }

    private int LayerOf(int slot) => slot < _hp.Layers ? slot : _hp.LoopStart + (slot - _hp.Layers) % _hp.LoopLayers;

    // ---------------------------------------------------------------- going back

    public bool SupportsSnapshot => true;
    public int SnapshotLength => _snapshot?.Length ?? -1;
    public int ContinuationSnapshotLength => _continuation?.Length ?? -1;
    public void CaptureSnapshot() => _snapshot = Save();
    public void CaptureContinuationSnapshot() => _continuation = Save();

    private Saved Save() => new(_length, [.. _slots.Select(s => (float[])s.History.Clone())]);

    public void TruncateTo(int length)
    {
        if (length == _length) return;
        if (length == 0) { ResetCache(); return; }
        var saved = _snapshot?.Length == length ? _snapshot : _continuation?.Length == length ? _continuation
            : throw new NotSupportedException($"inkling2: the cache holds {_length} positions and can go back to a saved point or to the start, not to {length}.");
        for (int i = 0; i < _slots.Length; i++)
        {
            saved.History[i].CopyTo(_slots[i].History, 0);
            int pages = (length + PageTokens - 1) / PageTokens;
            if (_slots[i].Keys.Count > pages)
            {
                _slots[i].Keys.RemoveRange(pages, _slots[i].Keys.Count - pages);
                _slots[i].Values.RemoveRange(pages, _slots[i].Values.Count - pages);
            }
        }
        _length = length;
        // A later point is gone: its positions will be written again.
        if (_snapshot?.Length > length) _snapshot = null;
        if (_continuation?.Length > length) _continuation = null;
        ReleasePages();
    }

    public void ResetCache()
    {
        foreach (var slot in _slots)
        {
            slot.Keys.Clear();
            slot.Values.Clear();
            Array.Clear(slot.History);
        }
        _length = 0;
        _snapshot = _continuation = null;
    }

    public void Dispose() { }

    // ---------------------------------------------------------------- small things

    private static float[] Rent(int size) => ArrayPool<float>.Shared.Rent(size);
    private static void Return(float[] buffer) => ArrayPool<float>.Shared.Return(buffer);

    private static float[] Copy(float[] x, int size)
    {
        float[] copy = Rent(size);
        x.AsSpan(0, size).CopyTo(copy);
        return copy;
    }

    private static void ForTokens(int n, Action<int> body)
    {
        if (n == 1) body(0);
        else SimdKernels.ParallelForCapped(0, n, body);
    }

    private static float[] Mul(DeepSeek4TensorRef w, float[] x, int n)
    {
        int cols = (int)w.Info.Dimensions[0], rows = (int)w.Info.Dimensions[1];
        float[] y = Rent(n * rows);
        fixed (float* px = x, py = y)
        {
            if (w.DType == DType.Float32) SimdKernels.MatVecF32Multi(py, (float*)w.DataPtr, px, n, rows, cols);
            else MultiTokenMatVec.MatVec(py, w.DataPtr, px, n, rows, cols, w.DType);
        }
        return y;
    }

    private void NormRows(float[] x, float[] weight, int n)
    {
        int e = _hp.Width;
        ForTokens(n, t =>
        {
            fixed (float* row = &x[t * e], norm = weight) SimdKernels.RmsNorm(row, row, norm, e, _hp.NormEps);
        });
    }

    private float[] Normalised(float[] x, int n)
    {
        int e = _hp.Width;
        float[] y = Rent(n * e);
        ForTokens(n, t => NormTo(x.AsSpan(t * e, e), y.AsSpan(t * e, e)));
        return y;
    }

    private static void NormTo(ReadOnlySpan<float> x, Span<float> y) =>
        TensorPrimitives.Multiply(x, 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(x) / x.Length + StateNormEps), y);
}
