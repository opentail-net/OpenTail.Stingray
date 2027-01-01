using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.NeuTtsMini;

/// <summary>
/// The part of NeuTTS Mini 1 that writes the speech: a transformer of nine layers, three of which run twice, and a small flow network that turns what it says into a frame of 96 values for
/// every 80 ms. Between the frames it writes when each word begins and how long it lasts, and its own words keep it to the text. Ported from audio.cpp's <c>src/models/neutts_mini/generator.cpp</c>.
/// </summary>
internal sealed class NeuTtsMiniNetwork
{
    internal const int FrameSize = 96;
    private const int Dim = 512, Heads = 8, HeadDim = Dim / Heads, Wide = 2048, Said = 128;
    private const int LoopStart = 6, LoopEnd = 8; // the second run of layers 3 to 5, which a gate mixes in

    /// <summary>The layers in the order they run.</summary>
    private static readonly int[] s_order = [0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7, 8];

    private readonly record struct Norm(float[] Weight, float[] Bias);
    private readonly record struct Layer(Norm BeforeAttention, Norm BeforeWide, DenseMatrix QueryKeyValue, DenseMatrix Out, DenseMatrix Up, DenseMatrix Down);
    private readonly record struct Affine(DenseMatrix Weight, float[] Bias);

    private readonly Layer[] _layers = new Layer[9];
    private readonly Norm _last;
    private readonly float[] _tokens, _begin, _eventBias;
    private readonly DenseMatrix _frameIn, _say, _events;
    private readonly float _gate;
    private readonly CodecTransformerKernels.Rope _rope = new(Capacity, HeadDim, 10000f, interleaved: false);
    private readonly Flow _flow;

    internal const int Capacity = 4096;

    internal NeuTtsMiniNetwork(AudioCppPackedTensorSource file)
    {
        Norm norm(string name) => new(file.GetTensor(name + ".weight"), file.GetTensor(name + ".bias"));
        DenseMatrix matrix(string name, int outputs, int inputs) => file.GetStepMatrix("backbone/" + name + ".weight", outputs, inputs);
        for (int i = 0; i < _layers.Length; i++)
        {
            string layer = $"blocks.{i}.";
            _layers[i] = new(norm($"backbone/{layer}ln1"), norm($"backbone/{layer}ln2"), matrix(layer + "qkv", 3 * Dim, Dim), matrix(layer + "o", Dim, Dim), matrix(layer + "w1", Wide, Dim), matrix(layer + "w2", Dim, Wide));
        }
        _last = norm("backbone/ln");
        (_tokens, _begin, _eventBias) = (file.GetTensor("backbone/emb.weight"), file.GetTensor("backbone/bos"), file.GetTensor("backbone/ev.bias"));
        (_frameIn, _say, _events) = (matrix("inp", Dim, FrameSize), matrix("zproj", Said, Dim), matrix("ev", Events.Count, Said));
        _gate = file.GetTensor("backbone/loop_gate")[0];
        _flow = new(name => new(matrix("head." + name, file.GetTensor($"backbone/head.{name}.bias").Length, file.GetTensor($"backbone/head.{name}.weight").Length / file.GetTensor($"backbone/head.{name}.bias").Length), file.GetTensor($"backbone/head.{name}.bias")),
            name => file.GetTensor("backbone/head." + name));
    }

    /// <summary>What the network has read so far.</summary>
    internal sealed class Memory
    {
        internal readonly HeadKvCache[] Layers = [.. s_order.Select(static _ => new HeadKvCache(Heads, HeadDim))];
    }

    /// <summary>One thing to read: a token, a frame of speech, or, with neither, the sign that the speech begins.</summary>
    internal readonly record struct Input(int Token, ReadOnlyMemory<float> Frame)
    {
        internal static readonly Input Begin = new(-1, default);
        internal static Input Of(int token) => new(token, default);
        internal static Input Of(ReadOnlyMemory<float> frame) => new(0, frame);
    }

    /// <summary>
    /// Reads <paramref name="inputs"/> into every one of <paramref name="memories"/>, and says what comes next: 128 values for each. When <paramref name="alike"/>, all memories are the same so far, so that what is
    /// worked out for the first counts for all.
    /// </summary>
    /// <param name="watch">Is shown where the heads that follow the text look: the layer's turn, and the queries of all inputs.</param>
    internal float[] Read(ReadOnlySpan<Input> inputs, Memory[] memories, bool alike = false, Action<int, float[]>? watch = null)
    {
        int count = inputs.Length, groups = alike ? 1 : memories.Length, rows = count * groups, first = memories[0].Layers[0].Count;
        var x = new float[rows * Dim];
        for (int i = 0; i < count; i++)
        {
            var row = x.AsSpan(i * Dim, Dim);
            var input = inputs[i];
            if (!input.Frame.IsEmpty) _frameIn.ApplyRows(input.Frame.Span, row, 1);
            else if (input.Token < 0) _begin.CopyTo(row);
            TensorPrimitives.Add(row, _tokens.AsSpan(Math.Max(0, input.Token) * Dim, Dim), row);
            for (int g = 1; g < groups; g++) row.CopyTo(x.AsSpan((g * count + i) * Dim));
        }

        float[] normed = new float[rows * Dim], wide = new float[rows * Wide], seen = new float[rows * Dim], result = new float[rows * Dim];
        float[]? before = null;
        for (int turn = 0; turn < s_order.Length; turn++)
        {
            var layer = _layers[s_order[turn]];
            if (turn == LoopStart) before = [.. x];
            RowKernels.LayerNormRows(x, normed, rows, Dim, layer.BeforeAttention.Weight, layer.BeforeAttention.Bias, 1e-5f);
            layer.QueryKeyValue.ApplyRows(normed, wide, rows);
            for (int r = 0; r < rows; r++)
            {
                var all = wide.AsSpan(r * 3 * Dim, 3 * Dim);
                var cache = memories[r / count].Layers[turn];
                _rope.Apply(all[..Dim], 1, Heads, first + r % count);
                _rope.Apply(all.Slice(Dim, Dim), 1, Heads, first + r % count);
                all[..Dim].CopyTo(normed.AsSpan(r * Dim));
                foreach (var memory in alike ? memories.AsSpan() : memories.AsSpan(r / count, 1)) memory.Layers[turn].Append(all.Slice(Dim, Dim), all[(2 * Dim)..]);
                cache.Attend(normed, seen, r * Dim);
            }
            watch?.Invoke(turn, normed);
            layer.Out.ApplyRows(seen, result, rows);
            TensorPrimitives.Add(x, result, x);

            RowKernels.LayerNormRows(x, normed, rows, Dim, layer.BeforeWide.Weight, layer.BeforeWide.Bias, 1e-5f);
            layer.Up.ApplyRows(normed, wide, rows);
            SimdKernels.GeluInPlace(wide.AsSpan(0, rows * Wide));
            layer.Down.ApplyRows(wide, result, rows);
            TensorPrimitives.Add(x, result, x);
            if (turn == LoopEnd)
                for (int i = 0; i < x.Length; i++) x[i] = before![i] + _gate * (x[i] - before[i]);
        }

        // Only the last input of each group is followed by something new.
        var ends = new float[groups * Dim];
        for (int g = 0; g < groups; g++) x.AsSpan(((g + 1) * count - 1) * Dim, Dim).CopyTo(ends.AsSpan(g * Dim));
        RowKernels.LayerNormRows(ends, ends, groups, Dim, _last.Weight, _last.Bias, 1e-5f);
        var said = new float[groups * Said];
        _say.ApplyRows(ends, said, groups);
        return said;
    }

    /// <summary>What is written besides the frames. Times are in ticks of 20 ms, four to a frame.</summary>
    internal static class Events
    {
        internal const int Frame = 0, End = 1, WordStart = 2, WordEnd = 6, Ticks = 10, Count = 111, FirstToken = 4012;
    }

    /// <summary>Where the speech is between two words, and so what may come next.</summary>
    private sealed class Clock(int words, int next)
    {
        private enum State { Waiting, WordLength, Speaking, Gap, LastGap }
        private State _state = State.Waiting;
        private int _next = next, _start, _done;

        internal int Done => _done;

        /// <summary>The only event that can come at <paramref name="tick"/>, or -1, and then those that can are marked in <paramref name="allowed"/>.</summary>
        internal int Only(int tick, bool[] allowed)
        {
            Array.Clear(allowed);
            int ahead = _next - tick;
            bool inFrame = ahead is >= 0 and < 4;
            switch (_state)
            {
                case State.WordLength:
                    allowed.AsSpan(Events.Ticks + (_done == 0 ? 8 : 1)).Fill(true);
                    return -1;
                case State.Gap:
                    bool last = _done == words;
                    for (int ticks = 1; ticks <= 100; ticks++) allowed[Events.Ticks + ticks] = !last || (_next + ticks) % 4 == 0;
                    if (last) allowed[Events.End] = ahead == 0;
                    else if (inFrame) allowed[Events.WordStart + ahead] = true;
                    return -1;
                default:
                    if (inFrame) return _state == State.LastGap ? Events.End : (_state == State.Waiting ? Events.WordStart : Events.WordEnd) + ahead;
                    allowed[Events.Frame] = true;
                    return -1;
            }
        }

        internal void Happened(int id, int tick)
        {
            if (id < Events.WordEnd) (_start, _state) = (tick + id - Events.WordStart, State.WordLength);
            else if (id < Events.Ticks) (_done, _state) = (_done + 1, State.Gap);
            else if (_state == State.Gap) (_next, _state) = (_next + id - Events.Ticks, _done == words ? State.LastGap : State.Waiting);
            else (_next, _state) = (_start + id - Events.Ticks, State.Speaking);
        }
    }

    /// <summary>
    /// Says a text in a voice. Returns its frames, [count, 96], and how many ticks at their start belong to the voice's own recording; nothing when the speech did not end within <paramref name="longest"/> frames.
    /// </summary>
    /// <param name="text">The ids of <see cref="NeuTtsMiniText.Prompt"/>.</param>
    /// <param name="words">The number of words in the new part of it.</param>
    /// <param name="voice">The frames of the voice's recording, in the network's 96 values.</param>
    /// <param name="events">What was written for that recording, with -1 for a frame.</param>
    internal (float[] Frames, int Early)? Say(int[] text, int words, float[] voice, ReadOnlySpan<int> events, ulong seed, int longest, CancellationToken cancellation = default)
    {
        var draws = new Draws(seed);
        Memory full = new(), textOnly = new();
        float[] plain = Read([.. text.Select(Input.Of), Input.Begin], [full, textOnly], alike: true);
        Input frame(int i) => Input.Of(voice.AsMemory(i * FrameSize, FrameSize));

        int end = events.Length;
        while (end > 0 && events[end - 1] is < Events.WordEnd or >= Events.Ticks) end--;
        if (end == 0) throw new InvalidDataException("NeuTTS Mini: the voice's recording has no last word.");
        int used = 0;
        var recording = new Input[end];
        for (int i = 0; i < end; i++) recording[i] = events[i] < 0 ? frame(used++) : Input.Of(Events.FirstToken + events[i]);
        float[] guided = Guide(Read(recording, [full]), plain);


        // A pause after the recording's last word, as long as the network likes.
        var allowed = new bool[Events.Count];
        Array.Fill(allowed, true);
        int gap = Draw(draws, guided, allowed, Events.Ticks) - Events.Ticks;
        int begin = 4 * used + events[end - 1] - Events.WordEnd + gap, kept = Math.Min(voice.Length / FrameSize, begin / 4), early = begin - 4 * kept;
        guided = Guide(Read([Input.Of(Events.FirstToken + Events.Ticks + gap), .. Enumerable.Range(used, Math.Max(0, kept - used)).Select(frame)], [full]), plain);

        var clock = new Clock(words, early);
        var frames = new List<float>();
        var noise = new float[FrameSize];
        Memory[] both = [full, textOnly];
        for (int written = 0, step = 0; step <= 4 * longest; step++)
        {
            cancellation.ThrowIfCancellationRequested();
            draws.Noise(noise); // also where no frame follows, as the makers do

            int id = clock.Only(4 * written, allowed);
            if (id < 0) id = Draw(draws, guided, allowed);
            if (id == Events.End) return ([.. frames], early);
            Input next;
            if (id == Events.Frame)
            {
                float[] made = _flow.Sample(guided, noise);
                frames.AddRange(made);
                if (++written == longest) return null;
                next = Input.Of(made);
            }
            else
            {
                clock.Happened(id, 4 * written);
                next = Input.Of(Events.FirstToken + id);
            }
            // What has to come next needs no answer from the network, so both are read together.
            int forced = clock.Only(4 * written, allowed);
            if (forced == Events.End) return ([.. frames], early);
            if (forced >= 0)
            {
                step++;
                draws.Noise(noise);
                clock.Happened(forced, 4 * written);
            }
            float[] said = Read(forced < 0 ? [next] : [next, Input.Of(Events.FirstToken + forced)], both);
            guided = Guide(said.AsSpan(0, Said), said.AsSpan(Said));
        }
        return null;
    }

    private static float[] Guide(ReadOnlySpan<float> voiced, ReadOnlySpan<float> plain)
    {
        var guided = new float[Said];
        for (int i = 0; i < Said; i++) guided[i] = voiced[i] + 0.3f * (voiced[i] - plain[i]);
        return guided;
    }

    private int Draw(Draws draws, float[] said, bool[] allowed, int first = 0)
    {
        var scores = new float[Events.Count];
        _events.ApplyRows(said, scores, 1);
        int best = -1;
        float most = float.NegativeInfinity;
        for (int i = first; i < Events.Count; i++)
        {
            float luck = draws.Luck();
            if (!allowed[i] || !(scores[i] + _eventBias[i] + luck > most)) continue;
            (most, best) = (scores[i] + _eventBias[i] + luck, i);
        }
        return best >= 0 ? best : throw new InvalidOperationException("NeuTTS Mini: nothing can come next.");
    }

    /// <summary>
    /// Where the words of a recording are: for every frame, how much the two heads that follow the text look at each of its pieces. [frames, pieces]
    /// </summary>
    internal float[] Follow(int[] text, float[] frames)
    {
        int count = frames.Length / FrameSize, pieces = text.Length - 1, first = text.Length + 1, rows = first + count;
        var looks = new float[count * pieces];
        var memory = new Memory();
        Read([.. text.Select(Input.Of), Input.Begin, .. Enumerable.Range(0, count).Select(i => Input.Of(frames.AsMemory(i * FrameSize, FrameSize)))], [memory], watch: (turn, queries) =>
        {
            int head = turn switch { 3 => 4, 5 => 2, _ => -1 };
            if (head < 0) return;
            var keys = memory.Layers[turn].Keys(head);
            var scores = new float[rows];
            for (int i = 0; i < count; i++)
            {
                int seen = first + i + 1;
                var query = queries.AsSpan((first + i) * Dim + head * HeadDim, HeadDim);
                for (int j = 0; j < seen; j++) scores[j] = TensorPrimitives.Dot(query, keys.Slice(j * HeadDim, HeadDim)) / 8f;
                DenseKernels.SoftmaxInPlace(scores.AsSpan(0, seen));
                for (int j = 0; j < pieces; j++) looks[i * pieces + j] += 0.5f * scores[1 + j];
            }
        });
        return looks;
    }

    /// <summary>The makers' random numbers, from two runs of MT19937-64, so that the same seed says the same as their program.</summary>
    private sealed class Draws(ulong seed)
    {
        private readonly Mersenne64 _noise = new(seed), _luck = new(seed ^ 0x9e3779b97f4a7c15UL);

        internal void Noise(Span<float> x)
        {
            float width = (float)Math.Sqrt(0.3);
            for (int i = 0; i < x.Length; i += 2)
            {
                float a, b, r;
                do
                {
                    a = _noise.Next() * (1f / (1UL << 63)) - 1f;
                    b = _noise.Next() * (1f / (1UL << 63)) - 1f;
                    r = a * a + b * b;
                }
                while (r is 0f or > 1f);
                float scale = MathF.Sqrt(-2f * MathF.Log(r) / r);
                (x[i], x[i + 1]) = (a * scale * width, b * scale * width);
            }
        }

        /// <summary>What to add to a score so that the highest sum is a fair draw.</summary>
        internal float Luck()
        {
            float draw;
            do draw = -MathF.Log(1f - _luck.Next() * (0.5f / (1UL << 63)));
            while (draw == 0f);
            return -MathF.Log(draw);
        }
    }

    /// <summary>Turns noise into a frame in four steps.</summary>
    private sealed class Flow
    {
        private const int Steps = 4, Blocks = 4;
        private readonly Affine _in, _condition, _lastChange, _out;
        private readonly (Norm Norm, Affine Change, Affine Up, Affine Down)[] _blocks;
        private readonly float[] _times;

        internal Flow(Func<string, Affine> affine, Func<string, float[]> vector)
        {
            (_in, _condition, _lastChange, _out) = (affine("inp"), affine("cond"), affine("fada.1"), affine("out"));
            _blocks = [.. Enumerable.Range(0, Blocks).Select(i => (new Norm(vector($"blocks.{i}.ln.weight"), vector($"blocks.{i}.ln.bias")), affine($"blocks.{i}.ada.1"), affine($"blocks.{i}.mlp.0"), affine($"blocks.{i}.mlp.2")))];

            // What the network knows about the four times never changes.
            float[] frequencies = vector("times.0.freq"), alpha = vector("times.0.mlp.3.alpha"), waves = new float[Steps * 2 * frequencies.Length];
            for (int s = 0; s < Steps; s++)
                for (int i = 0; i < frequencies.Length; i++)
                    (waves[s * 2 * frequencies.Length + frequencies.Length + i], waves[s * 2 * frequencies.Length + i]) = MathF.SinCos(s / (float)Steps * frequencies[i]);
            float[] hidden = Apply(affine("times.0.mlp.0"), waves, Steps);
            SimdKernels.SiluInPlace(hidden.AsSpan());
            _times = Apply(affine("times.0.mlp.2"), hidden, Steps);
            for (int s = 0; s < Steps; s++)
            {
                var row = _times.AsSpan(s * Dim, Dim);
                float mean = TensorPrimitives.Sum(row) / Dim, spread = 0f;
                foreach (float v in row) spread += (v - mean) * (v - mean);
                TensorPrimitives.Multiply(row, alpha, row);
                TensorPrimitives.Divide(row, MathF.Sqrt(spread / (Dim - 1) + 1e-5f), row);
            }
        }

        internal float[] Sample(float[] said, float[] noise)
        {
            float[] condition = Apply(_condition, said, 1), known = new float[Steps * Dim];
            for (int s = 0; s < Steps; s++) TensorPrimitives.Add(_times.AsSpan(s * Dim, Dim), condition, known.AsSpan(s * Dim, Dim));
            SimdKernels.SiluInPlace(known.AsSpan());
            var changes = _blocks.Select(block => Apply(block.Change, known, Steps)).ToArray();
            float[] lastChange = Apply(_lastChange, known, Steps), x = [.. noise], normed = new float[Dim];
            for (int s = 0; s < Steps; s++)
            {
                float[] h = Apply(_in, x, 1);
                for (int b = 0; b < Blocks; b++)
                {
                    var (norm, _, up, down) = _blocks[b];
                    var change = changes[b].AsSpan(s * 3 * Dim, 3 * Dim);
                    RowKernels.LayerNormRows(h, normed, 1, Dim, norm.Weight, norm.Bias, 1e-6f);
                    ScaleAndShift(normed, change.Slice(Dim, Dim), change[..Dim]);
                    float[] hidden = Apply(up, normed, 1);
                    SimdKernels.SiluInPlace(hidden.AsSpan());
                    hidden = Apply(down, hidden, 1);
                    TensorPrimitives.MultiplyAdd(hidden, change[(2 * Dim)..], h, h);
                }
                RowKernels.LayerNormRows(h, normed, 1, Dim, s_ones, s_zeros, 1e-6f);
                ScaleAndShift(normed, lastChange.AsSpan(s * 2 * Dim + Dim, Dim), lastChange.AsSpan(s * 2 * Dim, Dim));
                TensorPrimitives.MultiplyAdd(Apply(_out, normed, 1), 1f / Steps, x, x);
            }
            return x;
        }

        private static readonly float[] s_ones = [.. Enumerable.Repeat(1f, Dim)], s_zeros = new float[Dim];

        private static void ScaleAndShift(Span<float> x, ReadOnlySpan<float> scale, ReadOnlySpan<float> shift)
        {
            TensorPrimitives.MultiplyAdd(x, scale, x, x);
            TensorPrimitives.Add(x, shift, x);
        }

        private static float[] Apply(Affine layer, float[] x, int rows)
        {
            var y = new float[rows * layer.Weight.OutDim];
            layer.Weight.ApplyRows(x, y, rows);
            CodecTransformerKernels.AddToRows(y, layer.Bias, rows);
            return y;
        }
    }
}
