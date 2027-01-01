using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// The learned attention sinks (flint, step 6) through the generic CPU forward pass, on a tiny synthetic llama-family model (no
/// checkpoint). A sink of -1e4 must reproduce the model without sinks; a sink of +1e4 must change the logits; batched prefill must
/// match sequential decode with the sinks present. The sink math itself is checked in SinkSoftmaxTests.
/// </summary>
public sealed class FlintSinkForwardTests : IDisposable
{
    private const int Layers = 2, Hidden = 32, Heads = 4, KvHeads = 2, HeadDim = 8, Ffn = 48, Vocab = 16, Context = 64;
    private static readonly int KvDim = KvHeads * HeadDim;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "flint_sink_fwd_" + Guid.NewGuid().ToString("N"));

    public FlintSinkForwardTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); }
        catch (IOException) { }
    }

    [Fact]
    public void SinkVeryNegative_ReproducesTheModelWithoutSinks()
    {
        string plain = Build("plain.gguf", sinkValue: null);
        string negative = Build("neg.gguf", sinkValue: -1e4f);
        float[] a = LastLogitsSequential(plain, [3, 7, 1, 9]);
        float[] b = LastLogitsSequential(negative, [3, 7, 1, 9]);
        for (int i = 0; i < Vocab; i++) Assert.Equal(a[i], b[i], 4);
    }

    [Fact]
    public void SkipOutputProjection_PreservesPrefillTapsAndExplicitLogits()
    {
        string path = Build("skip.gguf", sinkValue: null);
        using var model = GgufModel.Open(path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model.Metadata);
        using var backend = new CpuBackend();
        using var normal = new Engine.ForwardPass(model, backend, hp);
        using var skipped = new Engine.ForwardPass(model, backend, hp) { SkipOutputProjection = true };
        normal.EnableHiddenTaps([0, 1]);
        skipped.EnableHiddenTaps([0, 1]);
        int[] tokens = [3, 7, 1, 9];
        Assert.Equal(Vocab, normal.Prefill(tokens).Length);
        Assert.True(skipped.Prefill(tokens).IsEmpty);
        for (int i = 0; i < tokens.Length; i++)
            Assert.Equal(normal.HiddenTapsAt(i).ToArray(), skipped.HiddenTapsAt(i).ToArray());
        using var explicitLogits = new Engine.ForwardPass(model, backend, hp) { SkipOutputProjection = true };
        int count = 0;
        explicitLogits.PrefillWithPerPositionLogits(tokens, 0, (position, logits) =>
        {
            Assert.Equal(Vocab, logits.Length);
            Assert.Equal(count++, position);
        });
        Assert.Equal(tokens.Length, count);
    }

    /// <summary>With only some tokens scored, those have the scores of a whole run and the others cannot be chosen, in the prompt and in a step after it.</summary>
    [Theory]
    [InlineData(5, 11)]
    [InlineData(0, 3)]
    [InlineData(9, Vocab)]
    public void ScoredTokens_LeavesTheirScoresAsTheyAre(int from, int to)
    {
        using var model = GgufModel.Open(Build("some.gguf", sinkValue: null));
        var hp = ArchitectureModelResolver.ResolveHyperparams(model.Metadata);
        using var backend = new CpuBackend();
        using var all = new Engine.ForwardPass(model, backend, hp);
        using var some = new Engine.ForwardPass(model, backend, hp) { ScoredTokens = from..to };
        int[] tokens = [3, 7, 1, 9];
        Check(all.Prefill(tokens), some.Prefill(tokens));
        Check(all.Forward(2, tokens.Length), some.Forward(2, tokens.Length));
        Assert.Throws<ArgumentOutOfRangeException>(() => some.ScoredTokens = 0..(Vocab + 1));

        void Check(ReadOnlySpan<float> whole, ReadOnlySpan<float> part)
        {
            Assert.Equal(Vocab, part.Length);
            for (int i = 0; i < Vocab; i++)
                if (i >= from && i < to) Assert.Equal(whole[i], part[i], 1e-6f);   // rows are taken several at a time, and the grouping can move the last bit
                else Assert.Equal(float.NegativeInfinity, part[i]);
        }
    }

    /// <summary>Rows read in one go give the state of each, as one step after another does, and leave the cache ready for the next step.</summary>
    [Fact]
    public void PrefillEmbeddings_GivesTheStateOfEveryRow()
    {
        using var model = GgufModel.Open(Build("states.gguf", sinkValue: null));
        var hp = ArchitectureModelResolver.ResolveHyperparams(model.Metadata);
        using var backend = new CpuBackend();
        using var steps = new Engine.ForwardPass(model, backend, hp);
        using var together = new Engine.ForwardPass(model, backend, hp) { SkipOutputProjection = true };
        int[] tokens = [3, 7, 1, 9, 2];
        int rows = tokens.Length - 1;
        float[] embeddings = new float[rows * Hidden], states = new float[rows * Hidden];
        for (int i = 0; i < rows; i++) together.TokenEmbedding(tokens[i], embeddings.AsSpan(i * Hidden, Hidden));
        Assert.True(together.PrefillEmbeddings(embeddings, rows, 0, states).IsEmpty);
        for (int i = 0; i < rows; i++)
        {
            steps.Forward(tokens[i], i);
            for (int d = 0; d < Hidden; d++) Assert.Equal(steps.LastHidden[d], states[i * Hidden + d], 1e-4f);
        }
        steps.Forward(tokens[rows], rows);
        together.Forward(tokens[rows], rows);
        for (int d = 0; d < Hidden; d++) Assert.Equal(steps.LastHidden[d], together.LastHidden[d], 1e-4f);
        Assert.Throws<ArgumentException>(() => together.PrefillEmbeddings(embeddings, rows, 0, new float[Hidden]));
    }

    /// <summary>Two sequences that go on with the same row at the same place, as in guided speech, each get what they would get alone.</summary>
    [Fact]
    public void BatchForwardEmbeddings_GivesEachSequenceItsOwnScores()
    {
        using var model = GgufModel.Open(Build("pair.gguf", sinkValue: null));
        var hp = ArchitectureModelResolver.ResolveHyperparams(model.Metadata);
        using var backend = new CpuBackend();
        using var alone = new Engine.ForwardPass(model, backend, hp);
        using var pair = new Engine.ForwardPass(model, backend, hp);
        int[][] prompts = [[3, 7, 1], [5, 2, 8]];
        int[] next = [9, 4];
        using PagedKvCache first = pair.CreateCache(), second = pair.CreateCache();
        PagedKvCache[] caches = [first, second];
        for (int s = 0; s < 2; s++) pair.PrefillEmbeddingsWithCache(Rows(prompts[s]), 3, caches[s], 0);
        var together = new List<float[][]>();
        for (int i = 0; i < next.Length; i++) together.Add(pair.BatchForwardEmbeddings(Rows([next[i], next[i]]), [3 + i, 3 + i], caches));

        for (int s = 0; s < 2; s++)
        {
            alone.ResetCache();
            alone.PrefillEmbeddings(Rows(prompts[s]), 3, 0);
            for (int i = 0; i < next.Length; i++)
            {
                float[] expected = alone.ForwardEmbedding(Rows([next[i]]), 3 + i).ToArray();
                for (int v = 0; v < Vocab; v++) Assert.Equal(expected[v], together[i][s][v], 1e-4f);
            }
        }
        Assert.Throws<ArgumentException>(() => pair.BatchForwardEmbeddings(new float[Hidden], [5, 5], caches));

        float[] Rows(int[] tokens)
        {
            var rows = new float[tokens.Length * Hidden];
            for (int i = 0; i < tokens.Length; i++) pair.TokenEmbedding(tokens[i], rows.AsSpan(i * Hidden, Hidden));
            return rows;
        }
    }

    [Fact]
    public void SinkVeryLarge_ChangesTheLogits()
    {
        string plain = Build("plain2.gguf", sinkValue: null);
        string large = Build("big.gguf", sinkValue: 1e4f);
        float[] a = LastLogitsSequential(plain, [3, 7, 1, 9]);
        float[] b = LastLogitsSequential(large, [3, 7, 1, 9]);
        float maxDiff = 0f;
        for (int i = 0; i < Vocab; i++) maxDiff = MathF.Max(maxDiff, MathF.Abs(a[i] - b[i]));
        Assert.True(maxDiff > 1e-2f, $"a large sink should change the logits; max difference was {maxDiff}");
    }

    [Fact]
    public void Prefill_WithModerateSinks_MatchesSequentialDecode()
    {
        string path = Build("moderate.gguf", sinkValue: 0.7f);
        int[] prompt = [3, 7, 1, 9, 4, 12];
        float[] seq = LastLogitsSequential(path, prompt);
        using var model = GgufModel.Open(path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model.Metadata);
        using var backend = new CpuBackend();
        using var fwd = new Engine.ForwardPass(model, backend, hp);
        float[] batched = fwd.Prefill(prompt).ToArray();
        for (int i = 0; i < Vocab; i++) Assert.Equal(seq[i], batched[i], 4);
    }

    private float[] LastLogitsSequential(string path, int[] tokens)
    {
        using var model = GgufModel.Open(path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model.Metadata);
        using var backend = new CpuBackend();
        using var fwd = new Engine.ForwardPass(model, backend, hp);
        float[] last = [];
        for (int i = 0; i < tokens.Length; i++) last = fwd.Forward(tokens[i], i).ToArray();
        return last;
    }

    private string Build(string name, float? sinkValue)
    {
        string path = Path.Combine(_dir, name);
        var rnd = new Random(1234);
        float[] Rand(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1) * scale).ToArray();
        float[] Ones(int n) => Enumerable.Repeat(1f, n).ToArray();

        var tensors = new List<(string Name, long[] Dims, float[] Data)>
        {
            ("token_embd.weight", [Hidden, Vocab], Rand(Vocab * Hidden, 0.2f)),
            ("output_norm.weight", [Hidden], Ones(Hidden)),
            ("output.weight", [Hidden, Vocab], Rand(Vocab * Hidden, 0.2f)),
        };
        for (int l = 0; l < Layers; l++)
        {
            string p = $"blk.{l}.";
            tensors.Add((p + "attn_norm.weight", [Hidden], Ones(Hidden)));
            tensors.Add((p + "attn_q.weight", [Hidden, Hidden], Rand(Hidden * Hidden, 0.15f)));
            tensors.Add((p + "attn_k.weight", [Hidden, KvDim], Rand(KvDim * Hidden, 0.15f)));
            tensors.Add((p + "attn_v.weight", [Hidden, KvDim], Rand(KvDim * Hidden, 0.15f)));
            tensors.Add((p + "attn_output.weight", [Hidden, Hidden], Rand(Hidden * Hidden, 0.15f)));
            tensors.Add((p + "ffn_norm.weight", [Hidden], Ones(Hidden)));
            tensors.Add((p + "ffn_gate.weight", [Hidden, Ffn], Rand(Ffn * Hidden, 0.15f)));
            tensors.Add((p + "ffn_up.weight", [Hidden, Ffn], Rand(Ffn * Hidden, 0.15f)));
            tensors.Add((p + "ffn_down.weight", [Ffn, Hidden], Rand(Hidden * Ffn, 0.15f)));
            if (sinkValue is { } s)
                tensors.Add((p + "attn_sinks.weight", [Heads], Enumerable.Range(0, Heads).Select(h => s + 0.25f * h).ToArray()));
        }

        var meta = new List<(string Key, GgufValueType Type, object Value)>
        {
            ("general.architecture", GgufValueType.String, "llama"),
            ("llama.block_count", GgufValueType.UInt32, (uint)Layers),
            ("llama.embedding_length", GgufValueType.UInt32, (uint)Hidden),
            ("llama.feed_forward_length", GgufValueType.UInt32, (uint)Ffn),
            ("llama.attention.head_count", GgufValueType.UInt32, (uint)Heads),
            ("llama.attention.head_count_kv", GgufValueType.UInt32, (uint)KvHeads),
            ("llama.attention.key_length", GgufValueType.UInt32, (uint)HeadDim),
            ("llama.attention.value_length", GgufValueType.UInt32, (uint)HeadDim),
            ("llama.context_length", GgufValueType.UInt32, (uint)Context),
            ("llama.vocab_size", GgufValueType.UInt32, (uint)Vocab),
            ("llama.rope.dimension_count", GgufValueType.UInt32, (uint)HeadDim),
            ("llama.rope.freq_base", GgufValueType.Float32, 10000f),
            ("llama.attention.layer_norm_rms_epsilon", GgufValueType.Float32, 1e-6f),
        };

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var w = new BinaryWriter(fs, Encoding.UTF8);
        w.Write(0x46554747u);
        w.Write(3u);
        w.Write((ulong)tensors.Count);
        w.Write((ulong)meta.Count);
        foreach (var (key, type, value) in meta)
        {
            WriteString(w, key);
            w.Write((uint)type);
            switch (type)
            {
                case GgufValueType.UInt32: w.Write((uint)value); break;
                case GgufValueType.Float32: w.Write((float)value); break;
                case GgufValueType.String: WriteString(w, (string)value); break;
                default: throw new NotSupportedException(type.ToString());
            }
        }
        long offset = 0;
        var offsets = new List<long>();
        foreach (var t in tensors)
        {
            offset = (offset + 31) / 32 * 32;
            offsets.Add(offset);
            offset += t.Data.Length * sizeof(float);
        }
        for (int i = 0; i < tensors.Count; i++)
        {
            WriteString(w, tensors[i].Name);
            w.Write((uint)tensors[i].Dims.Length);
            foreach (var d in tensors[i].Dims) w.Write((ulong)d);
            w.Write(0u);
            w.Write((ulong)offsets[i]);
        }
        long pad = (32 - fs.Position % 32) % 32;
        for (long p = 0; p < pad; p++) w.Write((byte)0);
        long dataStart = fs.Position;
        for (int i = 0; i < tensors.Count; i++)
        {
            long want = dataStart + offsets[i];
            while (fs.Position < want) w.Write((byte)0);
            foreach (var v in tensors[i].Data) w.Write(v);
        }
        return path;
    }

    private static void WriteString(BinaryWriter w, string s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)b.Length);
        w.Write(b);
    }
}
