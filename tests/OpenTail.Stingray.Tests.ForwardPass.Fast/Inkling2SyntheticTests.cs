using System.Text;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// <see cref="Inkling2ForwardPass"/> on a small made-up model with every part of the real one: window and full layers, a loop of three passes, blocks of two layers.
/// What these check is the pass against itself (chunks, pages, saved points) and small parts by hand; the numbers of the whole are checked against llama.cpp on the
/// real file (docs/2-coverage/2026-12-26-inkling2-port-plan.md).
/// </summary>
public sealed class Inkling2SyntheticTests : IDisposable
{
    private const int Layers = 8, Width = 32, Heads = 4, KvHeads = 2, HeadDim = 8, Experts = 4, Inter = 32, Vocab = 24, PaddedVocab = 32, Rel = 3, Extent = 5, Taps = 4, Rank = 6;
    private static readonly bool[] s_windowed = [true, false, true, true, true, false, true, false];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "inkling2_" + Guid.NewGuid().ToString("N"));

    public Inkling2SyntheticTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); }
        catch (IOException) { }
    }

    [Theory]
    [InlineData(4, 40)]     // the window is shorter than the prompt
    [InlineData(300, 700)]  // chunks and pages of 256 are crossed, and pages behind the window are freed
    public void APromptInChunks_GivesTheSameAsTokenByToken(int window, int length)
    {
        using var model = GgufModel.Open(Build(window));
        int[] tokens = Tokens(length);
        using var chunked = new Inkling2ForwardPass(model, 1024);
        using var single = new Inkling2ForwardPass(model, 1024);
        float[] expected = [];
        for (int i = 0; i < length; i++) expected = single.Forward(tokens[i], i).ToArray();
        AssertClose(expected, chunked.Prefill(tokens).ToArray());
    }

    [Fact]
    public void GoingBackToASavedPoint_RepeatsTheSameNumbers()
    {
        using var model = GgufModel.Open(Build(window: 300));
        int[] tokens = Tokens(900);
        using var pass = new Inkling2ForwardPass(model, 1024);
        pass.Prefill(tokens[..350]);
        pass.CaptureSnapshot();
        pass.Prefill(tokens[350..400], 350);
        pass.CaptureContinuationSnapshot();
        float[] expected = pass.Prefill(tokens[400..420], 400).ToArray();
        pass.Prefill(tokens[420..], 420); // far enough that the window has left the saved points behind

        pass.TruncateTo(400);
        AssertClose(expected, pass.Prefill(tokens[400..420], 400).ToArray());
        pass.TruncateTo(350);
        Assert.Equal(-1, pass.ContinuationSnapshotLength);
        pass.Prefill(tokens[350..400], 350);
        AssertClose(expected, pass.Prefill(tokens[400..420], 400).ToArray());

        Assert.Throws<NotSupportedException>(() => pass.TruncateTo(100));
        pass.TruncateTo(0);
        Assert.Throws<InvalidOperationException>(() => pass.Forward(1, 5));
        AssertClose(expected, pass.Prefill(tokens[..420]).ToArray());
    }

    [Fact]
    public void EveryPartOfTheModel_ChangesTheResult()
    {
        // A tensor that is read but never used would leave the logits as they are.
        int[] tokens = Tokens(12);
        float[] Run(string? changed)
        {
            using var model = GgufModel.Open(Build(window: 4, changed));
            using var pass = new Inkling2ForwardPass(model, 64);
            return pass.Prefill(tokens).ToArray();
        }
        float[] plain = Run(null);
        string[] parts =
        [
            "token_embd_norm", "output_res_query", "output_norm", "blk.1.attn_q_inp_norm", "blk.1.attn_k_inp_norm", "blk.1.attn_v_inp_norm", "blk.1.attn_k_conv_proj", "blk.1.attn_v_conv_proj",
            "blk.0.attn_norm", "blk.0.attn_q_clip", "blk.0.attn_rel_clip", "blk.0.attn_rel_bias", "blk.0.attn_sink_proj", "blk.0.attn_gate", "blk.0.attn_k_conv.", "blk.0.attn_v_conv.",
            "blk.0.attn_post_conv", "blk.0.ffn_post_conv", "blk.0.ffn_res_query", "blk.2.attn_res_query", "blk.3.loop_msg_query", "blk.3.loop_q_ctrl_gain", "blk.3.loop_k_ctrl_gain",
            "blk.3.loop_v_ctrl_gain", "blk.3.loop_ffn_ctrl_gain", "blk.3.loop_ffn_ctrl_forget", "blk.3.loop_ffn_ctrl_down", "blk.7.ffn_down_exps",
        ];
        foreach (string part in parts)
        {
            float[] other = Run(part);
            Assert.True(plain.Zip(other).Any(p => Math.Abs(p.First - p.Second) > 1e-6f), $"'{part}' has no effect on the result.");
        }
    }

    [Fact]
    public void TheWindow_SeesDistancesBelowItsSize()
    {
        // Only window layers, no loop: the first token can reach the last one through the convolutions and layers, so one layer is enough of a model here.
        using var model = GgufModel.Open(Build(window: 6, layers: 1));
        using var pass = new Inkling2ForwardPass(model, 64);
        // Convolutions of keys and values reach 3 back: token 0 is in the keys of positions 0 to 3, and the last convolutions add 2 times 3 more.
        int[] tokens = Tokens(18), other = [.. tokens];
        other[0] = (other[0] + 1) % Vocab;
        float[] at17 = pass.Prefill(tokens).ToArray();
        pass.TruncateTo(0);
        Assert.Equal(at17, pass.Prefill(other).ToArray());          // 17 - 3 - 6 = 8 > 0 + window - 1 reach is over
        pass.TruncateTo(0);
        float[] at13 = pass.Prefill(tokens[..14]).ToArray();
        pass.TruncateTo(0);
        Assert.NotEqual(at13, pass.Prefill(other[..14]).ToArray()); // 13 = 3 (keys) + 5 (window) + 3 + 3 - 1: the farthest position that still feels token 0
    }

    [Fact]
    public void Clip_ShortensOnlyLongVectors()
    {
        float[] x = [3f, 4f];
        Inkling2ForwardPass.Clip(x, 10f, 1f);
        Assert.Equal([3f, 4f], x);
        Inkling2ForwardPass.Clip(x, 2.5f, 2f);
        Assert.Equal(3f, x[0], 5);
        Assert.Equal(4f, x[1], 5);
    }

    [Fact]
    public void Route_ChoosesWithTheBias_AndWeighsWithoutIt()
    {
        float[] logits = [0f, MathF.Log(3f), -MathF.Log(3f), 0f]; // sigmoid: 0.5, 0.75, 0.25, 0.5
        var chosen = new int[2];
        var weights = new float[2];
        Inkling2ForwardPass.Route(logits, [0f, 0f, 10f, 0f], 8f, chosen, weights);
        Assert.Equal([2, 1], chosen);
        Assert.Equal(2f, weights[0], 5); // 0.25 / (0.25 + 0.75) * 8
        Assert.Equal(6f, weights[1], 5);
    }

    [Fact]
    public void Situ_FollowsItsFormula()
    {
        float[] gate = [0.5f, -2f, 9f], up = [1f, -30f, 60f], scratch = new float[3];
        float[] expected = [.. gate.Zip(up).Select(p => 4f * MathF.Tanh(p.First / 4f) / (1f + MathF.Exp(-p.First)) * 25f * MathF.Tanh(p.Second / 25f))];
        Inkling2ForwardPass.Situ(gate, up, scratch, 4f, 25f);
        for (int i = 0; i < 3; i++) Assert.Equal(expected[i], gate[i], 4);
    }

    private static int[] Tokens(int count)
    {
        var random = new Random(7);
        return [.. Enumerable.Range(0, count).Select(_ => random.Next(Vocab))];
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < 2e-4f, $"logit {i}: {expected[i]} and {actual[i]}");
    }

    /// <summary>Writes the model; the tensor whose name starts with <paramref name="changed"/> gets other numbers.</summary>
    private string Build(int window, string? changed = null, int layers = Layers)
    {
        string path = Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".gguf");
        var random = new Random(1234);
        var tensors = new List<(string Name, long[] Dims, float[] Data)>();
        void Add(string name, float scale, float middle, params long[] dims)
        {
            var data = new float[dims.Aggregate(1L, (a, b) => a * b)];
            for (int i = 0; i < data.Length; i++) data[i] = middle + (float)(random.NextDouble() * 2 - 1) * scale;
            if (changed is not null && name.StartsWith(changed, StringComparison.Ordinal))
                for (int i = 0; i < data.Length; i++) data[i] = data[i] * 0.5f + (i % 3 - 1) * 0.3f;
            tensors.Add((name, dims, data));
        }

        const int kv = KvHeads * HeadDim, qw = Heads * HeadDim;
        bool loops = layers == Layers;
        Add("token_embd.weight", 1f, 0f, Width, PaddedVocab);
        Add("token_embd_norm.weight", 0.2f, 1f, Width);
        Add("output.weight", 0.4f, 0f, Width, PaddedVocab);
        Add("output_norm.weight", 0.2f, 1f, Width);
        Add("output_res_query.weight", 1f, 0f, Width);
        for (int l = 0; l < layers; l++)
        {
            string p = $"blk.{l}.";
            bool windowed = !loops || s_windowed[l];
            Add(p + "attn_q.weight", 0.4f, 0f, Width, qw);
            Add(p + "attn_k.weight", 0.4f, 0f, Width, kv);
            Add(p + "attn_v.weight", 0.4f, 0f, Width, kv);
            Add(p + "attn_output.weight", 0.4f, 0f, qw, Width);
            Add(p + "attn_gate.weight", 0.4f, 0f, Width, qw);
            Add(p + "attn_rel.weight", 0.4f, 0f, Width, Rel * Heads);
            Add(p + "attn_sink_proj.weight", 0.2f, 0f, Width, Heads);
            Add(p + "attn_q_clip.weight", 0.3f, 1f, HeadDim, Heads);
            Add(p + "attn_rel_clip.weight", 0.3f, 1f, Rel, Heads);
            Add(p + "attn_rel_bias.weight", 0.5f, 0f, Rel, windowed ? window : Extent);
            Add(p + "attn_k_conv.weight", 0.5f, 0f, Taps, kv);
            Add(p + "attn_v_conv.weight", 0.5f, 0f, Taps, kv);
            Add(p + "attn_post_conv.weight", 0.5f, 0f, Taps, Width);
            Add(p + "ffn_post_conv.weight", 0.5f, 0f, Taps, Width);
            if (windowed) Add(p + "attn_norm.weight", 0.2f, 1f, Width);
            else
            {
                foreach (string which in (string[])["q", "k", "v"]) Add($"{p}attn_{which}_inp_norm.weight", 0.2f, 1f, Width);
                Add(p + "attn_k_conv_proj.weight", 0.2f, 0f, Width, Taps * KvHeads);
                Add(p + "attn_v_conv_proj.weight", 0.2f, 0f, Width, Taps * KvHeads);
            }
            if (l > 0) Add(p + "attn_res_query.weight", 1f, 0f, windowed ? [Width] : [Width, 3]);
            Add(p + "ffn_res_query.weight", 1f, 0f, Width);
            Add(p + "ffn_norm.weight", 0.2f, 1f, Width);
            Add(p + "ffn_gate_inp.weight", 0.4f, 0f, Width, Experts);
            Add(p + "exp_probs_b.bias", 0.1f, 0f, Experts);
            Add(p + "ffn_gate_up_exps.weight", 0.4f, 0f, Width, 2 * Inter, Experts);
            Add(p + "ffn_down_exps.weight", 0.4f, 0f, Inter, Width, Experts);
            if (loops && l is >= 2 and < 6)
            {
                Add(p + "loop_msg_query.weight", 1f, 0f, Width, 4);
                foreach (string which in (string[])["q", "k", "v", "ffn"])
                {
                    Add($"{p}loop_{which}_ctrl_down.weight", 0.3f, 0f, 2 * Width, Rank);
                    Add($"{p}loop_{which}_ctrl_gain.weight", 0.3f, 0f, Rank, Width);
                    Add($"{p}loop_{which}_ctrl_forget.weight", 0.3f, 0f, Rank, Width);
                }
            }
        }

        const string a = "inkling2_loop.";
        var meta = new List<(string Key, object Value)>
        {
            ("general.architecture", "inkling2_loop"), (a + "block_count", (uint)layers), (a + "context_length", 4096u), (a + "embedding_length", (uint)Width),
            (a + "attention.head_count", (uint)Heads), (a + "attention.head_count_kv", (uint)KvHeads), (a + "attention.key_length", (uint)HeadDim),
            (a + "attention.layer_norm_rms_epsilon", 1e-6f), (a + "expert_count", (uint)Experts), (a + "expert_used_count", 2u), (a + "expert_feed_forward_length", (uint)Inter),
            (a + "vocab_size", (uint)PaddedVocab), (a + "vocab_size_unpadded", (uint)Vocab), (a + "attention.sliding_window", (uint)window),
            (a + "attention.sliding_window_pattern", loops ? s_windowed : [true]), (a + "shortconv.l_cache", (uint)Taps), (a + "expert_weights_scale", 2f),
            (a + "activation.situ_beta", 4f), (a + "activation.situ_linear_beta", 25f), (a + "attn_res.block_size", 2u), (a + "final_logit_softcapping", 30f),
            (a + "attention.relative_length", (uint)Rel), (a + "attention.relative_extent", (uint)Extent), (a + "attention.qk_clip", 3f), (a + "attention.relative_clip", 1.5f),
            (a + "attention.log_scale_floor", 16u), (a + "attention.log_scale_alpha", 0.1f),
        };
        if (loops) meta.AddRange([(a + "loop.start", 2u), (a + "loop.end", 6u), (a + "loop.count", 3u), (a + "loop.gate_rank", (uint)Rank)]);

        using var file = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var w = new BinaryWriter(file, Encoding.UTF8);
        void Text(string s)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)bytes.Length);
            w.Write(bytes);
        }
        w.Write(0x46554747u);
        w.Write(3u);
        w.Write((ulong)tensors.Count);
        w.Write((ulong)meta.Count);
        foreach (var (key, value) in meta)
        {
            Text(key);
            switch (value)
            {
                case uint u: w.Write((uint)GgufValueType.UInt32); w.Write(u); break;
                case float f: w.Write((uint)GgufValueType.Float32); w.Write(f); break;
                case string s: w.Write((uint)GgufValueType.String); Text(s); break;
                case bool[] flags:
                    w.Write((uint)GgufValueType.Array);
                    w.Write((uint)GgufValueType.Bool);
                    w.Write((ulong)flags.Length);
                    foreach (bool flag in flags) w.Write(flag);
                    break;
                default: throw new NotSupportedException(value.GetType().Name);
            }
        }
        long offset = 0;
        foreach (var (name, dims, data) in tensors)
        {
            Text(name);
            w.Write((uint)dims.Length);
            foreach (long d in dims) w.Write((ulong)d);
            w.Write(0u);
            w.Write((ulong)offset);
            offset = (offset + data.Length * sizeof(float) + 31) / 32 * 32;
        }
        void Align()
        {
            while (file.Position % 32 != 0) w.Write((byte)0);
        }
        Align();
        foreach (var (_, _, data) in tensors)
        {
            foreach (float v in data) w.Write(v);
            w.Flush();
            Align();
        }
        return path;
    }
}
