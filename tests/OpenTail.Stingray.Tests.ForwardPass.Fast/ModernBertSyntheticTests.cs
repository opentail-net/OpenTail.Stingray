using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine.Encoders;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// Synthetic checks for the <c>modern-bert</c> encoder (plan step 7) that need no checkpoint: the layer pattern, the GGUF routing,
/// and the symmetric sliding window's boundary. The model is two blocks in F32. Block 0 is full attention with zero QKV weights, so
/// it mixes nothing across tokens; block 1 is sliding with window 128, which masks keys more than 64 positions away. Query position
/// 0 therefore ignores a change at position 65 and sees a change at position 64. The control model with no window sees position 65.
/// The real-weight goldens are <c>ModernBertRerankGoldenTests</c> in <c>OpenTail.Stingray.Tests.Embeddings</c>.
/// </summary>
public sealed class ModernBertSyntheticTests : IDisposable
{
    private const int Hidden = 16, Heads = 2, Ffn = 8, Vocab = 32, Context = 128, Window = 128, SeqLen = 70;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "modernbert_synth_" + Guid.NewGuid().ToString("N"));

    public ModernBertSyntheticTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); }
        catch (IOException) { }
    }

    [Fact]
    public void LayerPattern_IsFullOnMultiplesOfThree()
    {
        var full = Enumerable.Range(0, 22).Where(il => !ModernBertEncoder.IsSlidingLayer(il, 3)).ToArray();
        Assert.Equal(new[] { 0, 3, 6, 9, 12, 15, 18, 21 }, full);
    }

    [Fact]
    public void GgufRouting_RecognisesModernBertOnly()
    {
        string modern = Path.Combine(_dir, "modern.gguf");
        string nomic = Path.Combine(_dir, "nomic.gguf");
        Build(modern, withWindow: true);
        Build(nomic, withWindow: true, architecture: "nomic-bert");
        Assert.True(EncoderPipelineFactory.IsGgufModernBert(modern));
        Assert.False(EncoderPipelineFactory.IsGgufModernBert(nomic));
        Assert.False(EncoderPipelineFactory.IsGgufGemmaEmbedding(modern));
    }

    [Fact]
    public void SlidingLayers_AreOnlyTheBlocksNotMultiplesOfThree()
    {
        string path = Path.Combine(_dir, "pattern.gguf");
        Build(path, withWindow: true);
        using var model = GgufModel.Open(path);
        using var enc = ModernBertEncoder.Load(model);
        Assert.False(enc.UsesSlidingWindow(0));
        Assert.True(enc.UsesSlidingWindow(1));
    }

    [Fact]
    public void SymmetricWindow_IgnoresAKeyAt65_AndSeesOneAt64()
    {
        string path = Path.Combine(_dir, "window.gguf");
        Build(path, withWindow: true);
        using var model = GgufModel.Open(path);
        using var enc = ModernBertEncoder.Load(model);

        int[] baseline = Ids();
        float[] q0 = Query0(enc, baseline);

        float maxAt65 = MaxDiff(q0, Query0(enc, Changed(baseline, 65)));
        float maxAt64 = MaxDiff(q0, Query0(enc, Changed(baseline, 64)));
        Assert.True(maxAt65 < 1e-6f, $"a key 65 positions away must be masked; query 0 moved by {maxAt65}");
        Assert.True(maxAt64 > 1e-4f, $"a key 64 positions away must be visible; query 0 moved by only {maxAt64}");
    }

    [Fact]
    public void NoWindow_KeyAt65IsSeen()
    {
        // The control: the same weights without a sliding window see position 65, so the masked result above is the window, not a dead input.
        string path = Path.Combine(_dir, "nowindow.gguf");
        Build(path, withWindow: false);
        using var model = GgufModel.Open(path);
        using var enc = ModernBertEncoder.Load(model);

        int[] baseline = Ids();
        float moved = MaxDiff(Query0(enc, baseline), Query0(enc, Changed(baseline, 65)));
        Assert.True(moved > 1e-4f, $"without a window, a key 65 positions away must be visible; query 0 moved by only {moved}");
    }

    private static int[] Ids() => Enumerable.Range(0, SeqLen).Select(i => (i * 7 + 3) % Vocab).ToArray();

    private static int[] Changed(int[] ids, int at)
    {
        var copy = (int[])ids.Clone();
        copy[at] = (copy[at] + 5) % Vocab;
        return copy;
    }

    private static float[] Query0(ModernBertEncoder enc, int[] ids)
    {
        var states = enc.FinalStates(ids, out int n);
        Assert.Equal(SeqLen, n);
        return states.AsSpan(0, Hidden).ToArray();
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        float max = 0f;
        for (int i = 0; i < a.Length; i++) max = MathF.Max(max, MathF.Abs(a[i] - b[i]));
        return max;
    }

    /// <summary>Writes a two-block modern-bert GGUF in F32. Block 0's QKV is zero so its attention is inert.</summary>
    private static void Build(string path, bool withWindow, string architecture = "modern-bert")
    {
        var rnd = new Random(1234);
        float[] Rand(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1) * scale).ToArray();
        float[] Ones(int n) => Enumerable.Repeat(1f, n).ToArray();
        float[] Zeros(int n) => new float[n];

        string a = architecture;
        var tensors = new List<(string Name, long[] Dims, float[] Data)>
        {
            ("token_embd.weight", [Hidden, Vocab], Rand(Vocab * Hidden, 0.5f)),
            ("token_embd_norm.weight", [Hidden], Ones(Hidden)),
            ("output_norm.weight", [Hidden], Ones(Hidden)),
            ("cls.weight", [Hidden, Hidden], Rand(Hidden * Hidden, 0.3f)),
            ("cls.norm.weight", [Hidden], Ones(Hidden)),
            ("cls.output.weight", [Hidden, 1], Rand(Hidden, 0.3f)),
            ("cls.output.bias", [1], Zeros(1)),
            // Block 0: no attn_norm (identity), zero QKV so attention contributes nothing.
            ("blk.0.attn_qkv.weight", [Hidden, 3 * Hidden], Zeros(3 * Hidden * Hidden)),
            ("blk.0.attn_output.weight", [Hidden, Hidden], Rand(Hidden * Hidden, 0.3f)),
            ("blk.0.ffn_norm.weight", [Hidden], Ones(Hidden)),
            ("blk.0.ffn_up.weight", [Hidden, 2 * Ffn], Rand(2 * Ffn * Hidden, 0.3f)),
            ("blk.0.ffn_down.weight", [Ffn, Hidden], Rand(Hidden * Ffn, 0.3f)),
            ("blk.1.attn_norm.weight", [Hidden], Ones(Hidden)),
            ("blk.1.attn_qkv.weight", [Hidden, 3 * Hidden], Rand(3 * Hidden * Hidden, 0.3f)),
            ("blk.1.attn_output.weight", [Hidden, Hidden], Rand(Hidden * Hidden, 0.3f)),
            ("blk.1.ffn_norm.weight", [Hidden], Ones(Hidden)),
            ("blk.1.ffn_up.weight", [Hidden, 2 * Ffn], Rand(2 * Ffn * Hidden, 0.3f)),
            ("blk.1.ffn_down.weight", [Ffn, Hidden], Rand(Hidden * Ffn, 0.3f)),
        };

        var meta = new List<(string Key, GgufValueType Type, object Value)>
        {
            ("general.architecture", GgufValueType.String, a),
            ($"{a}.block_count", GgufValueType.UInt32, 2u),
            ($"{a}.embedding_length", GgufValueType.UInt32, (uint)Hidden),
            ($"{a}.feed_forward_length", GgufValueType.UInt32, (uint)Ffn),
            ($"{a}.attention.head_count", GgufValueType.UInt32, (uint)Heads),
            ($"{a}.context_length", GgufValueType.UInt32, (uint)Context),
            ($"{a}.rope.freq_base", GgufValueType.Float32, 160000f),
            ($"{a}.rope.freq_base_swa", GgufValueType.Float32, 10000f),
        };
        if (withWindow) meta.Add(($"{a}.attention.sliding_window", GgufValueType.UInt32, (uint)Window));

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
            w.Write(0u); // F32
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
    }

    private static void WriteString(BinaryWriter w, string s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)b.Length);
        w.Write(b);
    }
}
