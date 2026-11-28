using System.Text;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// The flint sliding window (step 9), through the flint descriptor's semantics on a one-layer synthetic model (no checkpoint). With a
/// window of 4, the last position of an 8-token sequence sees keys 4 to 7 only, so changing tokens 0 to 3 must leave its logits
/// unchanged. With the layer marked full attention, the same change must alter them.
/// </summary>
public sealed class FlintWindowMaskTests : IDisposable
{
    private const int Hidden = 32, Heads = 4, KvHeads = 2, HeadDim = 8, Ffn = 48, Vocab = 16, Context = 64, Window = 4;
    private static readonly int KvDim = KvHeads * HeadDim;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "flint_window_" + Guid.NewGuid().ToString("N"));

    public FlintWindowMaskTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); }
        catch (IOException) { }
    }

    [Fact]
    public void SlidingLayer_IgnoresKeysOutsideTheWindow()
    {
        string path = Build("sliding.gguf", slidingPattern: [true]);
        float[] a = LastLogits(path, [1, 2, 3, 4, 5, 6, 7, 8]);
        float[] b = LastLogits(path, [9, 9, 9, 9, 5, 6, 7, 8]);
        float maxDiff = 0f;
        for (int i = 0; i < Vocab; i++) maxDiff = MathF.Max(maxDiff, MathF.Abs(a[i] - b[i]));
        Assert.True(maxDiff < 1e-5f, $"keys 0 to 3 are outside the window of {Window}; logits differed by {maxDiff}");
    }

    [Fact]
    public void SlidingLayer_BoundaryIsWindowMinusOne()
    {
        // Query 7 with a window of 4: the key at distance 3 (position 4) is visible, the key at distance 4 (position 3) is masked.
        string path = Build("boundary.gguf", slidingPattern: [true]);
        float[] baseline = LastLogits(path, [1, 2, 3, 4, 5, 6, 7, 8]);
        float[] distance4 = LastLogits(path, [1, 2, 3, 9, 5, 6, 7, 8]);
        float[] distance3 = LastLogits(path, [1, 2, 3, 4, 9, 6, 7, 8]);
        float masked = 0f, visible = 0f;
        for (int i = 0; i < Vocab; i++)
        {
            masked = MathF.Max(masked, MathF.Abs(baseline[i] - distance4[i]));
            visible = MathF.Max(visible, MathF.Abs(baseline[i] - distance3[i]));
        }
        Assert.True(masked < 1e-5f, $"the key at distance {Window} must be masked; logits differed by {masked}");
        Assert.True(visible > 1e-3f, $"the key at distance {Window - 1} must be visible; logits differed by only {visible}");
    }

    [Fact]
    public void FullAttentionLayer_SeesTheEarlierKeys()
    {
        string path = Build("full.gguf", slidingPattern: [false]);
        float[] a = LastLogits(path, [1, 2, 3, 4, 5, 6, 7, 8]);
        float[] b = LastLogits(path, [9, 9, 9, 9, 5, 6, 7, 8]);
        float maxDiff = 0f;
        for (int i = 0; i < Vocab; i++) maxDiff = MathF.Max(maxDiff, MathF.Abs(a[i] - b[i]));
        Assert.True(maxDiff > 1e-3f, $"a full-attention layer should see keys 0 to 3; logits differed by only {maxDiff}");
    }

    private static float[] LastLogits(string path, int[] tokens)
    {
        using var model = GgufModel.Open(path);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model.Metadata);
        using var backend = new CpuBackend();
        using var fwd = new Engine.ForwardPass(model, backend, hp);
        float[] last = [];
        for (int i = 0; i < tokens.Length; i++) last = fwd.Forward(tokens[i], i).ToArray();
        return last;
    }

    private string Build(string name, bool[] slidingPattern)
    {
        string path = Path.Combine(_dir, name);
        var rnd = new Random(77);
        float[] Rand(int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1) * scale).ToArray();
        float[] Ones(int n) => Enumerable.Repeat(1f, n).ToArray();

        var tensors = new List<(string Name, long[] Dims, float[] Data)>
        {
            ("token_embd.weight", [Hidden, Vocab], Rand(Vocab * Hidden, 0.2f)),
            ("output_norm.weight", [Hidden], Ones(Hidden)),
            ("output.weight", [Hidden, Vocab], Rand(Vocab * Hidden, 0.2f)),
            ("blk.0.attn_norm.weight", [Hidden], Ones(Hidden)),
            ("blk.0.attn_q.weight", [Hidden, Hidden], Rand(Hidden * Hidden, 0.15f)),
            ("blk.0.attn_k.weight", [Hidden, KvDim], Rand(KvDim * Hidden, 0.15f)),
            ("blk.0.attn_v.weight", [Hidden, KvDim], Rand(KvDim * Hidden, 0.15f)),
            ("blk.0.attn_output.weight", [Hidden, Hidden], Rand(Hidden * Hidden, 0.15f)),
            ("blk.0.ffn_norm.weight", [Hidden], Ones(Hidden)),
            ("blk.0.ffn_gate.weight", [Hidden, Ffn], Rand(Ffn * Hidden, 0.15f)),
            ("blk.0.ffn_up.weight", [Hidden, Ffn], Rand(Ffn * Hidden, 0.15f)),
            ("blk.0.ffn_down.weight", [Ffn, Hidden], Rand(Hidden * Ffn, 0.15f)),
        };

        var meta = new List<(string Key, GgufValueType Type, object Value)>
        {
            ("general.architecture", GgufValueType.String, "flint"),
            ("flint.block_count", GgufValueType.UInt32, 1u),
            ("flint.leading_dense_block_count", GgufValueType.UInt32, 1u),
            ("flint.embedding_length", GgufValueType.UInt32, (uint)Hidden),
            ("flint.feed_forward_length", GgufValueType.UInt32, (uint)Ffn),
            ("flint.attention.head_count", GgufValueType.UInt32, (uint)Heads),
            ("flint.attention.head_count_kv", GgufValueType.UInt32, (uint)KvHeads),
            ("flint.attention.key_length", GgufValueType.UInt32, (uint)HeadDim),
            ("flint.attention.value_length", GgufValueType.UInt32, (uint)HeadDim),
            ("flint.attention.sliding_window", GgufValueType.UInt32, (uint)Window),
            ("flint.attention.sliding_window_pattern", GgufValueType.Array, slidingPattern.Cast<object>().ToArray()),
            ("flint.context_length", GgufValueType.UInt32, (uint)Context),
            ("flint.vocab_size", GgufValueType.UInt32, (uint)Vocab),
            ("flint.rope.dimension_count", GgufValueType.UInt32, (uint)HeadDim),
            ("flint.rope.freq_base", GgufValueType.Float32, 10000f),
            ("flint.attention.layer_norm_rms_epsilon", GgufValueType.Float32, 1e-6f),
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
                case GgufValueType.Array:
                    var items = (object[])value;
                    w.Write((uint)GgufValueType.Bool);
                    w.Write((ulong)items.Length);
                    foreach (var item in items) w.Write((bool)item ? (byte)1 : (byte)0);
                    break;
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
