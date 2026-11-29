using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// Synthetic checks for the standalone <c>bitnet</c> pass (plan step 7, docs/2-coverage/2026-11-29-bitnet-port-plan.md). A tiny two-layer
/// F32 GGUF with random weights and random norm weights is written to a temp file. The pass's logits are compared with an independent
/// float64 implementation of the same graph (written here from llama.cpp 36d818e16 <c>src/models/bitnet.cpp</c>, not copied from the
/// pass), at every position through the KV cache, after a truncation, and through <c>Prefill</c>. Random norm weights make a misplaced
/// sub-norm change the logits. The real-weight golden is <c>admit-arch --golden</c> on Goldens/bitnet.golden.json, not this test.
/// </summary>
public sealed class BitNetSyntheticTests : IDisposable
{
    private const int Hidden = 8, Heads = 2, KvHeads = 2, Ffn = 12, Layers = 2, Vocab = 16, Context = 16;
    private const float Eps = 1e-5f, FreqBase = 10000f;
    private const double Tolerance = 1e-4;
    private static readonly int[] Tokens = [3, 7, 1, 12, 5, 9, 0, 14];

    private readonly string _dir = Directory.CreateTempSubdirectory("bitnet-synth-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    [Fact]
    public void Forward_MatchesTheOracleAtEveryPosition()
    {
        var tensors = MakeTensors();
        string path = Path.Combine(_dir, "bitnet-synthetic.gguf");
        WriteGguf(path, tensors);

        using var gguf = GgufModel.Open(path);
        using var pass = new BitNetForwardPass(gguf, Context);
        pass.ResetCache();
        for (int p = 0; p < Tokens.Length; p++)
        {
            var logits = pass.Forward(Tokens[p], p).ToArray();
            AssertClose(OracleLogits(tensors, Tokens[..(p + 1)]), logits, $"position {p}");
        }
    }

    [Fact]
    public void Prefill_EqualsTheOracleOfTheWholeSequence()
    {
        var tensors = MakeTensors();
        string path = Path.Combine(_dir, "bitnet-prefill.gguf");
        WriteGguf(path, tensors);

        using var gguf = GgufModel.Open(path);
        using var pass = new BitNetForwardPass(gguf, Context);
        pass.ResetCache();
        var logits = pass.Prefill(Tokens).ToArray();
        AssertClose(OracleLogits(tensors, Tokens), logits, "prefill of the whole sequence");
    }

    [Fact]
    public void TruncateTo_ThenForward_MatchesAFreshRunOfTheKeptPrefix()
    {
        var tensors = MakeTensors();
        string path = Path.Combine(_dir, "bitnet-truncate.gguf");
        WriteGguf(path, tensors);

        using var gguf = GgufModel.Open(path);
        using var pass = new BitNetForwardPass(gguf, Context);
        pass.ResetCache();
        pass.Prefill(Tokens);
        pass.TruncateTo(3);
        var logits = pass.Forward(14, 3).ToArray();
        AssertClose(OracleLogits(tensors, [3, 7, 1, 14]), logits, "after TruncateTo(3) and a new token");
    }

    [Fact]
    public void Forward_RejectsAPositionThatSkipsTheCache()
    {
        var tensors = MakeTensors();
        string path = Path.Combine(_dir, "bitnet-skip.gguf");
        WriteGguf(path, tensors);

        using var gguf = GgufModel.Open(path);
        using var pass = new BitNetForwardPass(gguf, Context);
        pass.ResetCache();
        Assert.Throws<InvalidOperationException>(() => pass.Forward(0, 2));
    }

    [Fact]
    public void Forward_F16Storage_MatchesTheOracleAtEveryPosition()
    {
        // The real checkpoint stores F16. The weights are rounded to F16 when made, so the oracle reads the stored values.
        var tensors = MakeTensors();
        string path = Path.Combine(_dir, "bitnet-f16.gguf");
        WriteGguf(path, tensors, f16: true);

        using var gguf = GgufModel.Open(path);
        using var pass = new BitNetForwardPass(gguf, Context);
        pass.ResetCache();
        for (int p = 0; p < Tokens.Length; p++)
            AssertClose(OracleLogits(tensors, Tokens[..(p + 1)]), pass.Forward(Tokens[p], p).ToArray(), $"F16 position {p}");
    }

    // ---- independent float64 oracle: llama.cpp 36d818e16 src/models/bitnet.cpp, written from the reference contract ----

    private static double[] OracleLogits(List<SyntheticTensor> t, int[] tokens)
    {
        SyntheticTensor Get(string name) => t.First(x => x.Name == name);
        float[] emb = Get("token_embd.weight").Data;
        int n = tokens.Length, hd = Hidden / Heads;

        var x = new double[n][];
        for (int p = 0; p < n; p++)
            x[p] = Enumerable.Range(0, Hidden).Select(c => (double)emb[tokens[p] * Hidden + c]).ToArray();

        for (int il = 0; il < Layers; il++)
        {
            string pre = $"blk.{il}.";
            var q = new double[n][];
            var k = new double[n][];
            var v = new double[n][];
            for (int p = 0; p < n; p++)
            {
                double[] h = Rms(x[p], Get(pre + "attn_norm.weight").Data);
                q[p] = MatVec(Get(pre + "attn_q.weight").Data, Hidden, Hidden, h);
                k[p] = MatVec(Get(pre + "attn_k.weight").Data, Hidden, Hidden, h);
                v[p] = MatVec(Get(pre + "attn_v.weight").Data, Hidden, Hidden, h);
                Rope(q[p], Heads, p);
                Rope(k[p], KvHeads, p);
            }

            var ctx = new double[n][];
            for (int p = 0; p < n; p++)
            {
                ctx[p] = new double[Hidden];
                for (int hh = 0; hh < Heads; hh++)
                {
                    int kvh = hh / (Heads / KvHeads);
                    var scores = new double[p + 1];
                    for (int j = 0; j <= p; j++)
                    {
                        double dot = 0;
                        for (int d = 0; d < hd; d++) dot += q[p][hh * hd + d] * k[j][kvh * hd + d];
                        scores[j] = dot / Math.Sqrt(hd);
                    }
                    double max = scores.Max();
                    double sum = 0;
                    for (int j = 0; j <= p; j++) { scores[j] = Math.Exp(scores[j] - max); sum += scores[j]; }
                    for (int j = 0; j <= p; j++)
                    {
                        double w = scores[j] / sum;
                        for (int d = 0; d < hd; d++) ctx[p][hh * hd + d] += w * v[j][kvh * hd + d];
                    }
                }
            }

            // attn_sub_norm sits between the attention context and the output projection.
            for (int p = 0; p < n; p++)
            {
                double[] ctxN = Rms(ctx[p], Get(pre + "attn_sub_norm.weight").Data);
                double[] attn = MatVec(Get(pre + "attn_output.weight").Data, Hidden, Hidden, ctxN);
                for (int c = 0; c < Hidden; c++) x[p][c] += attn[c];
            }

            for (int p = 0; p < n; p++)
            {
                double[] h2 = Rms(x[p], Get(pre + "ffn_norm.weight").Data);
                double[] gate = MatVec(Get(pre + "ffn_gate.weight").Data, Ffn, Hidden, h2);
                double[] up = MatVec(Get(pre + "ffn_up.weight").Data, Ffn, Hidden, h2);
                var act = new double[Ffn];
                for (int i = 0; i < Ffn; i++) act[i] = gate[i] / (1 + Math.Exp(-gate[i])) * up[i];
                // ffn_sub_norm sits between the gated product and ffn_down.
                double[] actN = Rms(act, Get(pre + "ffn_sub_norm.weight").Data);
                double[] down = MatVec(Get(pre + "ffn_down.weight").Data, Hidden, Ffn, actN);
                for (int c = 0; c < Hidden; c++) x[p][c] += down[c];
            }
        }

        double[] y = Rms(x[n - 1], Get("output_norm.weight").Data);
        var logits = new double[Vocab];
        for (int vtok = 0; vtok < Vocab; vtok++)
        {
            double s = 0;
            for (int c = 0; c < Hidden; c++) s += emb[vtok * Hidden + c] * y[c];
            logits[vtok] = s;
        }
        return logits;
    }

    private static double[] Rms(double[] input, float[] weight)
    {
        double ss = 0;
        foreach (double v in input) ss += v * v;
        double inv = 1.0 / Math.Sqrt(ss / input.Length + Eps);
        var y = new double[input.Length];
        for (int i = 0; i < input.Length; i++) y[i] = input[i] * inv * weight[i];
        return y;
    }

    /// <summary>Row-major weight [rows, cols]: element (r, c) is at r * cols + c, the GGUF ne0-fastest layout.</summary>
    private static double[] MatVec(float[] weight, int rows, int cols, double[] input)
    {
        var y = new double[rows];
        for (int r = 0; r < rows; r++)
        {
            double s = 0;
            for (int c = 0; c < cols; c++) s += weight[r * cols + c] * input[c];
            y[r] = s;
        }
        return y;
    }

    /// <summary>NEOX (rotate-half) RoPE: pair i with i + head_dim/2, angle = position * freq_base^(-2i/head_dim).</summary>
    private static void Rope(double[] x, int heads, int pos)
    {
        int hd = Hidden / Heads, half = hd / 2;
        for (int hh = 0; hh < heads; hh++)
            for (int i = 0; i < half; i++)
            {
                double theta = pos * Math.Pow(FreqBase, -2.0 * i / hd);
                double c = Math.Cos(theta), s = Math.Sin(theta);
                int a = hh * hd + i, b = a + half;
                double x0 = x[a], x1 = x[b];
                x[a] = x0 * c - x1 * s;
                x[b] = x0 * s + x1 * c;
            }
    }

    private static void AssertClose(double[] expect, float[] actual, string what)
    {
        Assert.Equal(expect.Length, actual.Length);
        double max = 0;
        for (int i = 0; i < expect.Length; i++) max = Math.Max(max, Math.Abs(expect[i] - actual[i]));
        Assert.True(max < Tolerance, $"{what}: max |logit difference| {max:E2} exceeds {Tolerance:E0}");
    }

    // ---- synthetic model ----

    private sealed record SyntheticTensor(string Name, long[] Dims, float[] Data);

    /// <summary>Rounds to F16 precision, so a weight written as F16 and the float the oracle reads are the same number.</summary>
    private static float Half1(float v) => (float)(Half)v;

    private static List<SyntheticTensor> MakeTensors()
    {
        var rnd = new Random(20261129);
        float[] Rand(int n, float scale) => Enumerable.Range(0, n).Select(_ => Half1((float)(rnd.NextDouble() * 2 - 1) * scale)).ToArray();
        float[] Norm(int n) => Enumerable.Range(0, n).Select(_ => Half1(1f + (float)(rnd.NextDouble() * 2 - 1) * 0.5f)).ToArray();
        static long[] Dims(params long[] d) => d;

        var list = new List<SyntheticTensor>
        {
            new("token_embd.weight", Dims(Hidden, Vocab), Rand(Hidden * Vocab, 0.5f)),
            new("output_norm.weight", Dims(Hidden), Norm(Hidden)),
        };
        for (int il = 0; il < Layers; il++)
        {
            string p = $"blk.{il}.";
            list.Add(new(p + "attn_norm.weight", Dims(Hidden), Norm(Hidden)));
            list.Add(new(p + "attn_q.weight", Dims(Hidden, Hidden), Rand(Hidden * Hidden, 0.4f)));
            list.Add(new(p + "attn_k.weight", Dims(Hidden, Hidden), Rand(Hidden * Hidden, 0.4f)));
            list.Add(new(p + "attn_v.weight", Dims(Hidden, Hidden), Rand(Hidden * Hidden, 0.4f)));
            list.Add(new(p + "attn_output.weight", Dims(Hidden, Hidden), Rand(Hidden * Hidden, 0.4f)));
            list.Add(new(p + "attn_sub_norm.weight", Dims(Hidden), Norm(Hidden)));
            list.Add(new(p + "ffn_norm.weight", Dims(Hidden), Norm(Hidden)));
            list.Add(new(p + "ffn_gate.weight", Dims(Hidden, Ffn), Rand(Hidden * Ffn, 0.4f)));
            list.Add(new(p + "ffn_up.weight", Dims(Hidden, Ffn), Rand(Hidden * Ffn, 0.4f)));
            list.Add(new(p + "ffn_down.weight", Dims(Ffn, Hidden), Rand(Ffn * Hidden, 0.4f)));
            list.Add(new(p + "ffn_sub_norm.weight", Dims(Ffn), Norm(Ffn)));
        }
        return list;
    }

    private static void WriteGguf(string path, List<SyntheticTensor> tensors, bool f16 = false)
    {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var w = new BinaryWriter(fs, Encoding.UTF8);
        const string a = "bitnet";
        var meta = new List<(string Key, GgufValueType Type, object Value)>
        {
            ("general.architecture", GgufValueType.String, a),
            ($"{a}.block_count", GgufValueType.UInt32, (uint)Layers),
            ($"{a}.embedding_length", GgufValueType.UInt32, (uint)Hidden),
            ($"{a}.feed_forward_length", GgufValueType.UInt32, (uint)Ffn),
            ($"{a}.attention.head_count", GgufValueType.UInt32, (uint)Heads),
            ($"{a}.attention.head_count_kv", GgufValueType.UInt32, (uint)KvHeads),
            ($"{a}.context_length", GgufValueType.UInt32, (uint)Context),
            ($"{a}.attention.layer_norm_rms_epsilon", GgufValueType.Float32, Eps),
            ($"{a}.rope.freq_base", GgufValueType.Float32, FreqBase),
        };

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
            offset += t.Data.Length * (f16 && t.Dims.Length == 2 ? sizeof(ushort) : sizeof(float));
        }
        for (int i = 0; i < tensors.Count; i++)
        {
            WriteString(w, tensors[i].Name);
            w.Write((uint)tensors[i].Dims.Length);
            foreach (long d in tensors[i].Dims) w.Write((ulong)d);
            w.Write(f16 && tensors[i].Dims.Length == 2 ? 1u : 0u); // matrices F16, norms F32, as in the checkpoint
            w.Write((ulong)offsets[i]);
        }
        long pad = (32 - fs.Position % 32) % 32;
        for (long p = 0; p < pad; p++) w.Write((byte)0);
        long dataStart = fs.Position;
        for (int i = 0; i < tensors.Count; i++)
        {
            long want = dataStart + offsets[i];
            while (fs.Position < want) w.Write((byte)0);
            bool asF16 = f16 && tensors[i].Dims.Length == 2;
            foreach (float v in tensors[i].Data) { if (asF16) w.Write((Half)v); else w.Write(v); }
        }
    }

    private static void WriteString(BinaryWriter w, string s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)b.Length);
        w.Write(b);
    }
}
