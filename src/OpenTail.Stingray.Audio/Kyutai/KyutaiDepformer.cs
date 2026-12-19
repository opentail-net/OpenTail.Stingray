using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Kyutai;

/// <summary>Kyutai TTS depformer dimensions (config and checkpoint shapes).</summary>
public static class KyutaiDepformerArchitecture
{
    public const int Dim = 1024;
    public const int Layers = 4;
    public const int Heads = 16;
    public const int HeadDim = 64;
    public const int Hidden = 2048;           // gating hidden: linear_in is [4096, 1024] = 2 x 2048
    public const int WeightSets = 11;         // depformer_weights_per_step_schedule takes 11 distinct values
    public const int Steps = 32;              // one step per audio codebook (dep_q)
    public const int Card = 2048;             // audio logits
    public const int TextCard = 8000;
    public const int TextInputCard = 8001;
    public const int LowRank = 128;
    public const float RmsEps = 1e-8f;

    /// <summary>config depformer_weights_per_step_schedule: the weight set used by each of the 32 steps.</summary>
    public static readonly int[] Schedule = [0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10];
}

/// <summary>
/// Kyutai TTS depformer (stage S4): for one frame, the 32 audio tokens are sampled one codebook at a time from the main
/// model's hidden state and the previous token. Port of <c>moshi/models/lm.py</c> (<c>forward_depformer</c>,
/// <c>depformer_step</c>) and <c>utils/sampling.py</c>. Weight sets are chosen per step by the schedule; there is no
/// positional rotation in the depformer (its positional embedding is "none").
/// <para>No reference values for the network itself; tested for shapes, finiteness and determinism, and end to end by a Whisper
/// round trip (2026-12-19; see the plan).</para>
/// </summary>
public sealed class KyutaiDepformer
{
    private const int D = KyutaiDepformerArchitecture.Dim;
    private readonly DenseMatrix[] _in;        // [11][1024 * 2048]: depformer_in.N
    private readonly float[][] _emb;           // [31][2049 * 128]: depformer_emb.N.weight
    private readonly float[][] _embLowRank;    // [31][1024 * 128]: depformer_emb.N.low_rank.weight
    private readonly float[] _textEmb;         // [8001 * 128]: depformer_text_emb.weight
    private readonly float[] _textOut1;        // [1024 * 128]
    private readonly float[] _textOut2;        // [1024 * 128]
    private readonly DenseMatrix[] _heads;     // [32][2048 * 1024]: linears.N.weight
    private readonly Layer[] _layers;

    private sealed class Layer
    {
        public required float[] Norm1, Norm2;      // [1024]
        public required DenseMatrix[] InProj;      // [11 sets][3072 * 1024]
        public required DenseMatrix[] OutProj;     // [11 sets][1024 * 1024]
        public required DenseMatrix[] GateIn;      // [11][4096 * 1024]
        public required DenseMatrix[] GateOut;     // [11][1024 * 2048]
    }

    /// <summary>The KV cache of one frame (the 32 codebook steps).</summary>

    public sealed class FrameState
    {
        public int Step;
        public required float[][] K;   // [layer][32 * 1024]
        public required float[][] V;
    }

    private KyutaiDepformer(DenseMatrix[] inProj, float[][] emb, float[][] embLowRank, float[] textEmb, float[] textOut1, float[] textOut2, DenseMatrix[] heads, Layer[] layers)
    {
        _in = inProj;
        _emb = emb;
        _embLowRank = embLowRank;
        _textEmb = textEmb;
        _textOut1 = textOut1;
        _textOut2 = textOut2;
        _heads = heads;
        _layers = layers;
    }

    /// <summary>Loads every depformer tensor by checkpoint name, checking lengths. Precision as in <see cref="KyutaiLm.Load"/>.</summary>
    public static KyutaiDepformer Load(Func<string, float[]> read, Func<string, bool> contains, DensePrecision? precision = null)
    {
        DensePrecision stored = precision ?? KyutaiLm.DefaultPrecision;
        ArgumentNullException.ThrowIfNull(read);
        ArgumentNullException.ThrowIfNull(contains);
        const int Dm = KyutaiDepformerArchitecture.Dim;
        const int Hid = KyutaiDepformerArchitecture.Hidden;
        const int Lr = KyutaiDepformerArchitecture.LowRank;
        const int Sets = KyutaiDepformerArchitecture.WeightSets;

        float[] Need(string name, int length)
        {
            if (!contains(name)) throw new InvalidDataException($"Kyutai checkpoint is missing tensor '{name}'.");
            float[] v = read(name);
            if (v.Length != length) throw new InvalidDataException($"Kyutai tensor '{name}' has {v.Length} values; expected {length}.");
            return v;
        }

        DenseMatrix Mat(string name, int outDim, int inDim) => DenseMatrix.Create(Need(name, outDim * inDim), outDim, inDim, stored);
        // One tensor holding the matrices of all weight sets, one after another.
        DenseMatrix[] PerSet(string name, int outDim, int inDim)
        {
            float[] all = Need(name, Sets * outDim * inDim);
            int size = outDim * inDim;
            return [.. Enumerable.Range(0, Sets).Select(s => DenseMatrix.Create(all[(s * size)..((s + 1) * size)], outDim, inDim, stored))];
        }

        var inProj = new DenseMatrix[Sets];
        for (int s = 0; s < Sets; s++) inProj[s] = Mat($"depformer_in.{s}.weight", Dm, KyutaiArchitecture.Dim);

        var emb = new float[KyutaiDepformerArchitecture.Steps - 1][];
        var embLr = new float[KyutaiDepformerArchitecture.Steps - 1][];
        for (int c = 0; c < emb.Length; c++)
        {
            emb[c] = Need($"depformer_emb.{c}.weight", (KyutaiDepformerArchitecture.Card + 1) * Lr);
            embLr[c] = Need($"depformer_emb.{c}.low_rank.weight", Dm * Lr);
        }

        var heads = new DenseMatrix[KyutaiDepformerArchitecture.Steps];
        for (int c = 0; c < heads.Length; c++)
            heads[c] = Mat($"linears.{c}.weight", KyutaiDepformerArchitecture.Card, Dm);

        var layers = new Layer[KyutaiDepformerArchitecture.Layers];
        for (int l = 0; l < layers.Length; l++)
        {
            string p = $"depformer.layers.{l}.";
            var gi = new DenseMatrix[Sets];
            var go = new DenseMatrix[Sets];
            for (int s = 0; s < Sets; s++)
            {
                gi[s] = Mat($"{p}gating.{s}.linear_in.weight", 2 * Hid, Dm);
                go[s] = Mat($"{p}gating.{s}.linear_out.weight", Dm, Hid);
            }
            layers[l] = new Layer
            {
                Norm1 = Need(p + "norm1.alpha", Dm),
                Norm2 = Need(p + "norm2.alpha", Dm),
                InProj = PerSet(p + "self_attn.in_proj_weight", 3 * Dm, Dm),
                OutProj = PerSet(p + "self_attn.out_proj.weight", Dm, Dm),
                GateIn = gi,
                GateOut = go,
            };
        }

        return new KyutaiDepformer(
            inProj: inProj,
            emb: emb,
            embLowRank: embLr,
            textEmb: Need("depformer_text_emb.weight", KyutaiDepformerArchitecture.TextInputCard * Lr),
            textOut1: Need("depformer_text_emb.out1.weight", Dm * Lr),
            textOut2: Need("depformer_text_emb.out2.weight", Dm * Lr),
            heads: heads,
            layers: layers);
    }

    /// <summary>A fresh per-frame state (call once per frame).</summary>
    public FrameState NewFrame()
    {
        var k = new float[KyutaiDepformerArchitecture.Layers][];
        var v = new float[KyutaiDepformerArchitecture.Layers][];
        for (int l = 0; l < k.Length; l++)
        {
            k[l] = new float[KyutaiDepformerArchitecture.Steps * D];
            v[l] = new float[KyutaiDepformerArchitecture.Steps * D];
        }
        return new FrameState { Step = 0, K = k, V = v };
    }

    /// <summary>
    /// Samples the 32 audio tokens of one frame. <paramref name="textToken"/> is the frame's text token and
    /// <paramref name="hidden"/> the main model's transformer output (2048). Temperature and top-k follow the TTS settings
    /// (0.6 and 250). Returns the 32 audio ids.
    /// </summary>
    public int[] SampleFrame(int textToken, float[] hidden, Random rng, float temperature = 0.6f, int topK = 250)
    {
        ArgumentNullException.ThrowIfNull(rng);
        var state = NewFrame();
        var audio = new int[KyutaiDepformerArchitecture.Steps];
        int prev = textToken;
        for (int cb = 0; cb < audio.Length; cb++)
        {
            float[] logits = Logits(cb, prev, hidden, state);
            audio[cb] = Sample(logits, rng, temperature, topK);
            prev = audio[cb];
        }
        return audio;
    }

    /// <summary>Logits (2048) of codebook step <paramref name="cb"/>, given the previous token (text for step 0, otherwise the previous audio id).</summary>
    public float[] Logits(int cb, int prevToken, float[] hidden, FrameState state)
    {
        ArgumentNullException.ThrowIfNull(hidden);
        ArgumentNullException.ThrowIfNull(state);
        if (cb != state.Step) throw new InvalidOperationException($"Depformer steps must run in order: expected {state.Step}, got {cb}.");
        if (cb < 0 || cb >= KyutaiDepformerArchitecture.Steps) throw new ArgumentOutOfRangeException(nameof(cb));
        if (hidden.Length != KyutaiArchitecture.Dim) throw new ArgumentException($"Expected {KyutaiArchitecture.Dim} hidden values.", nameof(hidden));

        int set = KyutaiDepformerArchitecture.Schedule[cb];
        float[] x = _in[set].Apply(hidden);
        float[] last = LastTokenInput(cb, prevToken);
        for (int i = 0; i < D; i++) x[i] += last[i];

        const int H = KyutaiDepformerArchitecture.HeadDim;
        const int Nh = KyutaiDepformerArchitecture.Heads;
        const int Hid = KyutaiDepformerArchitecture.Hidden;
        float scale = 1f / MathF.Sqrt(H);

        for (int l = 0; l < _layers.Length; l++)
        {
            Layer w = _layers[l];
            var xn = KyutaiMath.RmsNorm(x, w.Norm1);
            var qkv = w.InProj[set].Apply(xn);
            var q = qkv.AsSpan(0, D).ToArray();
            Array.Copy(qkv, D, state.K[l], cb * D, D);
            Array.Copy(qkv, 2 * D, state.V[l], cb * D, D);

            // Causal over this frame's steps 0..cb, no positional rotation.
            var att = new float[D];
            var scores = new float[cb + 1];
            for (int h = 0; h < Nh; h++)
            {
                float max = float.NegativeInfinity;
                for (int j = 0; j <= cb; j++)
                {
                    scores[j] = TensorPrimitives.Dot(q.AsSpan(h * H, H), state.K[l].AsSpan(j * D + h * H, H)) * scale;
                    if (scores[j] > max) max = scores[j];
                }
                float sum = 0f;
                for (int j = 0; j <= cb; j++) { scores[j] = MathF.Exp(scores[j] - max); sum += scores[j]; }
                for (int j = 0; j <= cb; j++)
                {
                    float p = scores[j] / sum;
                    TensorPrimitives.MultiplyAdd(state.V[l].AsSpan(j * D + h * H, H), p, att.AsSpan(h * H, H), att.AsSpan(h * H, H));
                }
            }
            var o = w.OutProj[set].Apply(att);
            for (int i = 0; i < D; i++) x[i] += o[i];

            var fn = KyutaiMath.RmsNorm(x, w.Norm2);
            var gi = w.GateIn[set].Apply(fn);
            var act = new float[Hid];
            for (int j = 0; j < Hid; j++)
            {
                float g = gi[j];
                act[j] = g / (1f + MathF.Exp(-g)) * gi[Hid + j];
            }
            var go = w.GateOut[set].Apply(act);
            for (int i = 0; i < D; i++) x[i] += go[i];
        }

        state.Step = cb + 1;
        return _heads[cb].Apply(x);
    }

    /// <summary>The input embedding of the previous token: the demuxed text embedding for step 0, the low-rank audio embedding otherwise. -1 is zero.</summary>
    private float[] LastTokenInput(int cb, int prev)
    {
        var y = new float[D];
        if (prev == KyutaiArchitecture.ZeroToken) return y;
        if (cb == 0)
        {
            const int Lr = KyutaiDepformerArchitecture.LowRank;
            int left = prev % KyutaiDepformerArchitecture.TextInputCard;
            int right = prev / KyutaiDepformerArchitecture.TextInputCard - 1;
            var a = KyutaiMath.LinearVec(_textEmb.AsSpan(left * Lr, Lr), _textOut1, Lr, D);
            for (int i = 0; i < D; i++) y[i] = a[i];
            if (right >= 0)
            {
                var b = KyutaiMath.LinearVec(_textEmb.AsSpan(right * Lr, Lr), _textOut2, Lr, D);
                for (int i = 0; i < D; i++) y[i] += b[i];
            }
            return y;
        }
        int c = cb - 1;
        const int L = KyutaiDepformerArchitecture.LowRank;
        var e = _emb[c].AsSpan(prev * L, L);
        var r = KyutaiMath.LinearVec(e, _embLowRank[c], L, D);
        for (int i = 0; i < D; i++) y[i] = r[i];
        return y;
    }

    /// <summary>Temperature softmax, then top-k (keep the k most probable, renormalised by the draw), as Moshi's sample_token.</summary>
    internal static int Sample(float[] logits, Random rng, float temperature, int topK)
    {
        if (temperature <= 0f)
        {
            int best = 0;
            for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
            return best;
        }
        var probs = new float[logits.Length];
        float max = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++) if (logits[i] / temperature > max) max = logits[i] / temperature;
        float sum = 0f;
        for (int i = 0; i < logits.Length; i++) { probs[i] = MathF.Exp(logits[i] / temperature - max); sum += probs[i]; }
        for (int i = 0; i < probs.Length; i++) probs[i] /= sum;

        int k = Math.Min(topK > 0 ? topK : probs.Length, probs.Length);
        var order = new int[probs.Length];
        for (int i = 0; i < order.Length; i++) order[i] = i;
        // Descending by probability, then by id: sorting the negated probabilities as plain keys avoids a comparer call per
        // comparison (2,048 entries, 32 times per frame). Equal probabilities are then put in id order.
        var keys = new float[probs.Length];
        for (int i = 0; i < keys.Length; i++) keys[i] = -probs[i];
        Array.Sort(keys, order);
        for (int i = 0; i < order.Length;)
        {
            int j = i + 1;
            while (j < order.Length && keys[j] == keys[i]) j++;
            if (j - i > 1) Array.Sort(order, i, j - i);
            i = j;
        }
        double total = 0;
        for (int i = 0; i < k; i++) total += probs[order[i]];
        double u = rng.NextDouble() * total;
        double acc = 0;
        for (int i = 0; i < k; i++)
        {
            acc += probs[order[i]];
            if (u < acc) return order[i];
        }
        return order[k - 1];
    }
}
