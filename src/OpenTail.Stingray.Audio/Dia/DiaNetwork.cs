using System.Runtime.CompilerServices;

namespace OpenTail.Stingray.Audio.Dia;

/// <summary>
/// Dia 1.6B (nari-labs, Apache-2.0) architecture constants, from <c>nari-labs/Dia-1.6B-0626/config.json</c>.
/// </summary>
public static class DiaArchitecture
{
    public const int EncoderLayers = 12;
    public const int EncoderHidden = 1024;
    public const int EncoderHeads = 16;
    public const int EncoderMlp = 4096;
    public const int TextVocab = 256;
    public const int MaxTextLength = 1024;

    public const int DecoderLayers = 18;
    public const int DecoderHidden = 2048;
    public const int QueryHeads = 16;
    public const int KvHeads = 4;
    public const int HeadDim = 128;
    public const int DecoderMlp = 8192;
    public const int CrossHeads = 16;

    public const int Channels = 9;
    public const int AudioVocab = 1028;
    public const int EosToken = 1024;
    public const int PadToken = 1025;
    public const int BosToken = 1026;
    public static readonly int[] DelayPattern = [0, 8, 9, 10, 11, 12, 13, 14, 15];
    public const int MaxDelay = 15;

    public const float NormEps = 1e-5f;
    public const float RopeTheta = 10000f;
}

/// <summary>
/// The Dia network on the CPU, float32. Transcribed from the reference: <c>nari-labs/dia</c> <c>dia/layers.py</c> and
/// <c>huggingface/transformers</c> <c>models/dia/modeling_dia.py</c>. Both agree on every shape and on these rules:
/// RoPE is the half-split form with theta 10000; attention scores are NOT scaled (scale 1.0); the decoder's grouped-query
/// self-attention maps query head h to KV head h / 4; cross-attention has no RoPE; the MLP is SiLU-gated with the first half
/// of <c>gate_up_proj</c> as the gate; the decoder adds one embedding per audio channel, each offset by channel * 1028.
/// <para>
/// Decoder precision: when the Q8 path is on (the default, see <see cref="Q8EnvironmentVariable"/>), the decoder's per-step
/// matrices (self-attention Q/K/V/O, cross-attention Q/O, gate-up, down, and the logits projection) are stored as Q8_0 blocks
/// at load time and run through <see cref="MultiTokenMatVec"/>, which reads each block once for both CFG rows. Decode is
/// memory-bandwidth bound, so this is about a quarter of the bytes per step. The encoder, the cross-attention K/V projections
/// (run once per request in <see cref="PrecomputeCross"/>) and the embeddings stay float32. Off, every decoder matrix stays float32.
/// </para>
/// </summary>
public sealed class DiaNetwork
{
    /// <summary>Environment switch for the decoder's Q8_0 path: unset or any value other than <c>0</c> means on; <c>0</c> means float32.</summary>
    public const string Q8EnvironmentVariable = "STINGRAY_DIA_Q8";

    private const int EncD = DiaArchitecture.EncoderHidden;
    private const int DecD = DiaArchitecture.DecoderHidden;
    private const int QDim = DiaArchitecture.QueryHeads * DiaArchitecture.HeadDim;   // 2048
    private const int KvDim = DiaArchitecture.KvHeads * DiaArchitecture.HeadDim;     // 512
    private const int Hd = DiaArchitecture.HeadDim;
    private const int Channels = DiaArchitecture.Channels;
    private const int Vocab = DiaArchitecture.AudioVocab;
    private const int StepLogits = Channels * Vocab;                                  // 9252

    private readonly float[] _encEmbed;
    private readonly float[] _encNorm;
    private readonly float[] _decEmbed;
    private readonly float[] _decNorm;
    private readonly DenseMatrix _logits;
    private readonly EncLayer[] _enc;
    private readonly DecLayer[] _dec;
    private readonly float[] _invFreq;

    /// <summary>True when the decoder's per-step matrices are stored as Q8_0 (see the class remarks).</summary>
    public bool DecoderQuantized { get; }

    private sealed class EncLayer
    {
        public required float[] PreSaNorm, PostSaNorm, Q, K, V, O, GateUp, Down;
    }

    private sealed class DecLayer
    {
        public required float[] PreSaNorm, PreCaNorm, PreMlpNorm;
        public required DenseMatrix SaQ, SaK, SaV, SaO;
        public required DenseMatrix CaQ, CaO;
        public required float[] CaK, CaV;    // float32 always: PrecomputeCross runs once per request
        public required DenseMatrix GateUp, Down;
    }

    /// <summary>Cross-attention keys and values of every decoder layer, for both branches (index 0 unconditional, 1 conditional).</summary>
    public sealed class CrossCache
    {
        public required int Length;
        internal HeadKvCache[][] Layers = [];   // [layer][branch], Length positions each
    }

    /// <summary>Self-attention KV caches and the cross cache for one generation.</summary>
    public sealed class DecodeState
    {
        public required int Capacity;
        public required CrossCache Cross;
        internal HeadKvCache[][] Self = [];   // [layer][branch]
    }

    /// <summary>
    /// Loads every tensor by its Hugging Face name (the names in <c>model.safetensors.index.json</c>).
    /// <paramref name="quantizeDecoderQ8"/> selects the decoder precision (see the class remarks); null reads
    /// <see cref="Q8EnvironmentVariable"/> once, here, so the default is on.
    /// </summary>
    public DiaNetwork(Func<string, float[]> read, Func<string, bool> contains, bool? quantizeDecoderQ8 = null)
    {
        ArgumentNullException.ThrowIfNull(read);
        ArgumentNullException.ThrowIfNull(contains);
        bool q8 = quantizeDecoderQ8 ?? Environment.GetEnvironmentVariable(Q8EnvironmentVariable) != "0";
        DecoderQuantized = q8;

        _encEmbed = Need(read, contains, "model.encoder.embedding.weight", DiaArchitecture.TextVocab * EncD);
        _encNorm = Need(read, contains, "model.encoder.norm.weight", EncD);
        _decEmbed = Need(read, contains, "model.decoder.embeddings.embed.weight", StepLogits * DecD);
        _decNorm = Need(read, contains, "model.decoder.norm.weight", DecD);
        _logits = Decoder(read, contains, "logits_dense.weight", StepLogits, DecD, q8);

        _enc = new EncLayer[DiaArchitecture.EncoderLayers];
        for (int l = 0; l < _enc.Length; l++)
        {
            string p = $"model.encoder.layers.{l}.";
            _enc[l] = new EncLayer
            {
                PreSaNorm = Need(read, contains, p + "pre_sa_norm.weight", EncD),
                PostSaNorm = Need(read, contains, p + "post_sa_norm.weight", EncD),
                Q = Need(read, contains, p + "self_attention.q_proj.weight", QDim * EncD),
                K = Need(read, contains, p + "self_attention.k_proj.weight", QDim * EncD),
                V = Need(read, contains, p + "self_attention.v_proj.weight", QDim * EncD),
                O = Need(read, contains, p + "self_attention.o_proj.weight", EncD * QDim),
                GateUp = Need(read, contains, p + "mlp.gate_up_proj.weight", 2 * DiaArchitecture.EncoderMlp * EncD),
                Down = Need(read, contains, p + "mlp.down_proj.weight", EncD * DiaArchitecture.EncoderMlp),
            };
        }

        _dec = new DecLayer[DiaArchitecture.DecoderLayers];
        for (int l = 0; l < _dec.Length; l++)
        {
            string p = $"model.decoder.layers.{l}.";
            _dec[l] = new DecLayer
            {
                PreSaNorm = Need(read, contains, p + "pre_sa_norm.weight", DecD),
                PreCaNorm = Need(read, contains, p + "pre_ca_norm.weight", DecD),
                PreMlpNorm = Need(read, contains, p + "pre_mlp_norm.weight", DecD),
                SaQ = Decoder(read, contains, p + "self_attention.q_proj.weight", QDim, DecD, q8),
                SaK = Decoder(read, contains, p + "self_attention.k_proj.weight", KvDim, DecD, q8),
                SaV = Decoder(read, contains, p + "self_attention.v_proj.weight", KvDim, DecD, q8),
                SaO = Decoder(read, contains, p + "self_attention.o_proj.weight", DecD, QDim, q8),
                CaQ = Decoder(read, contains, p + "cross_attention.q_proj.weight", QDim, DecD, q8),
                CaK = Need(read, contains, p + "cross_attention.k_proj.weight", QDim * EncD),
                CaV = Need(read, contains, p + "cross_attention.v_proj.weight", QDim * EncD),
                CaO = Decoder(read, contains, p + "cross_attention.o_proj.weight", DecD, QDim, q8),
                GateUp = Decoder(read, contains, p + "mlp.gate_up_proj.weight", 2 * DiaArchitecture.DecoderMlp, DecD, q8),
                Down = Decoder(read, contains, p + "mlp.down_proj.weight", DecD, DiaArchitecture.DecoderMlp, q8),
            };
        }

        // theta^(-2i/d), i in [0, d/2): RoPE angle = position * invFreq[i].
        _invFreq = new float[Hd / 2];
        for (int i = 0; i < _invFreq.Length; i++)
            _invFreq[i] = 1f / MathF.Pow(DiaArchitecture.RopeTheta, 2f * i / Hd);
    }

    private static float[] Need(Func<string, float[]> read, Func<string, bool> contains, string name, int expectedLength)
    {
        if (!contains(name))
            throw new InvalidDataException($"Dia checkpoint is missing tensor '{name}'.");
        float[] data = read(name);
        if (data.Length != expectedLength)
            throw new InvalidDataException($"Dia tensor '{name}' has {data.Length} values; expected {expectedLength}.");
        return data;
    }

    /// <summary>Loads a decoder matrix as float32, or quantizes it once to Q8_0 (the float32 array is then dropped).</summary>
    private static DenseMatrix Decoder(Func<string, float[]> read, Func<string, bool> contains, string name, int outDim, int inDim, bool q8) =>
        DenseMatrix.Create(Need(read, contains, name, outDim * inDim), outDim, inDim, q8 ? DensePrecision.Q8 : DensePrecision.Float32);

    /// <summary>Encodes text ids (no zero bytes, at most 1024). Returns [0] = unconditional, [1] = conditional, each [S, 1024].</summary>
    public float[][] EncodeText(int[] ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        int s = ids.Length;
        // The reference encodes all-zero tokens under the conditional mask for the unconditional branch.
        float[] uncond = EncoderForward(new int[s]);
        float[] cond = EncoderForward(ids);
        return [uncond, cond];
    }

    /// <summary>Precomputes the cross-attention keys and values for both branches. <paramref name="encoded"/> is the output of <see cref="EncodeText"/>.</summary>
    public CrossCache PrecomputeCross(float[][] encoded, int s)
    {
        var layers = new HeadKvCache[DiaArchitecture.DecoderLayers][];
        var k = new float[s * QDim];
        var v = new float[s * QDim];
        for (int l = 0; l < layers.Length; l++)
        {
            layers[l] = new HeadKvCache[2];
            for (int b = 0; b < 2; b++)
            {
                DenseKernels.LinearBatchedNoBias(encoded[b], _dec[l].CaK, k, s, EncD, QDim);
                DenseKernels.LinearBatchedNoBias(encoded[b], _dec[l].CaV, v, s, EncD, QDim);
                var cache = layers[l][b] = new HeadKvCache(DiaArchitecture.CrossHeads, Hd, s, scale: 1f);
                for (int i = 0; i < s; i++) cache.Append(k.AsSpan(i * QDim, QDim), v.AsSpan(i * QDim, QDim));
            }
        }
        return new CrossCache { Length = s, Layers = layers };
    }

    /// <summary>Allocates the self-attention caches for up to <paramref name="capacity"/> audio steps.</summary>
    public DecodeState NewDecodeState(int capacity, CrossCache cross)
    {
        static HeadKvCache New() => new(DiaArchitecture.KvHeads, Hd, queryHeads: DiaArchitecture.QueryHeads, scale: 1f);
        var self = new HeadKvCache[DiaArchitecture.DecoderLayers][];
        for (int l = 0; l < self.Length; l++) self[l] = [New(), New()];
        return new DecodeState { Capacity = capacity, Cross = cross, Self = self };
    }

    /// <summary>
    /// One decoder step at audio position <paramref name="position"/>. <paramref name="tokens"/> holds the nine channel tokens
    /// of the previous frame, the same for both branches. Returns the logits as [2, 9, 1028] flattened: index
    /// <c>branch * 9252 + channel * 1028 + value</c>; branch 0 is unconditional and branch 1 conditional.
    /// </summary>
    public float[] DecodeStep(int[] tokens, int position, DecodeState st) => Decode([tokens], position, st);

    /// <summary>The same for several frames in a row, which reads every weight once for all of them. Returns the logits after the last one.</summary>
    public float[] Decode(ReadOnlySpan<int[]> frames, int position, DecodeState st)
    {
        using var writing = SimdKernels.ForWriting(frames.Length == 1);
        ArgumentNullException.ThrowIfNull(st);
        if (position < 0 || frames.Length == 0 || position + frames.Length > st.Capacity)
            throw new ArgumentOutOfRangeException(nameof(position), position, "Position is past the decode capacity.");
        if (position != st.Self[0][0].Count)
            throw new ArgumentOutOfRangeException(nameof(position), position, $"Steps go in order; the next position is {st.Self[0][0].Count}.");

        // Rows: all frames without the text, then all frames with it.
        int count = frames.Length, rows = 2 * count;
        var x = new float[rows * DecD];
        for (int t = 0; t < count; t++)
        {
            if (frames[t].Length != Channels) throw new ArgumentException($"Expected {Channels} channel tokens.", nameof(frames));
            var row = x.AsSpan(t * DecD, DecD);
            for (int c = 0; c < Channels; c++) TensorPrimitives.Add(row, _decEmbed.AsSpan((c * Vocab + frames[t][c]) * DecD, DecD), row);
        }
        x.AsSpan(0, count * DecD).CopyTo(x.AsSpan(count * DecD));

        var q = new float[rows * QDim];
        var kNew = new float[rows * KvDim];
        var vNew = new float[rows * KvDim];
        var attn = new float[rows * QDim];
        var proj = new float[rows * DecD];
        var gate = new float[rows * DiaArchitecture.DecoderMlp * 2];
        var act = new float[rows * DiaArchitecture.DecoderMlp];

        for (int l = 0; l < DiaArchitecture.DecoderLayers; l++)
        {
            DecLayer w = _dec[l];

            // Self-attention with RoPE, grouped-query, causal through the KV cache.
            float[] xn = RmsNorm(x, rows, DecD, w.PreSaNorm);
            w.SaQ.ApplyRows(xn, q, rows);
            w.SaK.ApplyRows(xn, kNew, rows);
            w.SaV.ApplyRows(xn, vNew, rows);
            for (int r = 0; r < rows; r++)
            {
                HeadKvCache cache = st.Self[l][r / count];
                Rope(q, r * QDim, DiaArchitecture.QueryHeads, position + r % count);
                Rope(kNew, r * KvDim, DiaArchitecture.KvHeads, position + r % count);
                cache.Append(kNew.AsSpan(r * KvDim, KvDim), vNew.AsSpan(r * KvDim, KvDim));
                cache.Attend(q, attn, r * QDim);
            }
            w.SaO.ApplyRows(attn, proj, rows);
            AddInPlace(x, proj);

            // Cross-attention over the encoder output (no RoPE).
            xn = RmsNorm(x, rows, DecD, w.PreCaNorm);
            w.CaQ.ApplyRows(xn, q, rows);
            for (int r = 0; r < rows; r++)
                st.Cross.Layers[l][r / count].Attend(q, attn, r * QDim);
            w.CaO.ApplyRows(attn, proj, rows);
            AddInPlace(x, proj);

            // SwiGLU MLP.
            xn = RmsNorm(x, rows, DecD, w.PreMlpNorm);
            w.GateUp.ApplyRows(xn, gate, rows);
            SwiGlu(gate, act, rows, DiaArchitecture.DecoderMlp);
            w.Down.ApplyRows(act, proj, rows);
            AddInPlace(x, proj);
        }

        float[] last = [.. x.AsSpan((count - 1) * DecD, DecD), .. x.AsSpan((rows - 1) * DecD, DecD)];
        var logits = new float[2 * StepLogits];
        _logits.ApplyRows(RmsNorm(last, 2, DecD, _decNorm), logits, 2);
        return logits;
    }

    private float[] EncoderForward(int[] ids)
    {
        int s = ids.Length;
        var x = new float[s * EncD];
        for (int i = 0; i < s; i++)
            Array.Copy(_encEmbed, ids[i] * EncD, x, i * EncD, EncD);

        var q = new float[s * QDim];
        var k = new float[s * QDim];
        var v = new float[s * QDim];
        var att = new float[s * QDim];
        var proj = new float[s * EncD];
        var gu = new float[s * 2 * DiaArchitecture.EncoderMlp];
        var act = new float[s * DiaArchitecture.EncoderMlp];

        for (int l = 0; l < DiaArchitecture.EncoderLayers; l++)
        {
            EncLayer w = _enc[l];
            float[] xn = RmsNorm(x, s, EncD, w.PreSaNorm);
            DenseKernels.LinearBatchedNoBias(xn, w.Q, q, s, EncD, QDim);
            DenseKernels.LinearBatchedNoBias(xn, w.K, k, s, EncD, QDim);
            DenseKernels.LinearBatchedNoBias(xn, w.V, v, s, EncD, QDim);
            for (int i = 0; i < s; i++)
            {
                Rope(q, i * QDim, DiaArchitecture.EncoderHeads, i);
                Rope(k, i * QDim, DiaArchitecture.EncoderHeads, i);
            }
            // Bidirectional, every key valid (the text holds no zero bytes).
            PackedAttention.Run(q, k, v, att, s, s, DiaArchitecture.EncoderHeads, Hd, scale: 1f);
            DenseKernels.LinearBatchedNoBias(att, w.O, proj, s, QDim, EncD);
            AddInPlace(x, proj);

            xn = RmsNorm(x, s, EncD, w.PostSaNorm);
            DenseKernels.LinearBatchedNoBias(xn, w.GateUp, gu, s, EncD, 2 * DiaArchitecture.EncoderMlp);
            SwiGlu(gu, act, s, DiaArchitecture.EncoderMlp);
            DenseKernels.LinearBatchedNoBias(act, w.Down, proj, s, DiaArchitecture.EncoderMlp, EncD);
            AddInPlace(x, proj);
        }
        return RmsNorm(x, s, EncD, _encNorm);
    }

    /// <summary>RoPE on a [heads, 128] block at <paramref name="offset"/>, half-split convention.</summary>
    private void Rope(float[] buf, int offset, int heads, int position)
    {
        const int half = Hd / 2;
        Span<float> cos = stackalloc float[half], sin = stackalloc float[half];
        for (int i = 0; i < half; i++) (sin[i], cos[i]) = MathF.SinCos(position * _invFreq[i]);
        for (int h = 0; h < heads; h++)
        {
            int b = offset + h * Hd;
            for (int i = 0; i < half; i++)
            {
                float x1 = buf[b + i], x2 = buf[b + half + i];
                buf[b + i] = x1 * cos[i] - x2 * sin[i];
                buf[b + half + i] = x2 * cos[i] + x1 * sin[i];
            }
        }
    }

    /// <summary>
    /// RMSNorm per row, computed in float32: y = w * x / sqrt(mean(x^2) + eps). Same as torch.nn.RMSNorm with this eps.
    /// </summary>
    internal static float[] RmsNorm(float[] x, int rows, int dim, float[] weight)
    {
        var y = new float[rows * dim];
        for (int r = 0; r < rows; r++)
        {
            var src = x.AsSpan(r * dim, dim);
            float ss = TensorPrimitives.Dot(src, src);
            float inv = 1f / MathF.Sqrt(ss / dim + DiaArchitecture.NormEps);
            var dst = y.AsSpan(r * dim, dim);
            for (int i = 0; i < dim; i++)
                dst[i] = src[i] * inv * weight[i];
        }
        return y;
    }

    /// <summary>gate/up layout per row: [gate (inter values), up (inter values)] -> act = silu(gate) * up. Overwrites the gates.</summary>
    private static void SwiGlu(float[] fused, float[] act, int rows, int inter) => ForRows(rows, r =>
    {
        var gate = fused.AsSpan(r * 2 * inter, inter);
        DenseKernels.SiluInPlace(gate);
        TensorPrimitives.Multiply(gate, fused.AsSpan((r * 2 + 1) * inter, inter), act.AsSpan(r * inter, inter));
    });

    /// <summary>One step has two rows, too few to share between threads; a text or a voice has hundreds.</summary>
    private static void ForRows(int rows, Action<int> row)
    {
        if (rows > 8) Parallel.For(0, rows, row);
        else
            for (int r = 0; r < rows; r++) row(r);
    }

    private static void AddInPlace(float[] x, float[] y) => TensorPrimitives.Add(x, y, x);

    /// <summary>Numerically stable softmax in place (max subtraction; -inf entries become 0).</summary>
    internal static void Softmax(Span<float> scores)
    {
        float max = float.NegativeInfinity;
        for (int i = 0; i < scores.Length; i++)
            if (scores[i] > max) max = scores[i];
        float sum = 0f;
        for (int i = 0; i < scores.Length; i++)
        {
            float e = float.IsNegativeInfinity(scores[i]) ? 0f : MathF.Exp(scores[i] - max);
            scores[i] = e;
            sum += e;
        }
        float inv = sum > 0f ? 1f / sum : 0f;
        for (int i = 0; i < scores.Length; i++)
            scores[i] *= inv;
    }
}
