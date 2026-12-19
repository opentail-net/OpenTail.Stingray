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
    private readonly Mat _logits;
    private readonly EncLayer[] _enc;
    private readonly DecLayer[] _dec;
    private readonly float[] _invFreq;

    /// <summary>True when the decoder's per-step matrices are stored as Q8_0 (see the class remarks).</summary>
    public bool DecoderQuantized { get; }

    /// <summary>
    /// A decoder weight matrix, row-major [OutDim, InDim] (torch convention). Holds float32 when the Q8 path is off and Q8_0
    /// blocks (<see cref="Q8_0WeightQuantizer"/>, 34 bytes per 32 values) when it is on, never both.
    /// </summary>
    private sealed class Mat
    {
        public required int OutDim, InDim;
        public float[]? F32;
        public byte[]? Q8;
    }

    private sealed class EncLayer
    {
        public required float[] PreSaNorm, PostSaNorm, Q, K, V, O, GateUp, Down;
    }

    private sealed class DecLayer
    {
        public required float[] PreSaNorm, PreCaNorm, PreMlpNorm;
        public required Mat SaQ, SaK, SaV, SaO;
        public required Mat CaQ, CaO;
        public required float[] CaK, CaV;    // float32 always: PrecomputeCross runs once per request
        public required Mat GateUp, Down;
    }

    /// <summary>Cross-attention keys and values of every decoder layer, for both branches (index 0 unconditional, 1 conditional).</summary>
    public sealed class CrossCache
    {
        public required int Length;
        public required float[][][] K;   // [layer][branch] -> [Length, 2048]
        public required float[][][] V;
    }

    /// <summary>Self-attention KV caches and the cross cache for one generation.</summary>
    public sealed class DecodeState
    {
        public required int Capacity;
        public required CrossCache Cross;
        public required float[][][] SelfK;   // [layer][branch] -> [Capacity, 512]
        public required float[][][] SelfV;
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
    private static Mat Decoder(Func<string, float[]> read, Func<string, bool> contains, string name, int outDim, int inDim, bool q8)
    {
        float[] data = Need(read, contains, name, outDim * inDim);
        return q8
            ? new Mat { OutDim = outDim, InDim = inDim, Q8 = Q8_0WeightQuantizer.Quantize(data, outDim, inDim) }
            : new Mat { OutDim = outDim, InDim = inDim, F32 = data };
    }

    /// <summary>
    /// Y[m, OutDim] = X[m, InDim] @ W^T for a decoder matrix, no bias. Float32 goes through <see cref="DenseKernels.LinearBatchedNoBias"/>
    /// exactly as before; Q8_0 goes through <see cref="MultiTokenMatVec.MatVec"/>, which reads each weight block once for all m rows.
    /// </summary>
    // Not inlined, for the same pinning reason as DenseKernels.LinearBatchedNoBias (see its comment).
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe void Matmul(ReadOnlySpan<float> input, Mat w, Span<float> output, int m)
    {
        if (w.Q8 is null)
        {
            DenseKernels.LinearBatchedNoBias(input, w.F32!, output, m, w.InDim, w.OutDim);
            return;
        }
        fixed (byte* wp = w.Q8)
        fixed (float* xp = input, yp = output)
        {
            MultiTokenMatVec.MatVec(yp, wp, xp, m, w.OutDim, w.InDim, DType.Q8_0);
        }
    }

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
        var k = new float[DiaArchitecture.DecoderLayers][][];
        var v = new float[DiaArchitecture.DecoderLayers][][];
        for (int l = 0; l < DiaArchitecture.DecoderLayers; l++)
        {
            k[l] = new float[2][];
            v[l] = new float[2][];
            for (int b = 0; b < 2; b++)
            {
                k[l][b] = new float[s * QDim];
                v[l][b] = new float[s * QDim];
                DenseKernels.LinearBatchedNoBias(encoded[b], _dec[l].CaK, k[l][b], s, EncD, QDim);
                DenseKernels.LinearBatchedNoBias(encoded[b], _dec[l].CaV, v[l][b], s, EncD, QDim);
            }
        }
        return new CrossCache { Length = s, K = k, V = v };
    }

    /// <summary>Allocates the self-attention caches for up to <paramref name="capacity"/> audio steps.</summary>
    public DecodeState NewDecodeState(int capacity, CrossCache cross)
    {
        var sk = new float[DiaArchitecture.DecoderLayers][][];
        var sv = new float[DiaArchitecture.DecoderLayers][][];
        for (int l = 0; l < DiaArchitecture.DecoderLayers; l++)
        {
            sk[l] = [new float[capacity * KvDim], new float[capacity * KvDim]];
            sv[l] = [new float[capacity * KvDim], new float[capacity * KvDim]];
        }
        return new DecodeState { Capacity = capacity, Cross = cross, SelfK = sk, SelfV = sv };
    }

    /// <summary>
    /// One decoder step at audio position <paramref name="position"/>. <paramref name="tokens"/> holds the nine channel tokens
    /// of the previous frame, the same for both branches. Returns the logits as [2, 9, 1028] flattened: index
    /// <c>branch * 9252 + channel * 1028 + value</c>; branch 0 is unconditional and branch 1 conditional.
    /// </summary>
    public float[] DecodeStep(int[] tokens, int position, DecodeState st)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(st);
        if (tokens.Length != Channels)
            throw new ArgumentException($"Expected {Channels} channel tokens.", nameof(tokens));
        if (position < 0 || position >= st.Capacity)
            throw new ArgumentOutOfRangeException(nameof(position), position, "Position is past the decode capacity.");

        const int Rows = 2;
        var x = new float[Rows * DecD];
        for (int c = 0; c < Channels; c++)
        {
            int row = c * Vocab + tokens[c];
            for (int d = 0; d < DecD; d++)
            {
                float e = _decEmbed[row * DecD + d];
                x[d] += e;
                x[DecD + d] += e;
            }
        }

        var q = new float[Rows * QDim];
        var kNew = new float[Rows * KvDim];
        var vNew = new float[Rows * KvDim];
        var attn = new float[Rows * QDim];
        var proj = new float[Rows * DecD];
        var gate = new float[Rows * DiaArchitecture.DecoderMlp * 2];
        var act = new float[Rows * DiaArchitecture.DecoderMlp];

        for (int l = 0; l < DiaArchitecture.DecoderLayers; l++)
        {
            DecLayer w = _dec[l];

            // Self-attention with RoPE, grouped-query, causal through the KV cache.
            float[] xn = RmsNorm(x, Rows, DecD, w.PreSaNorm);
            Matmul(xn, w.SaQ, q, Rows);
            Matmul(xn, w.SaK, kNew, Rows);
            Matmul(xn, w.SaV, vNew, Rows);
            for (int b = 0; b < Rows; b++)
            {
                Rope(q, b * QDim, DiaArchitecture.QueryHeads, position);
                Rope(kNew, b * KvDim, DiaArchitecture.KvHeads, position);
                Array.Copy(kNew, b * KvDim, st.SelfK[l][b], position * KvDim, KvDim);
                Array.Copy(vNew, b * KvDim, st.SelfV[l][b], position * KvDim, KvDim);
            }
            for (int b = 0; b < Rows; b++)
                SelfAttention(q, b * QDim, st.SelfK[l][b], st.SelfV[l][b], position, attn, b * QDim);
            Matmul(attn, w.SaO, proj, Rows);
            AddInPlace(x, proj);

            // Cross-attention over the encoder output (no RoPE).
            xn = RmsNorm(x, Rows, DecD, w.PreCaNorm);
            Matmul(xn, w.CaQ, q, Rows);
            for (int b = 0; b < Rows; b++)
                CrossAttention(q, b * QDim, st.Cross.K[l][b], st.Cross.V[l][b], st.Cross.Length, attn, b * QDim);
            Matmul(attn, w.CaO, proj, Rows);
            AddInPlace(x, proj);

            // SwiGLU MLP.
            xn = RmsNorm(x, Rows, DecD, w.PreMlpNorm);
            Matmul(xn, w.GateUp, gate, Rows);
            SwiGlu(gate, act, Rows, DiaArchitecture.DecoderMlp);
            Matmul(act, w.Down, proj, Rows);
            AddInPlace(x, proj);
        }

        float[] final = RmsNorm(x, Rows, DecD, _decNorm);
        var logits = new float[Rows * StepLogits];
        Matmul(final, _logits, logits, Rows);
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
            for (int i = 0; i < s; i++)
                FullAttention(q, i * QDim, k, v, s, att, i * QDim);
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
        int half = Hd / 2;
        for (int h = 0; h < heads; h++)
        {
            int b = offset + h * Hd;
            for (int i = 0; i < half; i++)
            {
                float angle = position * _invFreq[i];
                float c = MathF.Cos(angle), s = MathF.Sin(angle);
                float x1 = buf[b + i], x2 = buf[b + half + i];
                buf[b + i] = x1 * c - x2 * s;
                buf[b + half + i] = x2 * c + x1 * s;
            }
        }
    }

    /// <summary>Causal grouped-query attention for one query row over cache positions 0..position (scores unscaled).</summary>
    private static void SelfAttention(float[] q, int qOff, float[] keys, float[] values, int position, float[] outBuf, int outOff)
    {
        const int Group = DiaArchitecture.QueryHeads / DiaArchitecture.KvHeads;
        int n = position + 1;
        Span<float> scores = stackalloc float[n];
        for (int h = 0; h < DiaArchitecture.QueryHeads; h++)
        {
            int g = h / Group;
            var qh = q.AsSpan(qOff + h * Hd, Hd);
            for (int j = 0; j < n; j++)
                scores[j] = TensorPrimitives.Dot(qh, keys.AsSpan(j * KvDim + g * Hd, Hd));
            Softmax(scores);
            var o = outBuf.AsSpan(outOff + h * Hd, Hd);
            o.Clear();
            for (int j = 0; j < n; j++)
                TensorPrimitives.MultiplyAdd(values.AsSpan(j * KvDim + g * Hd, Hd), scores[j], o, o);
        }
    }

    /// <summary>Cross-attention over all encoder positions (no RoPE, scores unscaled).</summary>
    private static void CrossAttention(float[] q, int qOff, float[] keys, float[] values, int s, float[] outBuf, int outOff)
    {
        Span<float> scores = stackalloc float[s];
        for (int h = 0; h < DiaArchitecture.CrossHeads; h++)
        {
            var qh = q.AsSpan(qOff + h * Hd, Hd);
            for (int j = 0; j < s; j++)
                scores[j] = TensorPrimitives.Dot(qh, keys.AsSpan(j * QDim + h * Hd, Hd));
            Softmax(scores);
            var o = outBuf.AsSpan(outOff + h * Hd, Hd);
            o.Clear();
            for (int j = 0; j < s; j++)
                TensorPrimitives.MultiplyAdd(values.AsSpan(j * QDim + h * Hd, Hd), scores[j], o, o);
        }
    }

    /// <summary>Bidirectional encoder attention for one query row over all <paramref name="s"/> positions (scores unscaled).</summary>
    private static void FullAttention(float[] q, int qOff, float[] k, float[] v, int s, float[] outBuf, int outOff)
    {
        Span<float> scores = stackalloc float[s];
        for (int h = 0; h < DiaArchitecture.EncoderHeads; h++)
        {
            var qh = q.AsSpan(qOff + h * Hd, Hd);
            for (int j = 0; j < s; j++)
                scores[j] = TensorPrimitives.Dot(qh, k.AsSpan(j * QDim + h * Hd, Hd));
            Softmax(scores);
            var o = outBuf.AsSpan(outOff + h * Hd, Hd);
            o.Clear();
            for (int j = 0; j < s; j++)
                TensorPrimitives.MultiplyAdd(v.AsSpan(j * QDim + h * Hd, Hd), scores[j], o, o);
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

    /// <summary>gate/up layout per row: [gate (inter values), up (inter values)] -> act = silu(gate) * up.</summary>
    private static void SwiGlu(float[] fused, float[] act, int rows, int inter)
    {
        for (int r = 0; r < rows; r++)
        {
            int src = r * 2 * inter, dst = r * inter;
            for (int j = 0; j < inter; j++)
            {
                float g = fused[src + j];
                act[dst + j] = g / (1f + MathF.Exp(-g)) * fused[src + inter + j];
            }
        }
    }

    private static void AddInPlace(float[] x, float[] y)
    {
        for (int i = 0; i < x.Length; i++)
            x[i] += y[i];
    }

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
