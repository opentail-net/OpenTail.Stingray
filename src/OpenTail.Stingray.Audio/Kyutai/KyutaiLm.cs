using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Kyutai;

/// <summary>Kyutai TTS (kyutai/tts-1.6b-en_fr) main-model dimensions, from its config.json and the checkpoint's tensor shapes.</summary>
public static class KyutaiArchitecture
{
    public const int Dim = 2048;
    public const int Layers = 16;
    public const int Heads = 16;
    public const int HeadDim = 128;
    public const int GatingHidden = 5632;     // checkpoint: gating.linear_in is [11264, 2048] = 2 x 5632
    public const int Context = 500;           // self-attention window (config "context")
    public const int AudioCodebooks = 32;     // config "n_q"
    public const int AudioCard = 2048;        // audio ids 0..2047; the embedding has 2049 rows (zero id)
    public const int TextCard = 8000;         // text ids 0..7999; text_linear outputs 8000
    public const int TextInputCard = 8001;    // text embedding rows (text_card + 1)
    public const int SpeakerDim = 512;        // speaker_wavs tensor channels
    public const int MaxSpeakers = 5;         // moshi tts.py DEFAULT_MAX_SPEAKERS (tts_config has no max_speakers)
    public const int ZeroToken = -1;          // an input id of -1 means "no token": its embedding is exactly zero
    public const float RmsEps = 1e-8f;        // rms_norm_f32
    public const float LayerNormEps = 1e-5f;  // norm_cross (nn.LayerNorm)
    public const float RopeMaxPeriod = 10000f;
}

/// <summary>Small numeric helpers for the Kyutai LM, public so the tests can check them directly.</summary>
public static class KyutaiMath
{
    /// <summary>RMSNorm as in Moshi's rms_norm_f32: y = x * alpha / sqrt(eps + mean(x^2)).</summary>
    public static float[] RmsNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> alpha)
    {
        var y = new float[x.Length];
        float ss = 0f;
        for (int i = 0; i < x.Length; i++) ss += x[i] * x[i];
        float inv = 1f / MathF.Sqrt(KyutaiArchitecture.RmsEps + ss / x.Length);
        for (int i = 0; i < x.Length; i++) y[i] = x[i] * alpha[i] * inv;
        return y;
    }

    /// <summary>LayerNorm with weight and bias (nn.LayerNorm, eps 1e-5).</summary>
    public static float[] LayerNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias)
    {
        var y = new float[x.Length];
        double mean = 0;
        for (int i = 0; i < x.Length; i++) mean += x[i];
        mean /= x.Length;
        double var = 0;
        for (int i = 0; i < x.Length; i++) { double d = x[i] - mean; var += d * d; }
        var /= x.Length;
        float inv = (float)(1.0 / Math.Sqrt(var + KyutaiArchitecture.LayerNormEps));
        for (int i = 0; i < x.Length; i++) y[i] = (float)(x[i] - mean) * inv * weight[i] + bias[i];
        return y;
    }

    /// <summary>
    /// Interleaved RoPE (Moshi's <c>apply_rope</c> with interleave=True, the setting for positional_embedding "rope"): the pairs
    /// (x[2i], x[2i+1]) of each head are rotated by position * max_period^(-2i/D). Applied in place to <paramref name="buf"/>
    /// at <paramref name="offset"/>, for <paramref name="heads"/> heads of <paramref name="headDim"/>.
    /// </summary>
    public static void RopeInterleaved(float[] buf, int offset, int heads, int headDim, int position)
    {
        int pairs = headDim / 2;
        for (int h = 0; h < heads; h++)
        {
            int b = offset + h * headDim;
            for (int i = 0; i < pairs; i++)
            {
                double freq = Math.Exp(-i * Math.Log(KyutaiArchitecture.RopeMaxPeriod) * 2.0 / headDim);
                double angle = position * freq;
                float c = (float)Math.Cos(angle), s = (float)Math.Sin(angle);
                float re = buf[b + 2 * i], im = buf[b + 2 * i + 1];
                buf[b + 2 * i] = re * c - im * s;
                buf[b + 2 * i + 1] = re * s + im * c;
            }
        }
    }

    /// <summary>y = W x for W stored row-major as [outDim, inDim] (PyTorch Linear layout, no bias).</summary>
    public static float[] LinearVec(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, int inDim, int outDim)
    {
        if (x.Length != inDim) throw new ArgumentException($"Expected {inDim} inputs, got {x.Length}.", nameof(x));
        if (weight.Length != inDim * outDim) throw new ArgumentException($"Weight has {weight.Length} values; expected {inDim * outDim}.", nameof(weight));
        var y = new float[outDim];
        for (int o = 0; o < outDim; o++)
            y[o] = System.Numerics.Tensors.TensorPrimitives.Dot(weight.Slice(o * inDim, inDim), x);
        return y;
    }

    /// <summary>
    /// Sinusoidal positional embedding of Moshi's <c>create_sin_embedding</c>: phase = pos / max_period^(i / (dim/2 - 1)),
    /// output = [cos(phase) for i, sin(phase) for i]. Returns [positions, dim] row-major.
    /// </summary>
    public static float[] SinEmbedding(int positions, int dim, float maxPeriod = 10000f)
    {
        int half = dim / 2;
        var output = new float[positions * dim];
        for (int p = 0; p < positions; p++)
            for (int i = 0; i < half; i++)
            {
                double phase = p / Math.Pow(maxPeriod, (double)i / (half - 1));
                output[p * dim + i] = (float)Math.Cos(phase);
                output[p * dim + half + i] = (float)Math.Sin(phase);
            }
        return output;
    }
}

/// <summary>
/// Kyutai TTS main model (stage S3): the 16-layer transformer that reads the text token, the 32 audio tokens of the
/// previous frame (with the summed control and CFG conditions), and the cross-attended speaker embedding, and returns the
/// text logits plus the hidden state for the depformer. Port of <c>moshi/models/lm.py</c> (<c>forward_text</c>, <c>LMGen._step</c>)
/// and <c>modules/transformer.py</c>, with the layout and shapes read from <c>dsm_tts_1e68beda@240.safetensors</c>.
/// <para>
/// No reference values for the network itself: the code was compared line by line with the reference source, and the step is
/// checked for shapes and finiteness on the real file. End to end, Whisper transcribes the speech word for word (2026-12-19).
/// </para>
/// </summary>
public sealed class KyutaiLm
{
    /// <summary>
    /// Precision of the per-step weights of the LM and the depformer: <c>1</c> stores them as Q8_0 (faster, changes some audio
    /// predictions); unset or anything else keeps the checkpoint's own bfloat16, which loses nothing.
    /// </summary>
    public const string Q8EnvironmentVariable = "STINGRAY_TTS_KYUTAI_Q8";

    internal static DensePrecision DefaultPrecision =>
        Environment.GetEnvironmentVariable(Q8EnvironmentVariable) == "1" ? DensePrecision.Q8 : DensePrecision.NativeBf16;

    private readonly float[][] _audioEmb;      // [32][2049 * 2048]
    private readonly float[] _textEmb;         // [8001 * 2048]
    private readonly DenseMatrix _textOut1;    // [2048 * 2048]
    private readonly DenseMatrix _textOut2;    // [2048 * 2048]
    private readonly DenseMatrix _textLinear;  // [8000 * 2048]
    private readonly float[] _outNorm;         // [2048]
    private readonly float[] _speakerProj;     // [2048 * 512]
    private readonly float[]? _speakerPadding; // [2048]: speaker_wavs.learnt_padding, the value of an empty speaker slot
    private readonly float[] _cfgEmbed;        // [8 * 16]
    private readonly float[] _cfgProj;         // [2048 * 16]
    private readonly float[] _controlEmbed;    // [2 * 2048]
    private readonly float[] _controlProj;     // [2048 * 2048]
    private readonly Layer[] _layers;

    private sealed class Layer
    {
        public required float[] Norm1, Norm2;             // RMS alphas [2048]
        public required DenseMatrix SelfIn, SelfOut;      // [6144 * 2048], [2048 * 2048]
        public required DenseMatrix CrossQ, CrossOut;     // [2048 * 2048] each
        public required float[] CrossK, CrossV;           // [2048 * 2048] each, float32: used once per voice
        public required float[] NormCrossW, NormCrossB;   // LayerNorm [2048]
        public required DenseMatrix GateIn, GateOut;      // [11264 * 2048], [2048 * 5632]
    }

    /// <summary>Speaker keys and values of every layer, computed once per voice.</summary>
    public sealed class CrossSource
    {
        public required int Length;
        public required float[][] K;   // [layer] -> [Length * 2048]
        public required float[][] V;
    }

    /// <summary>
    /// The self-attention cache of one generation of up to Capacity frames. It is a ring of <see cref="Slots"/> rows: a step
    /// attends to the last <see cref="KyutaiArchitecture.Context"/> frames only, so frame p lives in row p % Slots.
    /// </summary>
    public sealed class State
    {
        public required int Capacity;
        public required int Slots;
        public int Position;
        public required float[][] K;   // [layer] -> [Slots * 2048]
        public required float[][] V;
    }

    private KyutaiLm(float[][] audioEmb, float[] textEmb, DenseMatrix textOut1, DenseMatrix textOut2, DenseMatrix textLinear, float[] outNorm,
        float[] speakerProj, float[] cfgEmbed, float[] cfgProj, float[] controlEmbed, float[] controlProj, Layer[] layers,
        float[]? speakerPadding = null)
    {
        _speakerPadding = speakerPadding;
        _audioEmb = audioEmb;
        _textEmb = textEmb;
        _textOut1 = textOut1;
        _textOut2 = textOut2;
        _textLinear = textLinear;
        _outNorm = outNorm;
        _speakerProj = speakerProj;
        _cfgEmbed = cfgEmbed;
        _cfgProj = cfgProj;
        _controlEmbed = controlEmbed;
        _controlProj = controlProj;
        _layers = layers;
    }

    /// <summary>
    /// Loads every tensor by its checkpoint name. Throws <see cref="InvalidDataException"/> on a missing tensor or a wrong length.
    /// <paramref name="precision"/> is that of the per-step weights; null reads <see cref="Q8EnvironmentVariable"/>.
    /// </summary>
    public static KyutaiLm Load(Func<string, float[]> read, Func<string, bool> contains, DensePrecision? precision = null)
    {
        DensePrecision stored = precision ?? DefaultPrecision;
        ArgumentNullException.ThrowIfNull(read);
        ArgumentNullException.ThrowIfNull(contains);
        const int D = KyutaiArchitecture.Dim;

        float[] Need(string name, int length)
        {
            if (!contains(name)) throw new InvalidDataException($"Kyutai checkpoint is missing tensor '{name}'.");
            float[] v = read(name);
            if (v.Length != length) throw new InvalidDataException($"Kyutai tensor '{name}' has {v.Length} values; expected {length}.");
            return v;
        }

        DenseMatrix Mat(string name, int outDim, int inDim) => DenseMatrix.Create(Need(name, outDim * inDim), outDim, inDim, stored);

        var audioEmb = new float[KyutaiArchitecture.AudioCodebooks][];
        for (int c = 0; c < audioEmb.Length; c++)
            audioEmb[c] = Need($"emb.{c}.weight", (KyutaiArchitecture.AudioCard + 1) * D);

        var layers = new Layer[KyutaiArchitecture.Layers];
        for (int l = 0; l < layers.Length; l++)
        {
            string p = $"transformer.layers.{l}.";
            float[] crossIn = Need(p + "cross_attention.in_proj_weight", 3 * D * D);   // rows: queries, keys, values
            layers[l] = new Layer
            {
                Norm1 = Need(p + "norm1.alpha", D),
                Norm2 = Need(p + "norm2.alpha", D),
                SelfIn = Mat(p + "self_attn.in_proj_weight", 3 * D, D),
                SelfOut = Mat(p + "self_attn.out_proj.weight", D, D),
                CrossQ = DenseMatrix.Create(crossIn[..(D * D)], D, D, stored),
                CrossK = crossIn[(D * D)..(2 * D * D)],
                CrossV = crossIn[(2 * D * D)..],
                CrossOut = Mat(p + "cross_attention.out_proj.weight", D, D),
                NormCrossW = Need(p + "norm_cross.weight", D),
                NormCrossB = Need(p + "norm_cross.bias", D),
                GateIn = Mat(p + "gating.linear_in.weight", 2 * KyutaiArchitecture.GatingHidden, D),
                GateOut = Mat(p + "gating.linear_out.weight", D, KyutaiArchitecture.GatingHidden),
            };
        }

        return new KyutaiLm(
            audioEmb: audioEmb,
            textEmb: Need("text_emb.weight", KyutaiArchitecture.TextInputCard * D),
            textOut1: Mat("text_emb.out1.weight", D, D),
            textOut2: Mat("text_emb.out2.weight", D, D),
            textLinear: Mat("text_linear.weight", KyutaiArchitecture.TextCard, D),
            outNorm: Need("out_norm.alpha", D),
            speakerProj: Need("condition_provider.conditioners.speaker_wavs.output_proj.weight", D * KyutaiArchitecture.SpeakerDim),
            cfgEmbed: Need("condition_provider.conditioners.cfg.embed.weight", 8 * 16),
            cfgProj: Need("condition_provider.conditioners.cfg.output_proj.weight", D * 16),
            controlEmbed: Need("condition_provider.conditioners.control.embed.weight", 2 * D),
            controlProj: Need("condition_provider.conditioners.control.output_proj.weight", D * D),
            layers: layers,
            speakerPadding: contains("condition_provider.conditioners.speaker_wavs.learnt_padding")
                ? Need("condition_provider.conditioners.speaker_wavs.learnt_padding", D) : null);
    }

    /// <summary>
    /// The summed condition for one generation: control "ok" (index 0) plus the CFG value (index in the list
    /// 1.0, 1.5, ..., 4.0). <paramref name="cfgIndex"/> is (cfg - 1.0) / 0.5. Returns a 2048-vector.
    /// </summary>
    public float[] ConditionSum(int cfgIndex)
    {
        if (cfgIndex < 0 || cfgIndex > 6) throw new ArgumentOutOfRangeException(nameof(cfgIndex), cfgIndex, "CFG index must be 0..6 (1.0 to 4.0 in 0.5 steps).");
        const int D = KyutaiArchitecture.Dim;
        var control = KyutaiMath.LinearVec(_controlEmbed.AsSpan(0, D), _controlProj, D, D);
        var cfg = KyutaiMath.LinearVec(_cfgEmbed.AsSpan(cfgIndex * 16, 16), _cfgProj, 16, D);
        var sum = new float[D];
        for (int i = 0; i < D; i++) sum[i] = control[i] + cfg[i];
        return sum;
    }

    /// <summary>Projects a speaker embedding sequence ([frames, 512], row-major) to the cross-attention keys and values of every layer.</summary>
    public CrossSource PrepareCrossSource(ReadOnlySpan<float> speaker, int frames)
    {
        const int D = KyutaiArchitecture.Dim;
        if (speaker.Length != frames * KyutaiArchitecture.SpeakerDim)
            throw new ArgumentException($"Expected {frames} x {KyutaiArchitecture.SpeakerDim} speaker values.", nameof(speaker));

        // The reference (tts.py make_condition_attributes) fills MaxSpeakers slots of `frames` positions each: the voice in
        // slot 0 and the unused slots masked, which the conditioner replaces by its learnt padding vector. The cross-attention
        // has no mask, so every position is attended, and the positional embedding runs over all MaxSpeakers * frames.
        int slots = _speakerPadding is null ? 1 : KyutaiArchitecture.MaxSpeakers;
        int length = slots * frames;
        var src = new float[length * D];
        for (int t = 0; t < frames; t++)
        {
            var row = KyutaiMath.LinearVec(speaker.Slice(t * KyutaiArchitecture.SpeakerDim, KyutaiArchitecture.SpeakerDim), _speakerProj, KyutaiArchitecture.SpeakerDim, D);
            for (int i = 0; i < D; i++) src[t * D + i] = row[i];
        }
        for (int t = frames; t < length; t++)
            _speakerPadding!.AsSpan().CopyTo(src.AsSpan(t * D, D));
        float[] pos = KyutaiMath.SinEmbedding(length, D);
        for (int i = 0; i < src.Length; i++) src[i] += pos[i];
        frames = length;

        var k = new float[KyutaiArchitecture.Layers][];
        var v = new float[KyutaiArchitecture.Layers][];
        for (int l = 0; l < KyutaiArchitecture.Layers; l++)
        {
            k[l] = new float[frames * D];
            v[l] = new float[frames * D];
            DenseKernels.LinearBatchedNoBias(src, _layers[l].CrossK, k[l], frames, D, D);
            DenseKernels.LinearBatchedNoBias(src, _layers[l].CrossV, v[l], frames, D, D);
        }
        return new CrossSource { Length = frames, K = k, V = v };
    }

    /// <summary>A fresh self-attention cache for up to <paramref name="capacity"/> frames.</summary>
    public State NewState(int capacity)
    {
        if (capacity <= 0) throw new ArgumentOutOfRangeException(nameof(capacity));
        return NewState(capacity, Math.Min(capacity, KyutaiArchitecture.Context));
    }

    /// <summary>As <see cref="NewState(int)"/> with the ring size given, so a test can compare a ring with a full cache.</summary>
    internal State NewState(int capacity, int slots)
    {
        if (slots < Math.Min(capacity, KyutaiArchitecture.Context)) throw new ArgumentOutOfRangeException(nameof(slots));
        const int D = KyutaiArchitecture.Dim;
        var k = new float[KyutaiArchitecture.Layers][];
        var v = new float[KyutaiArchitecture.Layers][];
        for (int l = 0; l < KyutaiArchitecture.Layers; l++)
        {
            k[l] = new float[slots * D];
            v[l] = new float[slots * D];
        }
        return new State { Capacity = capacity, Slots = slots, K = k, V = v };
    }

    /// <summary>
    /// One frame. <paramref name="textToken"/> is the text id (or -1 for none). <paramref name="audioTokens"/> are the 32 audio
    /// ids of the delayed frame (or -1 for none). <paramref name="conditionSum"/> is <see cref="ConditionSum"/>. Returns the
    /// transformer output (2048, for the depformer) and the text logits (8000).
    /// </summary>
    public (float[] Hidden, float[] TextLogits) Step(int textToken, ReadOnlySpan<int> audioTokens, float[] conditionSum, CrossSource cross, State state)
    {
        ArgumentNullException.ThrowIfNull(conditionSum);
        ArgumentNullException.ThrowIfNull(cross);
        ArgumentNullException.ThrowIfNull(state);
        if (audioTokens.Length != KyutaiArchitecture.AudioCodebooks)
            throw new ArgumentException($"Expected {KyutaiArchitecture.AudioCodebooks} audio tokens.", nameof(audioTokens));
        if (state.Position >= state.Capacity) throw new InvalidOperationException("Kyutai state is full.");

        const int D = KyutaiArchitecture.Dim;
        int pos = state.Position;

        // Input: text (demuxed embedding) + sum of the audio embeddings + the summed condition.
        var x = TextEmbedding(textToken);
        for (int c = 0; c < audioTokens.Length; c++)
        {
            int tok = audioTokens[c];
            if (tok == KyutaiArchitecture.ZeroToken) continue;
            var e = _audioEmb[c];
            int row = tok * D;
            for (int i = 0; i < D; i++) x[i] += e[row + i];
        }
        for (int i = 0; i < D; i++) x[i] += conditionSum[i];

        int window = Math.Min(pos + 1, KyutaiArchitecture.Context);
        int first = pos + 1 - window;
        for (int l = 0; l < _layers.Length; l++)
        {
            Layer w = _layers[l];

            // Self-attention over the last Context frames, interleaved RoPE, scale 1/sqrt(head dim).
            var xn = KyutaiMath.RmsNorm(x, w.Norm1);
            var qkv = w.SelfIn.Apply(xn);
            var q = qkv.AsSpan(0, D).ToArray();
            var k = qkv.AsSpan(D, D).ToArray();
            var v = qkv.AsSpan(2 * D, D).ToArray();
            KyutaiMath.RopeInterleaved(q, 0, KyutaiArchitecture.Heads, KyutaiArchitecture.HeadDim, pos);
            KyutaiMath.RopeInterleaved(k, 0, KyutaiArchitecture.Heads, KyutaiArchitecture.HeadDim, pos);
            int slot = pos % state.Slots;
            Array.Copy(k, 0, state.K[l], slot * D, D);
            Array.Copy(v, 0, state.V[l], slot * D, D);
            var attn = Attend(q, state.K[l], state.V[l], first, pos, state.Slots, D);
            var attnOut = w.SelfOut.Apply(attn);
            for (int i = 0; i < D; i++) x[i] += attnOut[i];

            // Cross-attention over the speaker source (no positional rotation on the query or keys).
            var cn = KyutaiMath.LayerNorm(x, w.NormCrossW, w.NormCrossB);
            var cq = w.CrossQ.Apply(cn);
            var cattn = AttendAll(cq, cross.K[l], cross.V[l], cross.Length, D);
            var crossOut = w.CrossOut.Apply(cattn);
            for (int i = 0; i < D; i++) x[i] += crossOut[i];

            // Gated feed-forward: silu(first half) * second half.
            var fn = KyutaiMath.RmsNorm(x, w.Norm2);
            var gi = w.GateIn.Apply(fn);
            var act = new float[KyutaiArchitecture.GatingHidden];
            for (int j = 0; j < act.Length; j++)
            {
                float g = gi[j];
                act[j] = g / (1f + MathF.Exp(-g)) * gi[KyutaiArchitecture.GatingHidden + j];
            }
            var ffOut = w.GateOut.Apply(act);
            for (int i = 0; i < D; i++) x[i] += ffOut[i];
        }

        state.Position = pos + 1;
        var hidden = KyutaiMath.RmsNorm(x, _outNorm);
        var logits = _textLinear.Apply(hidden);
        return (hidden, logits);
    }

    /// <summary>
    /// Text embedding with the demux rule: input t is (right * 8001 + left) with right = -1 for a single token, so the value is
    /// out1(emb[t]); -1 is exactly zero.
    /// </summary>
    private float[] TextEmbedding(int token)
    {
        const int D = KyutaiArchitecture.Dim;
        var y = new float[D];
        if (token == KyutaiArchitecture.ZeroToken) return y;
        int left = token % KyutaiArchitecture.TextInputCard;
        int right = token / KyutaiArchitecture.TextInputCard - 1;
        var a = _textOut1.Apply(_textEmb.AsSpan(left * D, D).ToArray());
        for (int i = 0; i < D; i++) y[i] = a[i];
        if (right >= 0)
        {
            var b = _textOut2.Apply(_textEmb.AsSpan(right * D, D).ToArray());
            for (int i = 0; i < D; i++) y[i] += b[i];
        }
        return y;
    }

    /// <summary>Causal attention for one query over frames [first, last] of a ring of <paramref name="slots"/> rows (scale 1/sqrt(head dim)).</summary>
    internal static float[] Attend(float[] q, float[] keys, float[] values, int first, int last, int slots, int dim)
    {
        const int H = KyutaiArchitecture.HeadDim;
        var outBuf = new float[dim];
        int n = last - first + 1;
        float scale = 1f / MathF.Sqrt(H);
        var scores = new float[n];
        for (int h = 0; h < KyutaiArchitecture.Heads; h++)
        {
            int qo = h * H;
            float max = float.NegativeInfinity;
            for (int j = 0; j < n; j++)
            {
                int ko = (first + j) % slots * dim + h * H;
                scores[j] = TensorPrimitives.Dot(q.AsSpan(qo, H), keys.AsSpan(ko, H)) * scale;
                if (scores[j] > max) max = scores[j];
            }
            float sum = 0f;
            for (int j = 0; j < n; j++) { scores[j] = MathF.Exp(scores[j] - max); sum += scores[j]; }
            for (int j = 0; j < n; j++)
            {
                float p = scores[j] / sum;
                int vo = (first + j) % slots * dim + h * H;
                TensorPrimitives.MultiplyAdd(values.AsSpan(vo, H), p, outBuf.AsSpan(qo, H), outBuf.AsSpan(qo, H));
            }
        }
        return outBuf;
    }

    /// <summary>Non-causal attention for one query over all <paramref name="length"/> source frames (scale 1/sqrt(head dim)).</summary>
    private static float[] AttendAll(float[] q, float[] keys, float[] values, int length, int dim)
    {
        const int H = KyutaiArchitecture.HeadDim;
        var outBuf = new float[dim];
        float scale = 1f / MathF.Sqrt(H);
        var scores = new float[length];
        for (int h = 0; h < KyutaiArchitecture.Heads; h++)
        {
            int qo = h * H;
            float max = float.NegativeInfinity;
            for (int j = 0; j < length; j++)
            {
                int ko = j * dim + h * H;
                scores[j] = TensorPrimitives.Dot(q.AsSpan(qo, H), keys.AsSpan(ko, H)) * scale;
                if (scores[j] > max) max = scores[j];
            }
            float sum = 0f;
            for (int j = 0; j < length; j++) { scores[j] = MathF.Exp(scores[j] - max); sum += scores[j]; }
            for (int j = 0; j < length; j++)
            {
                float p = scores[j] / sum;
                int vo = j * dim + h * H;
                TensorPrimitives.MultiplyAdd(values.AsSpan(vo, H), p, outBuf.AsSpan(qo, H), outBuf.AsSpan(qo, H));
            }
        }
        return outBuf;
    }
}
