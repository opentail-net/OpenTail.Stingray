using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Zonos;

/// <summary>
/// The network of ZONOS3 Mini that turns text into codes, from <c>backbone-ptq.gguf</c> (663 MB): experts in Q4_0, mixers in Q8_0, the rest in 16-bit floats. Names and shapes follow
/// audio.cpp's <c>zonos3/backbone.cpp</c>. Only the one size that was published is read.
/// </summary>
internal sealed class ZonosWeights
{
    public const int Layers = 11, Dim = 1024, Codebooks = 10, CodebookSize = 4096, AudioVocab = 4098, EndId = 4096, AudioPad = 4097, TextPad = 8196, SpeakerDim = 192, Conditions = 3;
    public const int Heads = 16, KeyHeads = 4, HeadDim = 32;
    public const int DeltaHeads = 4, DeltaHeadDim = 128, DeltaWidth = DeltaHeads * DeltaHeadDim, Taps = 4;
    public const int Experts = 64, ExpertsUsed = 2, Latent = 256, ExpertWidth = 1536;
    /// <summary>One question for the input of each mixer, of each feed-forward and of the head.</summary>
    public const int Questions = 2 * Layers + 1;
    public const float Eps = 1e-5f;

    /// <summary>Every fourth layer looks at all earlier rows; the others carry a state.</summary>
    public sealed record Attention(DenseMatrix Query, DenseMatrix Key, DenseMatrix Value, DenseMatrix Output, DenseMatrix Gate, float[] Temperature);

    /// <summary>A gated delta network: <see cref="Input"/> gives query, key and value, the output gate, and per head the forgetting and the learning rate.</summary>
    public sealed record Delta(DenseMatrix Input, DenseMatrix Output, float[] Taps, float[] Norm, float[] Decay, float[] DecayBias);

    /// <summary>Two of 64 small networks for each row, chosen by the router. They work on 256 values instead of 1024.</summary>
    public sealed record Mixture(DenseMatrix Down, DenseMatrix Up, float[] Router, float[] RouterNorm, float[] RouterBias, DenseMatrix ExpertGate, DenseMatrix ExpertUp, DenseMatrix ExpertDown);

    public sealed record Dense(DenseMatrix Gate, DenseMatrix Up, DenseMatrix Down);

    public sealed record Layer(float[] MixerNorm, float[] FeedForwardNorm, Attention? Attention, Delta? Delta, Dense? Dense, Mixture? Mixture);

    private readonly GgufModel _file;

    public DenseMatrix[] AudioEmbeddings { get; }
    public DenseMatrix TextEmbedding { get; }
    public DenseMatrix[] ConditionEmbeddings { get; }
    public DenseMatrix SpeakerProjection { get; }
    public float[] SpeakerBias { get; }
    /// <summary>[question, width].</summary>
    public float[] SourceQuestions { get; }
    public float[] OutputNorm { get; }
    public DenseMatrix Head { get; }
    public Layer[] Network { get; }
    /// <summary>The bucket of each condition that means "not told".</summary>
    public int[] UnknownBuckets { get; }
    /// <summary>The codes of a frame of silence.</summary>
    public int[] SilenceFrame { get; }

    public ZonosWeights(GgufModel file)
    {
        _file = file;
        if (file.GetMetadata("general.architecture", "") != "zonos3") throw new InvalidDataException("Not a ZONOS3 file: this needs backbone-ptq.gguf.");
        Expect("block_count", Layers);
        Expect("embedding_length", Dim);
        Expect("n_codebooks", Codebooks);
        Expect("expert_count", Experts);
        Expect("gdn.head_count", DeltaHeads);
        UnknownBuckets = Integers("zonos3.condition.bucket_counts", Conditions);
        SilenceFrame = Integers("zonos3.silence_frame", Codebooks);

        AudioEmbeddings = [.. Enumerable.Range(0, Codebooks).Select(c => Matrix($"audio_embd.{c}", AudioVocab, Dim))];
        TextEmbedding = Matrix("text_embd", TextPad + 1, Dim);
        ConditionEmbeddings = [.. Enumerable.Range(0, Conditions).Select(c => Matrix($"cond_embd.{c}", UnknownBuckets[c] + 1, Dim))];
        SpeakerProjection = Matrix("speaker_proj", Dim, SpeakerDim, DensePrecision.Float32);
        SpeakerBias = Values("speaker_proj.bias", Dim);
        SourceQuestions = Values("attnres_q.weight", Questions * Dim);
        OutputNorm = Values("output_norm.weight", Dim);
        Head = Matrix("output", AudioVocab * Codebooks, Dim, DensePrecision.Q8); // as the makers' own runtime
        Network = [.. Enumerable.Range(0, Layers).Select(ReadLayer)];
    }

    private Layer ReadLayer(int index)
    {
        string name = $"blk.{index}.";
        bool looksBack = (index + 1) % 4 == 0;
        return new(Values(name + "attn_norm.weight", Dim), Values(name + "ffn_norm.weight", Dim),
            !looksBack ? null : new(Matrix(name + "attn_q", Heads * HeadDim, Dim), Matrix(name + "attn_k", KeyHeads * HeadDim, Dim), Matrix(name + "attn_v", KeyHeads * HeadDim, Dim),
                Matrix(name + "attn_output", Dim, Heads * HeadDim), Matrix(name + "attn_gate", Heads, Dim), Values(name + "attn_temp", Heads)),
            looksBack ? null : new(Matrix(name + "gdn_in", 4 * DeltaWidth + 2 * DeltaHeads, Dim), Matrix(name + "attn_output", Dim, DeltaWidth), TapRows(Values(name + "gdn_conv.weight", 3 * DeltaWidth * Taps)),
                Values(name + "gdn_norm.weight", DeltaHeadDim), [.. Values(name + "gdn_A_log", DeltaHeads).Select(a => -MathF.Exp(a))], Values(name + "gdn_dt_bias", DeltaHeads)),
            index > 0 ? null : new(Matrix(name + "ffn_gate", 2 * Dim, Dim), Matrix(name + "ffn_up", 2 * Dim, Dim), Matrix(name + "ffn_down", Dim, 2 * Dim)),
            index == 0 ? null : new(Matrix(name + "ffn_latent_down", Latent, Dim), Matrix(name + "ffn_latent_up", Dim, Latent), Values(name + "router.weight", Experts * Dim), Values(name + "router_norm.weight", Dim),
                Values(name + "router_bias", Experts), Matrix(name + "ffn_gate_exps", Experts * ExpertWidth, Latent), Matrix(name + "ffn_up_exps", Experts * ExpertWidth, Latent),
                Matrix(name + "ffn_down_exps", Experts * Latent, ExpertWidth)));
    }

    /// <summary>[channel, tap] as [tap, channel].</summary>
    private static float[] TapRows(float[] taps)
    {
        int channels = taps.Length / Taps;
        var rows = new float[taps.Length];
        for (int i = 0; i < taps.Length; i++) rows[i % Taps * channels + i / Taps] = taps[i];
        return rows;
    }

    private DenseMatrix Matrix(string name, int outDim, int inDim, DensePrecision otherwise = DensePrecision.F16) => DenseMatrix.FromFile(_file, name + ".weight", outDim, inDim, otherwise);

    private float[] Values(string name, int count) => ReadValues(_file, name, count);

    internal static float[] ReadValues(GgufModel file, string name, int count)
    {
        var place = file.FindTensor(name) ?? throw new InvalidDataException($"The file has no tensor '{name}'.");
        if (place.ElementCount != count) throw new InvalidDataException($"Tensor '{name}' has {place.ElementCount} values instead of {count}.");
        var values = new float[count];
        Dequantize.ToFloat32(file.GetTensorData(place), values, place.DType, count);
        return values;
    }

    private int[] Integers(string key, int count)
    {
        int[] values = _file.Metadata.TryGetValue(key, out object? found) && found is System.Collections.IEnumerable list
            ? [.. list.Cast<object>().Select(v => Convert.ToInt32(v, System.Globalization.CultureInfo.InvariantCulture))] : [];
        return values.Length == count ? values : throw new InvalidDataException($"The file's {key} has {values.Length} values instead of {count}.");
    }

    private void Expect(string key, int value)
    {
        if (!_file.Metadata.TryGetValue("zonos3." + key, out object? found) || Convert.ToInt64(found, System.Globalization.CultureInfo.InvariantCulture) != value)
            throw new InvalidDataException($"This ZONOS3 file has another size than ZONOS3 Mini: zonos3.{key} is {found ?? "missing"} instead of {value}.");
    }
}
