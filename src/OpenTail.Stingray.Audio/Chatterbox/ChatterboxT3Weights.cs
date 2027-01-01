using System.Runtime.InteropServices;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Chatterbox;

/// <summary>
/// The text network (T3) of the original Chatterbox: 30 Llama layers, 1024 wide, that write speech tokens. The layers go to the engine's own
/// <c>ForwardPass</c> under its names; the tables around them (letters, speech tokens, learned positions, the voice input) are read here.
/// The file is <c>t3_mtl23ls_v3.safetensors</c> or <c>_v2</c> (23 languages) or <c>t3_cfg.safetensors</c> (English), all with the same names.
/// Settings from the maker's <c>llama_configs.py</c> ("Llama_520M") and <c>t3_config.py</c>.
/// </summary>
public sealed unsafe class ChatterboxT3Weights : IModelTensorSource, IDisposable
{
    public const int Width = 1024, Layers = 30, Heads = 16, HeadDim = 64, SpeakerWidth = 256, SpeechVocabulary = 8194;
    private const int FeedForward = 4096;

    private readonly SafetensorsLoader _file;
    private readonly Dictionary<string, (string Source, GgufTensorInfo Info)> _tensors = new(StringComparer.Ordinal);
    private readonly Dictionary<string, nint> _copies = new(StringComparer.Ordinal);
    private readonly bool _eightBits;
    private bool _disposed;

    /// <param name="eightBits">Keeps the layers' matrices in 8 bits, a quarter of the file's size: every token reads all of them, twice with guidance.</param>
    public ChatterboxT3Weights(string path, bool eightBits = true)
    {
        _eightBits = eightBits;
        _file = SafetensorsLoader.Open(path);
        Map("speech_emb.weight", "token_embd.weight");
        Map("speech_head.weight", "output.weight");
        Map("tfmr.norm.weight", "output_norm.weight");
        for (int i = 0; i < Layers; i++)
        {
            string from = $"tfmr.layers.{i}.", to = $"blk.{i}.";
            Map(from + "input_layernorm.weight", to + "attn_norm.weight");
            Map(from + "self_attn.q_proj.weight", to + "attn_q.weight");
            Map(from + "self_attn.k_proj.weight", to + "attn_k.weight");
            Map(from + "self_attn.v_proj.weight", to + "attn_v.weight");
            Map(from + "self_attn.o_proj.weight", to + "attn_output.weight");
            Map(from + "post_attention_layernorm.weight", to + "ffn_norm.weight");
            Map(from + "mlp.gate_proj.weight", to + "ffn_gate.weight");
            Map(from + "mlp.up_proj.weight", to + "ffn_up.weight");
            Map(from + "mlp.down_proj.weight", to + "ffn_down.weight");
        }
        _tensors["rope_freqs.weight"] = ("", new GgufTensorInfo("rope_freqs.weight", 1, [HeadDim / 2], DType.Float32, DataOffset: 0));
        Tensors = [.. _tensors.Values.Select(t => t.Info)];

        // "qwen2" is the engine's name for a Llama with its position pairs in Hugging Face's order, which is how this file keeps them; no biases are declared, so there are none.
        Metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            ["general.architecture"] = "qwen2",
            ["qwen2.embedding_length"] = Width,
            ["qwen2.block_count"] = Layers,
            ["qwen2.attention.head_count"] = Heads,
            ["qwen2.attention.head_count_kv"] = Heads,
            ["qwen2.attention.key_length"] = HeadDim,
            ["qwen2.attention.value_length"] = HeadDim,
            ["qwen2.feed_forward_length"] = FeedForward,
            ["qwen2.attention.layer_norm_rms_epsilon"] = 1e-5f,
            ["qwen2.rope.freq_base"] = 500000f,
            ["qwen2.vocab_size"] = SpeechVocabulary,
            ["qwen2.context_length"] = 8192,
        };

        SpeechEmbedding = _file.ReadF32("speech_emb.weight");
        SpeechPositions = _file.ReadF32("speech_pos_emb.emb.weight");
        TextEmbedding = _file.ReadF32("text_emb.weight");
        TextPositions = _file.ReadF32("text_pos_emb.emb.weight");
        TextVocabulary = TextEmbedding.Length / Width;
        SpeakerWeight = _file.ReadF32("cond_enc.spkr_enc.weight");
        SpeakerBias = _file.ReadF32("cond_enc.spkr_enc.bias");
        EmotionWeight = _file.ReadF32("cond_enc.emotion_adv_fc.weight");
        Queries = _file.ReadF32("cond_enc.perceiver.pre_attention_query");
        if (!eightBits) return;
        foreach (var (name, tensor) in _tensors)
            if (tensor.Info.DType == DType.Q8_0) _copies[name] = (nint)InEightBits(tensor.Source, tensor.Info);
        _file.ReleasePages();
    }

    /// <summary>2454 in the multilingual files, 704 in the English one.</summary>
    public int TextVocabulary { get; }
    public bool Multilingual => TextVocabulary > 704;

    internal float[] SpeechEmbedding { get; }
    internal float[] SpeechPositions { get; }
    internal float[] TextEmbedding { get; }
    internal float[] TextPositions { get; }
    internal float[] SpeakerWeight { get; }
    internal float[] SpeakerBias { get; }
    internal float[] EmotionWeight { get; }
    internal float[] Queries { get; }

    /// <summary>One matrix of the perceiver, which sums up the reference clip's tokens: norm, to_q, to_k, to_v or proj_out.</summary>
    internal (float[] Weight, float[] Bias) Perceiver(string part) =>
        (_file.ReadF32($"cond_enc.perceiver.attn.{part}.weight"), _file.ReadF32($"cond_enc.perceiver.attn.{part}.bias"));

    private void Map(string source, string name)
    {
        int[] shape = _file.GetShape(source);
        _tensors[name] = (source, new GgufTensorInfo(name, shape.Length, [.. shape.Reverse().Select(d => (long)d)], _eightBits && shape.Length == 2 && name.StartsWith("blk.", StringComparison.Ordinal) ? DType.Q8_0 : DType.Float32, DataOffset: 0));
    }

    public IReadOnlyList<GgufTensorInfo> Tensors { get; }
    public IReadOnlyDictionary<string, object> Metadata { get; }

    public GgufTensorInfo? FindTensor(string name) => _tensors.TryGetValue(name, out var t) ? t.Info : null;

    public ReadOnlySpan<byte> GetTensorData(GgufTensorInfo tensor) =>
        new(GetTensorDataPtr(tensor), checked((int)(tensor.DType == DType.Q8_0 ? Q8_0WeightQuantizer.ByteSize((int)tensor.Dimensions[1], (int)tensor.Dimensions[0]) : tensor.ElementCount * sizeof(float))));

    private byte* InEightBits(string source, GgufTensorInfo tensor)
    {
        int rows = (int)tensor.Dimensions[1], columns = (int)tensor.Dimensions[0];
        byte* kept = (byte*)NativeMemory.AlignedAlloc((nuint)Q8_0WeightQuantizer.ByteSize(rows, columns), 64);
        if (_file.TryGetMappedPointer(source, out byte* mapped, out _, out string type) && type == "F32" && (nint)mapped % sizeof(float) == 0) Q8_0WeightQuantizer.Quantize((float*)mapped, rows, columns, kept);
        else fixed (float* values = _file.ReadF32(source)) Q8_0WeightQuantizer.Quantize(values, rows, columns, kept);
        return kept;
    }

    /// <summary>A copy made when the file was opened, else the weights where they lie in the file when they are stored as floats, else a float copy.</summary>
    public byte* GetTensorDataPtr(GgufTensorInfo tensor)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_copies.TryGetValue(tensor.Name, out nint copy)) return (byte*)copy;
        string source = _tensors[tensor.Name].Source;
        if (source.Length > 0 && _file.TryGetMappedPointer(source, out byte* mapped, out _, out string type) && type == "F32" && (nint)mapped % sizeof(float) == 0) return mapped;
        float[] data = source.Length > 0 ? _file.ReadF32(source) : PositionFactors();
        float* kept = (float*)NativeMemory.AlignedAlloc((nuint)data.Length * sizeof(float), 64);
        data.CopyTo(new Span<float>(kept, data.Length));
        _copies[tensor.Name] = (nint)kept;
        return (byte*)kept;
    }

    /// <summary>Llama 3.1's stretching of the slow position waves (factor 8, low 1, high 4, trained length 8192), as divisors of each wave's frequency.</summary>
    internal static float[] PositionFactors()
    {
        const double factor = 8, low = 1, high = 4, trained = 8192, theta = 500000;
        var factors = new float[HeadDim / 2];
        for (int i = 0; i < factors.Length; i++)
        {
            double wave = 2 * Math.PI * Math.Pow(theta, 2.0 * i / HeadDim);
            double smooth = (trained / wave - low) / (high - low);
            factors[i] = wave < trained / high ? 1f : wave > trained / low ? (float)factor : (float)(1 / ((1 - smooth) / factor + smooth));
        }
        return factors;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (nint copy in _copies.Values) NativeMemory.AlignedFree((void*)copy);
        _copies.Clear();
        _file.Dispose();
    }
}
