using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Chatterbox;

/// <summary>
/// Container for Chatterbox-Turbo T3 (Acoustic LM, a GPT2-medium-architecture transformer -- see
/// examples/chatterbox-tts-py/chatterbox/models/t3/t3.py and llama_configs.py's GPT2_MEDIUM_CONFIG)
/// and S3Gen (Vocoder/Flow Decoder, not yet real -- see ChatterboxDecoder.cs) GGUF weights.
/// All tensors are eagerly dequantized to float32 in file storage order, which for a GGUF-converted
/// nn.Linear is [outFeatures, inFeatures] row-major (matches the "wBase = outIdx*inFeatures" access
/// pattern used throughout this file and ChatterboxAcousticLm.cs) -- the same ggml-dims-reversed-vs-
/// torch-shape convention established and verified for Kokoro (see docs/audio-review-progress.md).
/// </summary>
public sealed class ChatterboxWeights : IDisposable
{
    public GgufModel T3Model { get; }
    public GgufModel? S3GenModel { get; }
    public GgufTokenizer Tokenizer { get; }

    public int NumLayers { get; }
    public int HiddenDim { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int IntermediateSize { get; }
    public int TextVocabSize { get; }
    public int SpeechVocabSize { get; }
    public int MaxPositions { get; }
    public int SpeakerEmbedSize { get; }

    public int StartTextToken { get; }
    public int StopTextToken { get; }
    public int StartSpeechToken { get; }
    public int StopSpeechToken { get; }
    public int SpeechCondPromptLen { get; }

    // --- Conditioning (built-in default voice, baked into the GGUF) ---
    public float[]? SpeakerEmbedding { get; }        // conds.t3.speaker_emb [256]
    public int[]? SpeechPromptTokens { get; }         // conds.t3.speech_prompt_tokens [375]

    // --- S3Gen conditioning (ChatterboxTurboTTS.Conditionals.gen dict, baked-in default voice) ---
    public float[]? GenEmbedding { get; }             // conds.gen.embedding [192] -- CAMPPlus x-vector
    public float[]? GenPromptFeat { get; }            // conds.gen.prompt_feat [80, 500] -- reference mel
    public int[]? GenPromptToken { get; }             // conds.gen.prompt_token [250] -- reference S3 tokens

    // --- Top-level ---
    public float[] TextEmbWeight { get; }             // [TextVocabSize, HiddenDim]
    public float[] SpeechEmbWeight { get; }            // [SpeechVocabSize, HiddenDim]
    public float[] WpeWeight { get; }                  // [MaxPositions, HiddenDim]
    public float[] OutputNormWeight { get; }
    public float[] OutputNormBias { get; }
    public DenseMatrix SpeechHead { get; }             // [SpeechVocabSize, HiddenDim]
    public float[] SpeechHeadBias { get; }
    public float[] SpkrEncWeight { get; }              // [HiddenDim, SpeakerEmbedSize]
    public float[] SpkrEncBias { get; }                // [HiddenDim]

    public Gpt2Network Network { get; }

    public ChatterboxWeights(string t3Path, string? s3GenPath = null)
    {
        if (!File.Exists(t3Path))
            throw new FileNotFoundException($"Chatterbox T3 model file not found: {t3Path}");

        T3Model = GgufModel.Open(t3Path);
        // The makers use GPT2Tokenizer and the file does not say so. The general default cuts a sign off the space before it, so that every ` "`, ` (` and ` -`
        // reached the voice as other pieces than it was taught with (found 2027-01-01).
        Tokenizer = GgufTokenizer.FromGgufModel(T3Model, undeclaredPre: "gpt-2");

        NumLayers = GetInt("chatterbox.t3.n_layers", 24);
        HiddenDim = GetInt("chatterbox.t3.hidden_size", 1024);
        NumHeads = GetInt("chatterbox.t3.n_heads", 16);
        HeadDim = GetInt("chatterbox.t3.head_dim", HiddenDim / NumHeads);
        IntermediateSize = GetInt("chatterbox.t3.intermediate_size", 4096);
        TextVocabSize = GetInt("chatterbox.t3.text_vocab_size", 50276);
        SpeechVocabSize = GetInt("chatterbox.t3.speech_vocab_size", 6563);
        MaxPositions = GetInt("chatterbox.t3.wpe_max_positions", 8196);
        SpeakerEmbedSize = GetInt("chatterbox.t3.speaker_embed_size", 256);

        StartTextToken = GetInt("chatterbox.t3.start_text_token", 255);
        StopTextToken = GetInt("chatterbox.t3.stop_text_token", 0);
        StartSpeechToken = GetInt("chatterbox.t3.start_speech_token", 6561);
        StopSpeechToken = GetInt("chatterbox.t3.stop_speech_token", 6562);
        SpeechCondPromptLen = GetInt("chatterbox.t3.speech_cond_prompt_len", 375);

        SpeakerEmbedding = TryGetTensor("conds.t3.speaker_emb");
        SpeechPromptTokens = TryGetIntTensor("conds.t3.speech_prompt_tokens");

        GenEmbedding = TryGetTensor("conds.gen.embedding");
        GenPromptFeat = TryGetTensor("conds.gen.prompt_feat");
        GenPromptToken = TryGetIntTensor("conds.gen.prompt_token");

        TextEmbWeight = GetTensor("t3.text_emb.weight");
        SpeechEmbWeight = GetTensor("t3.speech_emb.weight");
        WpeWeight = GetTensor("t3.wpe.weight");
        OutputNormWeight = GetTensor("t3.output_norm.weight");
        OutputNormBias = GetTensor("t3.output_norm.bias");
        SpeechHead = DenseMatrix.FromFile(T3Model, "t3.speech_head.weight", SpeechVocabSize, HiddenDim);
        SpeechHeadBias = GetTensor("t3.speech_head.bias");
        SpkrEncWeight = GetTensor("t3.cond.spkr_enc.weight");
        SpkrEncBias = GetTensor("t3.cond.spkr_enc.bias");

        Network = new Gpt2Network([.. Enumerable.Range(0, NumLayers).Select(Layer)], NumHeads, exactGelu: false);

        if (s3GenPath != null && File.Exists(s3GenPath))
        {
            S3GenModel = GgufModel.Open(s3GenPath);
        }
    }

    private Gpt2Layer Layer(int index)
    {
        string prefix = $"t3.blk.{index}.";
        DenseMatrix Matrix(string name, int outDim, int inDim) => DenseMatrix.FromFile(T3Model, $"{prefix}{name}.weight", outDim, inDim);
        float[] Vector(string name) => GetTensor(prefix + name);
        return new Gpt2Layer
        {
            Norm1 = Vector("attn_norm.weight"), Norm1Bias = Vector("attn_norm.bias"),
            Qkv = Matrix("attn_qkv", 3 * HiddenDim, HiddenDim), QkvBias = Vector("attn_qkv.bias"),
            Mix = Matrix("attn_output", HiddenDim, HiddenDim), MixBias = Vector("attn_output.bias"),
            Norm2 = Vector("ffn_norm.weight"), Norm2Bias = Vector("ffn_norm.bias"),
            Up = Matrix("ffn_fc", IntermediateSize, HiddenDim), UpBias = Vector("ffn_fc.bias"),
            Down = Matrix("ffn_proj", HiddenDim, IntermediateSize), DownBias = Vector("ffn_proj.bias"),
        };
    }

    private int GetInt(string key, int fallback) =>
        T3Model.Metadata.TryGetValue(key, out var v) ? Convert.ToInt32(v) : fallback;

    /// <summary>Loads and dequantizes a required tensor by exact GGUF name to a flat float[] in file storage order.</summary>
    public float[] GetTensor(string name)
    {
        var info = T3Model.FindTensor(name) ?? throw new InvalidDataException($"Chatterbox T3 GGUF missing required tensor '{name}'.");
        return DequantTensor(T3Model, info);
    }

    public float[]? TryGetTensor(string name)
    {
        var info = T3Model.FindTensor(name);
        return info is null ? null : DequantTensor(T3Model, info.Value);
    }

    /// <summary>Reads an Int32 GGUF tensor (e.g. token-id conditioning tensors) without dequantization.</summary>
    private int[]? TryGetIntTensor(string name)
    {
        var info = T3Model.FindTensor(name);
        if (info is null) return null;
        var bytes = T3Model.GetTensorData(info.Value);
        int count = (int)info.Value.ElementCount;
        var result = new int[count];
        for (int i = 0; i < count && (i * 4 + 4) <= bytes.Length; i++)
            result[i] = BitConverter.ToInt32(bytes.Slice(i * 4, 4));
        return result;
    }

    private static float[] DequantTensor(GgufModel model, GgufTensorInfo info)
    {
        var bytes = model.GetTensorData(info);
        var dst = new float[info.ElementCount];
        Dequantize.ToFloat32(bytes, dst, info.DType, info.ElementCount);
        return dst;
    }

    public void Dispose()
    {
        S3GenModel?.Dispose();
        T3Model.Dispose();
    }
}
