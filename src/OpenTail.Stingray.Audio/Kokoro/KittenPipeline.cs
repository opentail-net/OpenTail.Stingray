using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Kokoro;

/// <summary>
/// KittenML's Kitten TTS Mini 0.8: eight English voices at 24 kHz. Its network is Kokoro's with two blocks a stage in the sound generator instead of three; the symbols, the choice
/// of the style and the end of the sound are its own, ported from audio.cpp's <c>src/community_models/kitten_tts</c>. Reads audio.cpp's .gguf file, which holds the voices too.
/// </summary>
public sealed class KittenPipeline : ITextToSpeechPipeline
{
    public const string DefaultVoice = "Leo";

    /// <summary>The names of the makers' voices, and what the file calls them.</summary>
    private static readonly (string Name, string Id)[] s_voices =
    [
        ("Bella", "expr-voice-2-f"), ("Jasper", "expr-voice-2-m"), ("Luna", "expr-voice-3-f"), ("Bruno", "expr-voice-3-m"),
        ("Rosie", "expr-voice-4-f"), ("Hugo", "expr-voice-4-m"), ("Kiki", "expr-voice-5-f"), (DefaultVoice, "expr-voice-5-m"),
    ];

    /// <summary>The symbols in the order of their ids; of two alike the later one counts.</summary>
    private const string Symbols = "$;:,.!?¡¿—…\"«»\"\" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ";

    private const int StyleSize = 256, LongestPiece = 400, EndOfText = 10, Tail = 5000;

    private static readonly Dictionary<char, int> s_ids = Symbols.Select(static (symbol, id) => (symbol, id)).GroupBy(static pair => pair.symbol).ToDictionary(static same => same.Key, static same => same.Last().id);

    public static IReadOnlyList<string> Voices { get; } = [.. s_voices.Select(static voice => voice.Name)];

    public string Architecture => "Kitten-TTS-Mini-0.8";
    public int DefaultSampleRate => 24000;

    private readonly KokoroModel _model;
    private readonly Dictionary<string, float[]> _styles;
    internal KokoroModel Model => _model;

    private KittenPipeline(KokoroModel model, Dictionary<string, float[]> styles) => (_model, _styles) = (model, styles);

    public static KittenPipeline Load(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"Kitten TTS model file not found: {modelPath}", modelPath);
        var file = GgufModel.Open(modelPath);
        try
        {
            var source = new AudioCppPackedTensorSource(file);
            var weights = new KokoroWeights(file, name => Read(source, NameInFile(name)), [3, 3], plainSynthesis: true);
            return new KittenPipeline(new KokoroModel(weights: weights), s_voices.ToDictionary(static voice => voice.Name, voice => source.GetTensor("kitten/voices." + voice.Id), StringComparer.OrdinalIgnoreCase));
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        float[] styles = Style(request.Voice);
        var pcm = new List<float>();
        foreach (string piece in TtsStreamingHelper.SplitToFit(request.Text, static text => text.Length <= LongestPiece && Tokens(Finished(text)).Length <= KokoroBertEncoder.MaxTokens))
        {
            string text = Finished(piece);
            int row = Math.Min(text.Length, styles.Length / StyleSize - 1); // a style for every length of text
            float[] speech = _model.Forward(Tokens(text), styles.AsSpan(row * StyleSize, StyleSize), request.Speed);
            pcm.AddRange(speech.AsSpan(0, Math.Max(0, speech.Length - Tail))); // as the makers' own code does
        }
        var result = new AudioGenerationResult([.. pcm], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default) => TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

    internal float[] Style(string? voice) => string.IsNullOrWhiteSpace(voice) || voice == "af_heart" ? _styles[DefaultVoice]
        : _styles.GetValueOrDefault(voice.Trim()) ?? _styles.GetValueOrDefault(s_voices.FirstOrDefault(known => known.Id == voice.Trim()).Name ?? "")
        ?? throw new ArgumentException($"Kitten TTS has no voice '{voice}'. Its voices: {string.Join(", ", Voices)}.");

    /// <summary>The text with a mark at its end, which the model needs to end well.</summary>
    private static string Finished(string text) => text.Trim() is var trimmed && trimmed.Length > 0 && ".!?;:,".Contains(trimmed[^1]) ? trimmed : trimmed + ",";

    internal static int[] Tokens(string text) => TokensOf(EspeakEnglish.Phonemes(text));

    internal static int[] TokensOf(string phonemes) => [0, .. phonemes.Where(s_ids.ContainsKey).Select(static symbol => s_ids[symbol]), EndOfText, 0];

    private static float[]? Read(AudioCppPackedTensorSource source, string name) =>
        source.HasTensor(name + "_g") ? WeightNorm.Fold(source.GetTensor(name + "_g"), source.GetTensor(name + "_v")) : source.HasTensor(name) ? source.GetTensor(name) : null;

    /// <summary>What a weight of <see cref="KokoroWeights"/> is called in this file, which keeps the names of the Python code.</summary>
    internal static string NameInFile(string name)
    {
        const string Layer = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
        if (name.StartsWith("pred.dur_enc.", StringComparison.Ordinal))
        {
            int block = name["pred.dur_enc.".Length] - '0';
            string rest = name["pred.dur_enc.0.".Length..];
            return "kitten/predictor.text_encoder.lstms." + (rest.StartsWith("lstm.", StringComparison.Ordinal) ? $"{2 * block}.{rest["lstm.".Length..]}" : $"{2 * block + 1}.fc.{rest["adaln.".Length..]}");
        }
        foreach (var (ours, theirs) in new[]
        {
            ("bert_proj.", "bert_encoder."), ("bert.embd.tok.", "bert.embeddings.word_embeddings."), ("bert.embd.pos.", "bert.embeddings.position_embeddings."),
            ("bert.embd.tt.", "bert.embeddings.token_type_embeddings."), ("bert.embd.ln.", "bert.embeddings.LayerNorm."), ("bert.embd_proj.", "bert.encoder.embedding_hidden_mapping_in."),
            ("bert.attn_q.", Layer + "attention.query."), ("bert.attn_k.", Layer + "attention.key."), ("bert.attn_v.", Layer + "attention.value."), ("bert.attn_o.", Layer + "attention.dense."),
            ("bert.attn_ln.", Layer + "attention.LayerNorm."), ("bert.ffn_up.", Layer + "ffn."), ("bert.ffn_down.", Layer + "ffn_output."), ("bert.ffn_ln.", Layer + "full_layer_layer_norm."),
            ("text_enc.embd.", "text_encoder.embedding."), ("text_enc.", "text_encoder."), ("pred.dur_proj.", "predictor.duration_proj.linear_layer."), ("pred.", "predictor."),
            ("dec.asr_res.", "decoder.asr_res.0."), ("dec.gen.m_source.", "decoder.generator.m_source.l_linear."), ("dec.gen.", "decoder.generator."), ("dec.", "decoder."),
        })
        {
            if (!name.StartsWith(ours, StringComparison.Ordinal)) continue;
            string file = theirs + name[ours.Length..];
            if (file.StartsWith("text_encoder.cnn.", StringComparison.Ordinal)) file = file.Replace(".conv.", ".0.").Replace(".ln.", ".1.");
            int adain = file.IndexOf(".adain", StringComparison.Ordinal);
            if (adain >= 0) file = file.StartsWith("decoder.generator.", StringComparison.Ordinal) // adain1.0.weight there, adain1.weight elsewhere
                ? file.Insert(file.LastIndexOf('.'), ".fc") : file.Replace(".adain1.", ".norm1.fc.").Replace(".adain2.", ".norm2.fc.");
            return "kitten/" + file;
        }
        return "kitten/" + name;
    }

    public void Dispose() => _model.Dispose();
}
