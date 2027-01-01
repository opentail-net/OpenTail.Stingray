using System.Text.Json;
using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Audio.VibeVoice;

/// <summary>
/// What a VibeVoice recogniser hears and reads with: two encoders that listen to the sound, two connectors into the language model, and that model. From audio.cpp's packed GGUF, or from
/// CrispASR's file of the BitNet model, which has the same network under other names.
/// </summary>
internal sealed class VibeVoiceAsrWeights : IDisposable
{
    /// <summary>Frames that go through the encoders at a time. They look only back, so the parts of a long recording give what the whole would.</summary>
    private const int FramesAtOnce = 80;

    private readonly VibeVoiceTokenizerConfig _acoustic, _semantic;
    private readonly VibeVoiceTokenizerEncoderWeights _acousticEncoder, _semanticEncoder;
    private readonly VibeVoiceConnectorWeights _acousticConnector, _semanticConnector;

    public int HiddenSize { get; }
    public VibeVoiceLlmTensorSource Language { get; }

    private VibeVoiceAsrWeights(AudioCppPackedTensorSource source, VibeVoiceTokenizerConfig acoustic, VibeVoiceTokenizerConfig semantic, VibeVoiceLlmTensorSource language, int hiddenSize)
    {
        (_acoustic, _semantic, Language, HiddenSize) = (acoustic, semantic, language, hiddenSize);
        _acousticEncoder = VibeVoiceTokenizerEncoderWeights.Load(acoustic, "model.acoustic_tokenizer.encoder", source.GetTensor, source.GetMatrix);
        _semanticEncoder = VibeVoiceTokenizerEncoderWeights.Load(semantic, "model.semantic_tokenizer.encoder", source.GetTensor, source.GetMatrix);
        _acousticConnector = VibeVoiceConnectorWeights.Load("model.acoustic_connector", acoustic.VaeDim, hiddenSize, source.GetTensor);
        _semanticConnector = VibeVoiceConnectorWeights.Load("model.semantic_connector", semantic.VaeDim, hiddenSize, source.GetTensor);
    }

    public static VibeVoiceAsrWeights FromAudioCpp(GgufModel model)
    {
        var source = new AudioCppPackedTensorSource(model);
        using var config = JsonDocument.Parse(AudioCppEmbeddedFiles.Get(model, "config.json"));
        var root = config.RootElement;
        var language = root.GetProperty("decoder_config");
        return new(source, VibeVoiceTokenizerConfig.Read(root.GetProperty("acoustic_tokenizer_config")), VibeVoiceTokenizerConfig.Read(root.GetProperty("semantic_tokenizer_config")),
            VibeVoiceLlmTensorSource.Read(source, language), language.GetProperty("hidden_size").GetInt32());
    }

    public static VibeVoiceAsrWeights FromCrispAsr(GgufModel model)
    {
        int Int(string name) => Convert.ToInt32(model.Metadata[$"vibevoice.{name}"]);
        int[] Ints(string name) => [.. ((object[])model.Metadata[$"vibevoice.{name}"]).Select(Convert.ToInt32)];
        VibeVoiceTokenizerConfig Tokenizer(string dim) => new()
        {
            Channels = 1,
            VaeDim = Int(dim),
            EncoderNFilters = Int("n_filters"),
            EncoderRatios = Ints("encoder_ratios"),
            EncoderDepths = Ints("encoder_depths"),
            DisableLastNorm = true,
            LayerNormEps = 1e-5f,
        };
        var source = new AudioCppPackedTensorSource(model, NameInAudioCpp);
        int hidden = Int("d_lm");
        var language = new VibeVoiceLlmTensorSource(source, Int("n_lm_layers"), hidden, Int("n_heads"), Int("n_kv_heads"), Int("head_dim"), Int("d_ffn"), Int("vocab_size"),
            Convert.ToSingle(model.Metadata["vibevoice.rope_theta"]), 1e-6f, embeddingInFloat: false);
        return new(source, Tokenizer("vae_dim_acoustic"), Tokenizer("vae_dim_semantic"), language, hidden);
    }

    /// <summary>CrispASR's short names as the makers have them.</summary>
    internal static string NameInAudioCpp(string name)
    {
        string[] parts = name.Split('.', 2);
        return parts[0] switch
        {
            "lm" => "model.language_model." + parts[1].Replace("tok_emb.", "embed_tokens.").Replace(".attn_ln.", ".input_layernorm.").Replace(".attn.", ".self_attn.").Replace(".ffn_ln.", ".post_attention_layernorm.")
                .Replace(".ffn.gate.", ".mlp.gate_proj.").Replace(".ffn.up.", ".mlp.up_proj.").Replace(".ffn.down.", ".mlp.down_proj."),
            "at_conn" => "model.acoustic_connector." + parts[1],
            "se_conn" => "model.semantic_connector." + parts[1],
            "at_enc" => "model.acoustic_tokenizer.encoder." + Encoder(parts[1]),
            "st_enc" => "model.semantic_tokenizer.encoder." + Encoder(parts[1]),
            _ => name,
        };

        static string Encoder(string name) => name.StartsWith("ds.", StringComparison.Ordinal) ? "downsample_layers" + name[2..].Replace(".conv.", ".conv.conv.")
            : name.StartsWith("head.", StringComparison.Ordinal) ? "head.conv.conv" + name[4..]
            : "stages" + name[1..].Replace(".dw_conv.", ".mixer.conv.conv.conv.").Replace(".ffn.up.", ".ffn.linear1.").Replace(".ffn.down.", ".ffn.linear2.").Replace(".ffn_ln.", ".ffn_norm.");
    }

    /// <summary>Sound (24 kHz) as rows for the language model, one for every 0.13 s: [frame * hidden].</summary>
    /// <param name="noise">Blurs what the first encoder hears by an amount drawn once for each call, as the models were trained; null leaves it clear.</param>
    public float[] Hear(ReadOnlySpan<float> sound, Random? noise)
    {
        int frames = (sound.Length + VibeVoiceTtsWeights.SamplesPerFrame - 1) / VibeVoiceTtsWeights.SamplesPerFrame;
        float[][] acoustic = New(_acoustic.VaeDim), semantic = New(_semantic.VaeDim);
        var acousticState = VibeVoiceTokenizerStreamingState.ForEncoder(_acousticEncoder);
        var semanticState = VibeVoiceTokenizerStreamingState.ForEncoder(_semanticEncoder);
        for (int first = 0; first < frames; first += FramesAtOnce)
        {
            var part = new float[Math.Min(FramesAtOnce, frames - first) * VibeVoiceTtsWeights.SamplesPerFrame];
            var from = sound[(first * VibeVoiceTtsWeights.SamplesPerFrame)..];
            from[..Math.Min(from.Length, part.Length)].CopyTo(part);
            Put(VibeVoiceTokenizerEncoder.EncodeStreaming(_acousticEncoder, acousticState, part, _acoustic.LayerNormEps), acoustic, first);
            Put(VibeVoiceTokenizerEncoder.EncodeStreaming(_semanticEncoder, semanticState, part, _semantic.LayerNormEps), semantic, first);
        }
        if (noise is not null && _acoustic.FixStd > 0) acoustic = VibeVoiceAcousticLatentSampler.Sample(acoustic, _acoustic.FixStd, noise);

        float[][] a = VibeVoiceConnector.Project(_acousticConnector, acoustic), s = VibeVoiceConnector.Project(_semanticConnector, semantic);
        var rows = new float[frames * HiddenSize];
        for (int c = 0; c < HiddenSize; c++)
            for (int t = 0; t < frames; t++) rows[t * HiddenSize + c] = a[c][t] + s[c][t];
        return rows;

        float[][] New(int dim) => [.. Enumerable.Range(0, dim).Select(_ => new float[frames])];
        static void Put(float[][] part, float[][] all, int first)
        {
            for (int c = 0; c < all.Length; c++) part[c].CopyTo(all[c], first);
        }
    }

    public void Dispose() => Language.Dispose();
}
