using System.Text.Json;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.VibeVoice;

/// <summary>
/// All that VibeVoice speaks with, out of the one packed GGUF file, in the sizes that the file's own <c>config.json</c> gives (so the 1.5B and the 7B model both load): the language model,
/// the noise model that draws each 0.13 s of speech, the decoder that makes sound of it, the encoder that listens to that sound, and the two connectors back to the language model.
/// </summary>
public sealed class VibeVoiceTtsWeights : IDisposable
{
    public const int SampleRate = 24000;

    /// <summary>Samples of one step of speech: 7.5 steps make a second.</summary>
    public const int SamplesPerFrame = 3200;

    /// <summary>The control tokens that the model chooses from at every step, in the order of its scores. They are Qwen2's tokens for pictures, used again.</summary>
    public const int SpeechStart = 151652, SpeechEnd = 151653, Speech = 151654, End = 151643;
    internal static readonly int[] ControlTokens = [SpeechStart, SpeechEnd, Speech, End];

    private const string EmbeddingName = "model.language_model.embed_tokens.weight";
    private readonly AudioCppPackedTensorSource _source;
    private readonly VibeVoiceTokenizerConfig _acoustic;
    private VibeVoiceTokenizerEncoderWeights? _acousticEncoder;

    public int HiddenSize { get; }
    /// <summary>Steps of the noise model that the checkpoint asks for, and the length of its noise schedule.</summary>
    public int DefaultSteps { get; }
    public int NoiseSchedule { get; }
    /// <summary>The positions that the language model was made for.</summary>
    public int MaxPositions { get; }
    public float LayerNormEps => _acoustic.LayerNormEps;
    public float FixStd => _acoustic.FixStd;
    public float ScalingFactor { get; }
    public float BiasFactor { get; }

    public VibeVoiceLlmTensorSource Language { get; }
    public VibeVoiceDiffusionHeadWeights NoiseModel { get; }
    public VibeVoiceTokenizerDecoderWeights Decoder { get; }
    public VibeVoiceTokenizerEncoderWeights SemanticEncoder { get; }
    public VibeVoiceConnectorWeights AcousticConnector { get; }
    public VibeVoiceConnectorWeights SemanticConnector { get; }

    /// <summary>Listens to a clip whose voice is to be copied. Loaded when the first clip comes.</summary>
    public VibeVoiceTokenizerEncoderWeights AcousticEncoder =>
        _acousticEncoder ??= VibeVoiceTokenizerEncoderWeights.Load(_acoustic, "model.acoustic_tokenizer.encoder", _source.GetTensor);

    public VibeVoiceTtsWeights(GgufModel model)
    {
        _source = new AudioCppPackedTensorSource(model);
        using var config = JsonDocument.Parse(AudioCppEmbeddedFiles.Get(model, "config.json"));
        JsonElement root = config.RootElement, language = root.GetProperty("decoder_config"), noise = root.GetProperty("diffusion_head_config");
        int Int(JsonElement of, string name) => of.GetProperty(name).GetInt32();
        float Float(JsonElement of, string name) => of.GetProperty(name).GetSingle();

        HiddenSize = Int(language, "hidden_size");
        MaxPositions = Int(language, "max_position_embeddings");
        int heads = Int(language, "num_attention_heads");
        Language = new VibeVoiceLlmTensorSource(_source, Int(language, "num_hidden_layers"), HiddenSize, heads, Int(language, "num_key_value_heads"), HiddenSize / heads,
            Int(language, "intermediate_size"), Int(language, "vocab_size"), Float(language, "rope_theta"), Float(language, "rms_norm_eps"), ControlTokens);

        DefaultSteps = Int(noise, "ddpm_num_inference_steps");
        NoiseSchedule = Int(noise, "ddpm_num_steps");
        NoiseModel = VibeVoiceDiffusionHeadWeights.Load(HiddenSize, Int(noise, "latent_size"), Int(noise, "head_layers"), Float(noise, "head_ffn_ratio"), Float(noise, "rms_norm_eps"), _source.GetTensor);

        _acoustic = Tokenizer(root.GetProperty("acoustic_tokenizer_config"));
        var semantic = Tokenizer(root.GetProperty("semantic_tokenizer_config"));
        Decoder = VibeVoiceTokenizerDecoderWeights.Load(_acoustic, _acoustic.EncoderNFilters, _acoustic.EncoderRatios, [.. _acoustic.EncoderDepths.Reverse()], "model.acoustic_tokenizer.decoder", _source.GetTensor);
        SemanticEncoder = VibeVoiceTokenizerEncoderWeights.Load(semantic, "model.semantic_tokenizer.encoder", _source.GetTensor);
        AcousticConnector = VibeVoiceConnectorWeights.Load("model.acoustic_connector", _acoustic.VaeDim, HiddenSize, _source.GetTensor);
        SemanticConnector = VibeVoiceConnectorWeights.Load("model.semantic_connector", semantic.VaeDim, HiddenSize, _source.GetTensor);
        ScalingFactor = _source.GetTensor("model.speech_scaling_factor")[0];
        BiasFactor = _source.GetTensor("model.speech_bias_factor")[0];

        VibeVoiceTokenizerConfig Tokenizer(JsonElement of) => new()
        {
            Channels = Int(of, "channels"),
            VaeDim = Int(of, "vae_dim"),
            EncoderNFilters = Int(of, "encoder_n_filters"),
            EncoderRatios = [.. of.GetProperty("encoder_ratios").EnumerateArray().Select(ratio => ratio.GetInt32())],
            EncoderDepths = [.. of.GetProperty("encoder_depths").GetString()!.Split('-').Select(int.Parse)],
            DisableLastNorm = of.GetProperty("disable_last_norm").GetBoolean(),
            LayerNormEps = Float(of, "layernorm_eps"),
            FixStd = Float(of, "fix_std"),
        };
    }

    /// <summary>The embedding of one text token.</summary>
    public void Embed(int token, Span<float> row) => _source.ReadRow(EmbeddingName, token, row);

    public void Dispose() => Language.Dispose();
}
