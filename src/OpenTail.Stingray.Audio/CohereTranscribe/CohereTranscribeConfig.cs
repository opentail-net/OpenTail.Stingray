using System.Text.Json;

namespace OpenTail.Stingray.Audio.CohereTranscribe;

/// <summary>
/// The sizes of a Cohere Transcribe 2.0 checkpoint, read from its <c>config.json</c> and <c>processor_config.json</c>, so the
/// Nano model and the larger one run on the same code.
/// </summary>
internal sealed class CohereTranscribeConfig
{
    public const string ModelType = "cohere_asr_v2";
    public const int SampleRate = 16000;
    public const int MelBins = 128;
    public const int SubsamplingChannels = 256;
    public const int SubsamplingFactor = 8;

    public int EncoderWidth { get; private init; }
    public int EncoderLayers { get; private init; }
    public int EncoderHeads { get; private init; }
    public int EncoderFfn { get; private init; }
    public int ConvKernel { get; private init; }
    public float EncoderEps { get; private init; }
    public float EncoderTheta { get; private init; }

    public int DecoderWidth { get; private init; }
    public int DecoderLayers { get; private init; }
    public int DecoderHeads { get; private init; }
    public int DecoderKvHeads { get; private init; }
    public int HeadDim { get; private init; }
    public int DecoderFfn { get; private init; }
    public int VocabSize { get; private init; }
    public float DecoderEps { get; private init; }
    public float DecoderTheta { get; private init; }
    public int Eos { get; private init; }

    public int TimestampLayer { get; private init; }
    public int BoundaryLayer { get; private init; }
    public int AlignmentVocab { get; private init; }
    public int BoundaryWidth { get; private init; }
    public int BoundaryKernel { get; private init; }
    public int[] BoundaryDilations { get; private init; } = [];

    /// <summary>Reads <c>config.json</c> from the checkpoint folder and refuses anything that is not this family.</summary>
    public static CohereTranscribeConfig Load(string folder)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "config.json")));
        var root = doc.RootElement;
        if (Str(root, "model_type") != ModelType)
            throw new InvalidDataException($"Expected an official Cohere Transcribe 2.0 checkpoint (config.json model_type {ModelType}).");
        var e = root.GetProperty("encoder_config");
        var d = root.GetProperty("decoder_config");
        var a = root.GetProperty("alignment_head_config");
        if (Int(e, "subsampling_factor") != SubsamplingFactor || Int(e, "subsampling_conv_channels") != SubsamplingChannels || Int(e, "num_mel_bins") != MelBins)
            throw new InvalidDataException("Cohere Transcribe 2.0 needs 128 mel bins and the stride-8 subsampler with 256 channels.");
        return new CohereTranscribeConfig
        {
            EncoderWidth = Int(e, "hidden_size"),
            EncoderLayers = Int(e, "num_hidden_layers"),
            EncoderHeads = Int(e, "num_attention_heads"),
            EncoderFfn = Int(e, "intermediate_size"),
            ConvKernel = Int(e, "conv_kernel_size"),
            EncoderEps = (float)e.GetProperty("rms_norm_eps").GetDouble(),
            EncoderTheta = (float)e.GetProperty("rope_parameters").GetProperty("rope_theta").GetDouble(),
            DecoderWidth = Int(d, "hidden_size"),
            DecoderLayers = Int(d, "num_hidden_layers"),
            DecoderHeads = Int(d, "num_attention_heads"),
            DecoderKvHeads = Int(d, "num_key_value_heads"),
            HeadDim = Int(d, "head_dim"),
            DecoderFfn = Int(d, "intermediate_size"),
            VocabSize = Int(d, "vocab_size"),
            DecoderEps = (float)d.GetProperty("rms_norm_eps").GetDouble(),
            DecoderTheta = (float)d.GetProperty("rope_parameters").GetProperty("rope_theta").GetDouble(),
            Eos = Int(root, "eos_token_id"),
            TimestampLayer = Int(a, "word_timestamp_layer"),
            BoundaryLayer = Int(a, "word_boundary_layer"),
            AlignmentVocab = Int(a, "vocab_size"),
            BoundaryWidth = Int(a, "hidden_size"),
            BoundaryKernel = Int(a, "kernel_size"),
            BoundaryDilations = [.. a.GetProperty("word_boundary_dilations").EnumerateArray().Select(x => x.GetInt32())],
        };
    }

    private static int Int(JsonElement element, string name) => element.GetProperty(name).GetInt32();

    private static string? Str(JsonElement element, string name) => element.GetProperty(name).GetString();
}
