using System.Text.Json;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// The sizes of one VoxCPM model, from the <c>config.json</c> that audio.cpp packs into its file. The first VoxCPM (0.5B, 16 kHz) and VoxCPM2 are the same networks in two sizes. Where VoxCPM2 joins
/// two states and projects them, the first one adds them up (<see cref="Joins"/>).
/// </summary>
internal sealed record VoxCpm2Config
{
    /// <summary>The first VoxCPM. It knows neither a description of the voice nor a clip without its words.</summary>
    public required bool IsFirst { get; init; }

    public required int HiddenDim { get; init; }
    public required int FfnDim { get; init; }
    public required int NumLayers { get; init; }
    public required int NumHeads { get; init; }
    public required int NumKvHeads { get; init; }
    public required int VocabSize { get; init; }

    /// <summary>What each rotation frequency is divided by, one for each pair of a head's values.</summary>
    public required float[] RopeFactors { get; init; }

    public required int ResidualLayers { get; init; }

    /// <summary>Whether the residual language model turns its queries and keys by position. VoxCPM2's does not.</summary>
    public required bool ResidualHasPositions { get; init; }

    public required int PatchEncoderLayers { get; init; }
    public required int EstimatorLayers { get; init; }

    /// <summary>Frames of sound that one step of the language model gives.</summary>
    public required int PatchSize { get; init; }

    /// <summary>The levels of a rounded value, on each side of zero.</summary>
    public required int RoundingLevels { get; init; }

    /// <summary>The longest sequence: the clip, the text and the speech together.</summary>
    public required int MaxRows { get; init; }

    public required VoxCpm2AudioVaeConfig Vae { get; init; }

    public bool Joins => !IsFirst;

    public static VoxCpm2Config Read(GgufModel model)
    {
        if (!AudioCppEmbeddedFiles.TryGet(model, "config.json", out byte[]? json)) throw new InvalidDataException("This file holds no config.json; VoxCPM is read from the GGUF that audio.cpp packs.");
        return Parse(json);
    }

    internal static VoxCpm2Config Parse(ReadOnlyMemory<byte> json)
    {
        using var document = JsonDocument.Parse(json);
        JsonElement root = document.RootElement, language = root.GetProperty("lm_config"), vae = root.GetProperty("audio_vae_config"), local = root.GetProperty("encoder_config"), estimator = root.GetProperty("dit_config");
        string name = root.GetProperty("architecture").GetString() ?? "";
        if (name is not ("voxcpm" or "voxcpm2")) throw new InvalidDataException($"'{name}' is not a VoxCPM model.");
        static int Int(JsonElement at, string name) => at.GetProperty(name).GetInt32();
        static int[] Ints(JsonElement at, string name) => [.. at.GetProperty(name).EnumerateArray().Select(v => v.GetInt32())];
        float[] factors = [.. language.GetProperty("rope_scaling").GetProperty("short_factor").EnumerateArray().Select(v => v.GetSingle())];
        foreach (JsonElement part in (JsonElement[])[local, estimator])
            if (Int(part, "hidden_dim") != VoxCpm2MiniCpmBidirectionalStack.HiddenDim || Int(part, "ffn_dim") != VoxCpm2MiniCpmBidirectionalStack.FfnDim || Int(part, "num_heads") != VoxCpm2MiniCpmBidirectionalStack.NumHeads)
                throw new InvalidDataException("A VoxCPM model with small networks of another width than 1,024 is not supported.");
        bool first = name == "voxcpm";
        return new VoxCpm2Config
        {
            IsFirst = first,
            HiddenDim = Int(language, "hidden_size"), FfnDim = Int(language, "intermediate_size"), NumLayers = Int(language, "num_hidden_layers"), NumHeads = Int(language, "num_attention_heads"),
            NumKvHeads = Int(language, "num_key_value_heads"), VocabSize = Int(language, "vocab_size"), RopeFactors = factors,
            ResidualLayers = Int(root, "residual_lm_num_layers"), ResidualHasPositions = !(root.TryGetProperty("residual_lm_no_rope", out JsonElement none) && none.GetBoolean()),
            PatchEncoderLayers = Int(local, "num_layers"), EstimatorLayers = Int(estimator, "num_layers"),
            PatchSize = Int(root, "patch_size"), RoundingLevels = Int(root, "scalar_quantization_scale"), MaxRows = Int(root, "max_length"),
            Vae = new VoxCpm2AudioVaeConfig
            {
                LatentDim = Int(vae, "latent_dim"), DecoderDim = Int(vae, "decoder_dim"), DecoderRates = Ints(vae, "decoder_rates"), OutputSampleRate = Int(vae, "out_sample_rate"),
                SampleRateBinBoundaries = Ints(vae, "sr_bin_boundaries"), EncoderDim = Int(vae, "encoder_dim"), EncoderRates = Ints(vae, "encoder_rates"), RoundsEncoderPaddingUp = first,
            },
        };
    }

    /// <summary>The names of the first VoxCPM's weights, in the form that VoxCPM2's file has them.</summary>
    internal static string NameAsInVoxCpm2(string name)
    {
        if (name.StartsWith("audio_vae.", StringComparison.Ordinal)) return "audiovae_weights/" + name["audio_vae.".Length..];
        foreach (var (from, to) in Places)
            if (name.StartsWith(from, StringComparison.Ordinal))
            {
                string rest = name[from.Length..];
                foreach (var (part, full) in Parts)
                    if (from.EndsWith("blk.", StringComparison.Ordinal) && rest.EndsWith(part, StringComparison.Ordinal)) rest = rest[..^part.Length] + full;
                return "weights/" + to + rest;
            }
        return name;
    }

    private static readonly (string From, string To)[] Places =
    [
        ("token_embd.", "base_lm.embed_tokens."), ("output_norm.", "base_lm.norm."), ("blk.", "base_lm.layers."),
        ("residual_lm.output_norm.", "residual_lm.norm."), ("residual_lm.blk.", "residual_lm.layers."),
        ("locenc.output_norm.", "feat_encoder.encoder.norm."), ("locenc.blk.", "feat_encoder.encoder.layers."), ("locenc.", "feat_encoder."),
        ("locdit.output_norm.", "feat_decoder.estimator.decoder.norm."), ("locdit.blk.", "feat_decoder.estimator.decoder.layers."), ("locdit.", "feat_decoder.estimator."),
        ("fsq.", "fsq_layer."), ("proj.enc_to_lm.", "enc_to_lm_proj."), ("proj.lm_to_dit.", "lm_to_dit_proj."), ("proj.res_to_dit.", "res_to_dit_proj."), ("stop.", ""),
    ];

    private static readonly (string Part, string Full)[] Parts =
    [
        (".attn_norm.weight", ".input_layernorm.weight"), (".attn_q.weight", ".self_attn.q_proj.weight"), (".attn_k.weight", ".self_attn.k_proj.weight"), (".attn_v.weight", ".self_attn.v_proj.weight"),
        (".attn_output.weight", ".self_attn.o_proj.weight"), (".ffn_norm.weight", ".post_attention_layernorm.weight"), (".ffn_gate.weight", ".mlp.gate_proj.weight"), (".ffn_up.weight", ".mlp.up_proj.weight"),
        (".ffn_down.weight", ".mlp.down_proj.weight"),
    ];
}
