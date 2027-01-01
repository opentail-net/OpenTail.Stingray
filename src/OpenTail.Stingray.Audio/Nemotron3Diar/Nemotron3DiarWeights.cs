using System.Text.Json;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.Nemotron3Diar;

/// <summary>The model's own geometry, read from the embedded <c>config.json</c>; other sizes of this family load the same way.</summary>
internal sealed record Nemotron3DiarModelConfig(
    int NumSpeakers,
    int FeatIn,
    int HiddenSize,
    int IntermediateSize,
    int Heads,
    int Layers,
    int SubsamplingFactor,
    float RopeTheta,
    float LayerNormEps,
    int HeadHiddenSize,
    int UpsampleFactor,
    int UpsampleKernelSize,
    Nemotron3DiarStreamingConfig Streaming);

/// <summary>The front-end geometry, read from the embedded <c>processor_config.json</c>.</summary>
internal sealed record Nemotron3DiarFeatureConfig(int SampleRate, int NFft, int WinLength, int HopLength, int NumMelBins, float Preemphasis);

internal readonly record struct Nemotron3DiarNorm(float[] Weight, float[] Bias);

internal readonly record struct Nemotron3DiarLinear(DenseMatrix Weight, float[] Bias);

/// <summary>
/// The tensors of one Nemotron 3 Diarization GGUF: the front-end filterbank, the encoder and the speaker head, in the precision the file has them in.
/// The model's geometry comes from the file's own JSON, not from constants.
/// </summary>
internal sealed class Nemotron3DiarWeights : IDisposable
{
    private readonly GgufModel _model;

    private Nemotron3DiarWeights(
        GgufModel model,
        Nemotron3DiarModelConfig config,
        Nemotron3DiarFeatureConfig feature,
        float[] melFilterbank,
        float[] silenceEmbedding,
        DenseMatrix preEncode,
        Nemotron3DiarNorm embedNorm,
        CodecTransformerKernels.GeluLayerWeights[] layers,
        Nemotron3DiarNorm finalNorm,
        Nemotron3DiarLinear encoderProjection,
        Nemotron3DiarLinear subpixel,
        Nemotron3DiarLinear headHidden,
        Nemotron3DiarLinear speakerHead)
    {
        _model = model;
        Config = config;
        Feature = feature;
        MelFilterbank = melFilterbank;
        SilenceEmbedding = silenceEmbedding;
        PreEncode = preEncode;
        EmbedNorm = embedNorm;
        Layers = layers;
        FinalNorm = finalNorm;
        EncoderProjection = encoderProjection;
        Subpixel = subpixel;
        HeadHidden = headHidden;
        SpeakerHead = speakerHead;
    }

    public Nemotron3DiarModelConfig Config { get; }
    public Nemotron3DiarFeatureConfig Feature { get; }
    public float[] MelFilterbank { get; }
    public float[] SilenceEmbedding { get; }
    public DenseMatrix PreEncode { get; }
    public Nemotron3DiarNorm EmbedNorm { get; }
    public CodecTransformerKernels.GeluLayerWeights[] Layers { get; }
    public Nemotron3DiarNorm FinalNorm { get; }
    public Nemotron3DiarLinear EncoderProjection { get; }

    /// <summary>The subpixel convolution as one layer over a row and its neighbours side by side: [out, tap * in].</summary>
    public Nemotron3DiarLinear Subpixel { get; }
    public Nemotron3DiarLinear HeadHidden { get; }
    public Nemotron3DiarLinear SpeakerHead { get; }

    public static Nemotron3DiarWeights Load(string ggufPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(ggufPath);
        var model = GgufModel.Open(ggufPath);
        try
        {
            var config = ParseModelConfig(AudioCppEmbeddedFiles.Get(model, "config.json"));
            var feature = ParseFeatureConfig(AudioCppEmbeddedFiles.Get(model, "processor_config.json"));
            var source = new AudioCppPackedTensorSource(model);

            int hidden = config.HiddenSize;
            int intermediate = config.IntermediateSize;
            int stacked = config.FeatIn * config.SubsamplingFactor;
            int headHidden = config.HeadHiddenSize;
            int speakers = config.NumSpeakers;
            int taps = config.UpsampleKernelSize;

            float[] Vector(string name, int count) => source.GetRawInfo(name).ElementCount == count
                ? source.GetTensor(name)
                : throw new InvalidDataException($"Nemotron 3 Diarization tensor '{name}' does not hold {count} values.");
            DenseMatrix Matrix(string name, int outDim, int inDim) => source.GetStepMatrixInFile(name, outDim, inDim);
            Nemotron3DiarNorm Norm(string prefix, int dim) => new(Vector(prefix + ".weight", dim), Vector(prefix + ".bias", dim));
            Nemotron3DiarLinear Linear(string prefix, int outDim, int inDim) => new(Matrix(prefix + ".weight", outDim, inDim), Vector(prefix + ".bias", outDim));

            var layers = new CodecTransformerKernels.GeluLayerWeights[config.Layers];
            for (int index = 0; index < layers.Length; index++)
            {
                string prefix = $"encoder.layers.{index}";
                Nemotron3DiarNorm before = Norm(prefix + ".norm1", hidden), between = Norm(prefix + ".norm2", hidden);
                Nemotron3DiarLinear output = Linear(prefix + ".attn.out_proj", hidden, hidden), up = Linear(prefix + ".ffn.net.0", intermediate, hidden),
                    down = Linear(prefix + ".ffn.net.3", hidden, intermediate);
                layers[index] = new(before.Weight, before.Bias, Matrix(prefix + ".attn.w_qkv.weight", 3 * hidden, hidden), output.Weight, null,
                    between.Weight, between.Bias, up.Weight, down.Weight, null, output.Bias, up.Bias, down.Bias);
            }

            // The file has the subpixel weight as [out, in, tap].
            int upsampled = headHidden * config.UpsampleFactor;
            float[] stored = Vector("sortformer_modules.subpixel_upsample.weight", upsampled * headHidden * taps), turned = new float[stored.Length];
            for (int output = 0; output < upsampled; output++)
                for (int input = 0; input < headHidden; input++)
                    for (int tap = 0; tap < taps; tap++)
                        turned[(output * taps + tap) * headHidden + input] = stored[(output * headHidden + input) * taps + tap];

            return new Nemotron3DiarWeights(
                model,
                config,
                feature,
                Vector("preprocessor.fb", feature.NumMelBins * (feature.NFft / 2 + 1)),
                Vector("sortformer_modules.learnable_sil_emb", hidden),
                preEncode: Matrix("encoder.pre_encode.proj.weight", hidden, stacked),
                embedNorm: Norm("encoder.embed_norm", hidden),
                layers: layers,
                finalNorm: Norm("encoder.final_norm", hidden),
                encoderProjection: Linear("sortformer_modules.encoder_proj", headHidden, hidden),
                subpixel: new(DenseMatrix.Create(turned, upsampled, taps * headHidden, DensePrecision.NativeBf16), Vector("sortformer_modules.subpixel_upsample.bias", upsampled)),
                headHidden: Linear("sortformer_modules.first_hidden_to_hidden", headHidden, headHidden),
                speakerHead: Linear("sortformer_modules.single_hidden_to_spks", speakers, headHidden));
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    public void Dispose() => _model.Dispose();

    private static Nemotron3DiarModelConfig ParseModelConfig(byte[] json)
    {
        using var document = JsonDocument.Parse(json);
        var root = document.RootElement;
        var encoder = root.GetProperty("encoder");
        var head = root.GetProperty("head");
        var streaming = root.GetProperty("streaming");
        var config = new Nemotron3DiarModelConfig(
            NumSpeakers: root.GetProperty("num_speakers").GetInt32(),
            FeatIn: encoder.GetProperty("feat_in").GetInt32(),
            HiddenSize: encoder.GetProperty("hidden_size").GetInt32(),
            IntermediateSize: encoder.GetProperty("intermediate_size").GetInt32(),
            Heads: encoder.GetProperty("num_attention_heads").GetInt32(),
            Layers: encoder.GetProperty("num_hidden_layers").GetInt32(),
            SubsamplingFactor: encoder.GetProperty("subsampling_factor").GetInt32(),
            RopeTheta: encoder.GetProperty("rope_theta").GetSingle(),
            LayerNormEps: encoder.GetProperty("layer_norm_eps").GetSingle(),
            HeadHiddenSize: head.GetProperty("hidden_size").GetInt32(),
            UpsampleFactor: head.GetProperty("upsample_factor").GetInt32(),
            UpsampleKernelSize: head.GetProperty("upsample_kernel_size").GetInt32(),
            Streaming: new Nemotron3DiarStreamingConfig
            {
                SpkcacheLen = streaming.GetProperty("spkcache_len").GetInt32(),
                FifoLen = streaming.GetProperty("fifo_len").GetInt32(),
                ChunkLen = streaming.GetProperty("chunk_len").GetInt32(),
                ChunkLeftContext = streaming.GetProperty("chunk_left_context").GetInt32(),
                ChunkRightContext = streaming.GetProperty("chunk_right_context").GetInt32(),
                SpkcacheUpdatePeriod = streaming.GetProperty("spkcache_update_period").GetInt32(),
                SpkcacheSilFramesPerSpeaker = streaming.GetProperty("spkcache_sil_frames_per_spk").GetInt32(),
                PredScoreThreshold = streaming.GetProperty("pred_score_threshold").GetSingle(),
                ScoresBoostLatest = streaming.GetProperty("scores_boost_latest").GetSingle(),
                StrongBoostRate = streaming.GetProperty("strong_boost_rate").GetSingle(),
                WeakBoostRate = streaming.GetProperty("weak_boost_rate").GetSingle(),
                MinPosScoresRate = streaming.GetProperty("min_pos_scores_rate").GetSingle(),
                MaxIndex = streaming.GetProperty("max_index").GetInt32(),
            });
        // The reference refuses other speaker counts, the full-resolution head and mismatched subsampling; so does this port.
        if (config.NumSpeakers != 8 || !root.GetProperty("high_resolution").GetBoolean() ||
            config.SubsamplingFactor != config.UpsampleFactor)
            throw new NotSupportedException("Nemotron 3 Diarization configuration is unsupported");
        return config;
    }

    private static Nemotron3DiarFeatureConfig ParseFeatureConfig(byte[] json)
    {
        using var document = JsonDocument.Parse(json);
        var feature = document.RootElement.GetProperty("feature_extractor");
        return new Nemotron3DiarFeatureConfig(
            SampleRate: feature.GetProperty("sampling_rate").GetInt32(),
            NFft: feature.GetProperty("n_fft").GetInt32(),
            WinLength: feature.GetProperty("win_length").GetInt32(),
            HopLength: feature.GetProperty("hop_length").GetInt32(),
            NumMelBins: feature.GetProperty("feature_size").GetInt32(),
            Preemphasis: feature.GetProperty("preemphasis").GetSingle());
    }
}
