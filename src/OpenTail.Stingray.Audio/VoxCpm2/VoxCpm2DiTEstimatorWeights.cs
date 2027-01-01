using System.Collections.Concurrent;
using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>Real weights for VoxCPM2's DiT estimator (the flow-matching velocity-field network),
/// ported from `generator.cpp`'s `VoxCPM2DiTEstimatorRuntime::Impl::build` (not guessed). Real
/// prefix `weights/feat_decoder.estimator.*`; the transformer decoder shares the exact same
/// config shape (hence weight struct) as the local encoder's stack, see
/// <see cref="VoxCpm2MiniCpmBidirectionalStack"/>.</summary>
public sealed class VoxCpm2DiTEstimatorWeights
{
    public required float[] InProjWeight { get; init; } // [hiddenDim, featDim]
    public required float[] InProjBias { get; init; }
    public required float[] CondProjWeight { get; init; } // [hiddenDim, featDim]
    public required float[] CondProjBias { get; init; }
    public required float[] TimeMlp1Weight { get; init; } // [hiddenDim, hiddenDim]
    public required float[] TimeMlp1Bias { get; init; }
    public required float[] TimeMlp2Weight { get; init; }
    public required float[] TimeMlp2Bias { get; init; }
    public required float[] DeltaTimeMlp1Weight { get; init; }
    public required float[] DeltaTimeMlp1Bias { get; init; }
    public required float[] DeltaTimeMlp2Weight { get; init; }
    public required float[] DeltaTimeMlp2Bias { get; init; }
    public required VoxCpm2MiniCpmLayerWeights[] DecoderLayers { get; init; }
    public required float[] DecoderNorm { get; init; }
    public required float[] OutProjWeight { get; init; } // [featDim, hiddenDim]
    public required float[] OutProjBias { get; init; }

    private readonly ConcurrentDictionary<(float Time, float Delta), float[]> _timeRows = new();

    /// <summary>The row that tells the network the time. Every patch goes through the same few times, so each is worked out once. Not to be changed.</summary>
    internal float[] TimeRow(float time, float delta) => _timeRows.GetOrAdd((time, delta), at =>
    {
        var row = Embed(at.Time, TimeMlp1Weight, TimeMlp1Bias, TimeMlp2Weight, TimeMlp2Bias);
        TensorPrimitives.Add(row, Embed(at.Delta, DeltaTimeMlp1Weight, DeltaTimeMlp1Bias, DeltaTimeMlp2Weight, DeltaTimeMlp2Bias), row);
        return row;
    });

    private static float[] Embed(float value, float[] weight1, float[] bias1, float[] weight2, float[] bias2)
    {
        const int size = VoxCpm2MiniCpmBidirectionalStack.HiddenDim;
        float[] row = VoxCpm2MiniCpmBidirectionalStack.Linear(VoxCpm2DiTEstimator.SinusoidalTimeEmbedding(value, size), weight1, bias1, size, size);
        DenseKernels.SiluInPlace(row);
        return VoxCpm2MiniCpmBidirectionalStack.Linear(row, weight2, bias2, size, size);
    }

    public static VoxCpm2DiTEstimatorWeights Load(int numLayers, AudioCppPackedTensorSource source, float[]? ropeFactors = null)
    {
        Func<string, float[]> get = source.GetTensor;
        var layers = new VoxCpm2MiniCpmLayerWeights[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            string p = $"weights/feat_decoder.estimator.decoder.layers.{i}.";
            layers[i] = new VoxCpm2MiniCpmLayerWeights(name => get(p + name), (name, outDim, inDim) => source.GetMatrix(p + name, outDim, inDim), ropeFactors);
        }

        return new VoxCpm2DiTEstimatorWeights
        {
            InProjWeight = get("weights/feat_decoder.estimator.in_proj.weight"),
            InProjBias = get("weights/feat_decoder.estimator.in_proj.bias"),
            CondProjWeight = get("weights/feat_decoder.estimator.cond_proj.weight"),
            CondProjBias = get("weights/feat_decoder.estimator.cond_proj.bias"),
            TimeMlp1Weight = get("weights/feat_decoder.estimator.time_mlp.linear_1.weight"),
            TimeMlp1Bias = get("weights/feat_decoder.estimator.time_mlp.linear_1.bias"),
            TimeMlp2Weight = get("weights/feat_decoder.estimator.time_mlp.linear_2.weight"),
            TimeMlp2Bias = get("weights/feat_decoder.estimator.time_mlp.linear_2.bias"),
            DeltaTimeMlp1Weight = get("weights/feat_decoder.estimator.delta_time_mlp.linear_1.weight"),
            DeltaTimeMlp1Bias = get("weights/feat_decoder.estimator.delta_time_mlp.linear_1.bias"),
            DeltaTimeMlp2Weight = get("weights/feat_decoder.estimator.delta_time_mlp.linear_2.weight"),
            DeltaTimeMlp2Bias = get("weights/feat_decoder.estimator.delta_time_mlp.linear_2.bias"),
            DecoderLayers = layers,
            DecoderNorm = get("weights/feat_decoder.estimator.decoder.norm.weight"),
            OutProjWeight = get("weights/feat_decoder.estimator.out_proj.weight"),
            OutProjBias = get("weights/feat_decoder.estimator.out_proj.bias"),
        };
    }
}
