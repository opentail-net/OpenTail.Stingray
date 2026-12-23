
namespace OpenTail.Stingray.Audio.FunASR;

/// <summary>
/// Real SAN-M (Self-Attention + FSMN-augmented) block for the CURRENT Fun-ASR-Nano-2512
/// architecture's audio tower, transcribed directly from
/// `examples/audio.cpp/src/framework/modules/speech_encoders/sanm.cpp`'s
/// `build_block`/`build_attention_branch`/`build_ffn_residual` (not guessed) -- NOT the same
/// architecture as the old CIF-Paraformer files in this same folder (`FunAsrEncoder.cs` et al),
/// which target a different, no-longer-published checkpoint format; see
/// `docs/audio-review-progress.md`'s "FunASR-nano" section for the full correction. Real per-block
/// math: `LayerNorm -> {Q,K,V=Linear(bias)} -> standard non-causal scaled-dot-product attention ->
/// Linear(bias) out-projection` ADDED to `FSMN depthwise-conv1d(V, kernel, causal-symmetric pad,
/// NO bias) + V` (the FSMN "memory" branch operates on V, not the attention output), then
/// (for residual blocks only) added to the block's own input, then a real post-LN FFN
/// (`LayerNorm -> Linear(bias) -> ReLU -> Linear(bias)`, added to its own input).
/// </summary>
public static class FunAsrNanoSanmBlock
{
    /// <summary>Stem/projection block: input_size may differ from model_size, so there is NO
    /// input-to-output residual add around the attention branch (only the FFN has its own
    /// internal residual, added to the attention branch's own output).</summary>
    public static float[][] ProjectionBlock(float[][] input, FunAsrNanoSanmWeights w, int inputSize, int modelSize, int numHeads, int ffnSize, int kernelSize, float eps)
        => Build(input, w, inputSize, modelSize, numHeads, ffnSize, kernelSize, eps, addInputResidual: false);

    /// <summary>Main/timestamp layer block: input_size == model_size, with the attention branch's
    /// output added to the block's own input before the FFN.</summary>
    public static float[][] ResidualBlock(float[][] input, FunAsrNanoSanmWeights w, int modelSize, int numHeads, int ffnSize, int kernelSize, float eps)
        => Build(input, w, modelSize, modelSize, numHeads, ffnSize, kernelSize, eps, addInputResidual: true);

    private static float[][] Build(float[][] input, FunAsrNanoSanmWeights w, int inputSize, int modelSize, int numHeads, int ffnSize, int kernelSize, float eps, bool addInputResidual)
    {
        var normed = DenseKernels.LayerNormRows(input, w.SelfAttnLayerNormWeight, w.SelfAttnLayerNormBias, eps);
        var q = DenseKernels.LinearBatchedRows(normed, w.QWeight, w.QBias, inputSize, modelSize);
        var k = DenseKernels.LinearBatchedRows(normed, w.KWeight, w.KBias, inputSize, modelSize);
        var v = DenseKernels.LinearBatchedRows(normed, w.VWeight, w.VBias, inputSize, modelSize);
        var residual = DenseKernels.LinearBatchedRows(DenseKernels.AttentionRows(q, k, v, numHeads), w.OutWeight, w.OutBias, modelSize, modelSize);

        // The FSMN memory: a depthwise convolution over V, odd kernel, "same" padding, no bias; V itself is added too.
        var memory = ConformerKernels.DepthwiseRows(v, w.FsmnConvWeight, bias: null, kernelSize, pad: (kernelSize - 1) / 2);
        for (int i = 0; i < residual.Length; i++)
        {
            TensorPrimitives.Add(residual[i], memory[i], residual[i]);
            TensorPrimitives.Add(residual[i], v[i], residual[i]);
            if (addInputResidual) TensorPrimitives.Add(residual[i], input[i], residual[i]);
        }

        var ffnNorm = DenseKernels.LayerNormRows(residual, w.FinalLayerNormWeight, w.FinalLayerNormBias, eps);
        return DenseKernels.ReluFeedForwardRows(residual, ffnNorm, w.Fc1Weight, w.Fc1Bias, w.Fc2Weight, w.Fc2Bias);
    }
}

public sealed class FunAsrNanoSanmWeights
{
    public float[] SelfAttnLayerNormWeight { get; set; } = [];
    public float[] SelfAttnLayerNormBias { get; set; } = [];
    public float[] QWeight { get; set; } = [];
    public float[] QBias { get; set; } = [];
    public float[] KWeight { get; set; } = [];
    public float[] KBias { get; set; } = [];
    public float[] VWeight { get; set; } = [];
    public float[] VBias { get; set; } = [];
    public float[] OutWeight { get; set; } = [];
    public float[] OutBias { get; set; } = [];
    public float[] FsmnConvWeight { get; set; } = []; // [modelSize, 1, kernelSize], no bias
    public float[] FinalLayerNormWeight { get; set; } = [];
    public float[] FinalLayerNormBias { get; set; } = [];
    public float[] Fc1Weight { get; set; } = [];
    public float[] Fc1Bias { get; set; } = [];
    public float[] Fc2Weight { get; set; } = [];
    public float[] Fc2Bias { get; set; } = [];
}
