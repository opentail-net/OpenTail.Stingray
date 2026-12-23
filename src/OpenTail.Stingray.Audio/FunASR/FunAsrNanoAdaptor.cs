
namespace OpenTail.Stingray.Audio.FunASR;

/// <summary>
/// Real weight loader + forward pass for Fun-ASR-Nano-2512's audio adaptor/projector
/// (`model.multi_modal_projector.*`/`model.audio_adaptor.blocks.*` in the real packed GGUF),
/// transcribed directly from `examples/audio.cpp/src/models/fun_asr_nano/adaptor.cpp` (not
/// guessed). Real pipeline: `Linear(512-&gt;2048,bias) -&gt; ReLU -&gt; Linear(2048-&gt;1024,bias)` (bridges
/// the SAN-M encoder's 512-dim output into the Qwen3 LLM's 1024-dim embedding space) -&gt; 2 standard
/// (non-SANM) post-LN transformer blocks (`LayerNorm -&gt; QKV+bias -&gt; non-causal MHA -&gt; out_proj+bias
/// -&gt; residual` then `LayerNorm -&gt; Linear+bias -&gt; ReLU -&gt; Linear+bias -&gt; residual`), real config
/// confirmed directly from the real `FunAudioLLM/Fun-ASR-Nano-2512-hf` `config.json`:
/// `adaptor_config.hidden_size=1024` (== `text_config.hidden_size`), `num_attention_heads=8`,
/// `intermediate_size=256` (== `text_config.hidden_size/4`), `num_hidden_layers=2`,
/// `projector_hidden_size=2048`.
/// </summary>
public sealed class FunAsrNanoAdaptorWeights
{
    public const int EncoderDim = FunAsrNanoEncoderWeights.DModel; // 512
    public const int ProjectorHiddenSize = 2048;
    public const int DModel = 1024; // == Qwen3 LLM hidden_size
    public const int AttentionHeads = 8;
    public const int FfnDim = 256; // == DModel/4
    public const int Layers = 2;
    public const float LayerNormEps = 1e-5f;

    public float[] Projector1Weight { get; } // [2048, 512]
    public float[] Projector1Bias { get; }
    public float[] Projector2Weight { get; } // [1024, 2048]
    public float[] Projector2Bias { get; }
    public FunAsrNanoAdaptorLayerWeights[] Layers1 { get; }

    public FunAsrNanoAdaptorWeights(Rvc.RvcPackedTensorSource source)
    {
        const string projectorRoot = "model.multi_modal_projector.";
        Projector1Weight = source.GetTensor(projectorRoot + "linear_1.weight");
        Projector1Bias = source.GetTensor(projectorRoot + "linear_1.bias");
        Projector2Weight = source.GetTensor(projectorRoot + "linear_2.weight");
        Projector2Bias = source.GetTensor(projectorRoot + "linear_2.bias");

        string blockRoot = source.HasTensor("model.audio_adaptor.blocks.0.self_attn.q_proj.weight")
            ? "model.audio_adaptor.blocks."
            : "model.multi_modal_projector.blocks.";

        Layers1 = new FunAsrNanoAdaptorLayerWeights[Layers];
        for (int i = 0; i < Layers; i++)
        {
            string p = $"{blockRoot}{i}";
            Layers1[i] = new FunAsrNanoAdaptorLayerWeights
            {
                AttnNormWeight = source.GetTensor($"{p}.self_attn_layer_norm.weight"),
                AttnNormBias = source.GetTensor($"{p}.self_attn_layer_norm.bias"),
                QWeight = source.GetTensor($"{p}.self_attn.q_proj.weight"),
                QBias = source.GetTensor($"{p}.self_attn.q_proj.bias"),
                KWeight = source.GetTensor($"{p}.self_attn.k_proj.weight"),
                KBias = source.GetTensor($"{p}.self_attn.k_proj.bias"),
                VWeight = source.GetTensor($"{p}.self_attn.v_proj.weight"),
                VBias = source.GetTensor($"{p}.self_attn.v_proj.bias"),
                OutWeight = source.GetTensor($"{p}.self_attn.out_proj.weight"),
                OutBias = source.GetTensor($"{p}.self_attn.out_proj.bias"),
                FinalNormWeight = source.GetTensor($"{p}.final_layer_norm.weight"),
                FinalNormBias = source.GetTensor($"{p}.final_layer_norm.bias"),
                Fc1Weight = source.GetTensor($"{p}.fc1.weight"),
                Fc1Bias = source.GetTensor($"{p}.fc1.bias"),
                Fc2Weight = source.GetTensor($"{p}.fc2.weight"),
                Fc2Bias = source.GetTensor($"{p}.fc2.bias"),
            };
        }
    }
}

public sealed class FunAsrNanoAdaptorLayerWeights
{
    public float[] AttnNormWeight { get; set; } = [];
    public float[] AttnNormBias { get; set; } = [];
    public float[] QWeight { get; set; } = [];
    public float[] QBias { get; set; } = [];
    public float[] KWeight { get; set; } = [];
    public float[] KBias { get; set; } = [];
    public float[] VWeight { get; set; } = [];
    public float[] VBias { get; set; } = [];
    public float[] OutWeight { get; set; } = [];
    public float[] OutBias { get; set; } = [];
    public float[] FinalNormWeight { get; set; } = [];
    public float[] FinalNormBias { get; set; } = [];
    public float[] Fc1Weight { get; set; } = [];
    public float[] Fc1Bias { get; set; } = [];
    public float[] Fc2Weight { get; set; } = [];
    public float[] Fc2Bias { get; set; } = [];
}

public static class FunAsrNanoAdaptor
{
    /// <summary>encoderOutput is per-frame [T][512] from <see cref="FunAsrNanoEncoder"/>. Returns
    /// per-frame audio embeddings [T][1024] ready to splice into the Qwen3 LLM's token embedding
    /// sequence.</summary>
    public static float[][] Forward(FunAsrNanoAdaptorWeights w, float[][] encoderOutput)
    {
        var h = DenseKernels.LinearBatchedRows(encoderOutput, w.Projector1Weight, w.Projector1Bias, FunAsrNanoAdaptorWeights.EncoderDim, FunAsrNanoAdaptorWeights.ProjectorHiddenSize);
        foreach (var row in h) TensorPrimitives.Max(row, 0f, row);
        var hidden = DenseKernels.LinearBatchedRows(h, w.Projector2Weight, w.Projector2Bias, FunAsrNanoAdaptorWeights.ProjectorHiddenSize, FunAsrNanoAdaptorWeights.DModel);

        foreach (var layer in w.Layers1)
            hidden = Block(hidden, layer);
        return hidden;
    }

    private static float[][] Block(float[][] input, FunAsrNanoAdaptorLayerWeights w)
    {
        const int dModel = FunAsrNanoAdaptorWeights.DModel;
        var normed = DenseKernels.LayerNormRows(input, w.AttnNormWeight, w.AttnNormBias, FunAsrNanoAdaptorWeights.LayerNormEps);
        var q = DenseKernels.LinearBatchedRows(normed, w.QWeight, w.QBias, dModel, dModel);
        var k = DenseKernels.LinearBatchedRows(normed, w.KWeight, w.KBias, dModel, dModel);
        var v = DenseKernels.LinearBatchedRows(normed, w.VWeight, w.VBias, dModel, dModel);
        var residual = DenseKernels.LinearBatchedRows(DenseKernels.AttentionRows(q, k, v, FunAsrNanoAdaptorWeights.AttentionHeads), w.OutWeight, w.OutBias, dModel, dModel);
        for (int i = 0; i < residual.Length; i++) TensorPrimitives.Add(residual[i], input[i], residual[i]);

        var ffnNorm = DenseKernels.LayerNormRows(residual, w.FinalNormWeight, w.FinalNormBias, FunAsrNanoAdaptorWeights.LayerNormEps);
        return DenseKernels.ReluFeedForwardRows(residual, ffnNorm, w.Fc1Weight, w.Fc1Bias, w.Fc2Weight, w.Fc2Bias);
    }
}
