using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class ModelHyperparamsTests
{
    [Fact]
    public void TensorSourceFeatureProbe_DetectsAttentionBias()
    {
        var source = new ProbeTensorSource(
            new Dictionary<string, object>
            {
                ["general.architecture"] = "qwen2",
                ["qwen2.block_count"] = 1,
                ["qwen2.embedding_length"] = 64,
                ["qwen2.context_length"] = 512,
                ["qwen2.vocab_size"] = 128,
                ["qwen2.attention.head_count"] = 4,
                ["qwen2.attention.head_count_kv"] = 2,
                ["qwen2.attention.key_length"] = 16,
                ["qwen2.rope.dimension_count"] = 16,
                ["qwen2.feed_forward_length"] = 128,
            },
            new GgufTensorInfo("blk.0.attn_q.bias", 1, [64], DType.Float32, 0));

        var hp = ArchitectureModelResolver.ResolveHyperparams(source);

        Assert.True(hp.HasAttnBias);
        Assert.False(hp.HasAttnOutputBias);
    }

    /// <summary>
    /// falcon-h1 (synthetic metadata; NOT real-weight evidence, the family is NotAdmitted). Every layer keeps attention, so no layer
    /// is a Mamba-2 replacement; the Mamba-2 mixer is marked as running beside attention in every layer.
    /// </summary>
    [Fact]
    public void FalconH1_EveryLayerKeepsAttentionAndAddsAParallelMamba2Mixer()
    {
        var source = new ProbeTensorSource(
            new Dictionary<string, object>
            {
                ["general.architecture"] = "falcon-h1",
                ["falcon-h1.block_count"] = 2,
                ["falcon-h1.embedding_length"] = 64,
                ["falcon-h1.context_length"] = 512,
                ["falcon-h1.vocab_size"] = 128,
                ["falcon-h1.attention.head_count"] = 4,
                ["falcon-h1.attention.head_count_kv"] = 2,
                ["falcon-h1.attention.key_length"] = 16,
                ["falcon-h1.rope.dimension_count"] = 16,
                ["falcon-h1.feed_forward_length"] = 128,
                ["falcon-h1.attention.layer_norm_rms_epsilon"] = 1e-5f,
                ["falcon-h1.ssm.conv_kernel"] = 4,
                ["falcon-h1.ssm.inner_size"] = 64,
                ["falcon-h1.ssm.state_size"] = 16,
                ["falcon-h1.ssm.time_step_rank"] = 4,
                ["falcon-h1.ssm.group_count"] = 1,
            },
            new GgufTensorInfo("blk.0.ssm_in.weight", 2, [64, 152], DType.Float32, 0));

        var hp = ArchitectureModelResolver.ResolveHyperparams(source);

        Assert.True(hp.Mamba2ParallelWithAttention);
        Assert.Null(hp.IsMamba2Layer);                  // no layer replaces attention
        Assert.False(hp.IsHybridSsm);                   // not the delta-rule (GDN) family
        Assert.NotNull(hp.Mamba2);
        Assert.Equal(64, hp.Mamba2!.InnerSize);
        Assert.Equal(16, hp.Mamba2.StateSize);
        Assert.Equal(4, hp.Mamba2.NumHeads);
    }

    /// <summary>A pass holds the running state of these layers once, so two requests in one batch would read each other's text (found 2027-01-01).</summary>
    [Fact]
    public void AModelWithARunningState_AnswersOneRequestAfterTheOther()
    {
        bool[] layers = [true, false];
        var descriptor = ArchitectureRegistry.All.Single(d => d.Id == "lfm2");
        Assert.True(descriptor.CanBatch(new ModelHyperparams(), turboQuant: false));
        Assert.All<ModelHyperparams>(
        [
            new() { IsShortConvLayer = layers }, new() { IsMamba1Layer = layers }, new() { IsMamba2Layer = layers }, new() { IsKdaLayer = layers }, new() { Mamba2ParallelWithAttention = true },
        ], hp => Assert.False(descriptor.CanBatch(hp, turboQuant: false)));
    }

    /// <summary>
    /// smallthinker (synthetic metadata). Routed experts are gated ReLU, the router reads
    /// the layer input before the attention norm (smallthinker.cpp: probs = ffn_gate_inp · inpL), and RoPE is NEOX (llama.cpp rope table, 36d818e16).
    /// </summary>
    [Fact]
    public void SmallThinker_UsesGatedReluExpertsLayerInputRouterAndNeoxRope()
    {
        var source = new ProbeTensorSource(
            new Dictionary<string, object>
            {
                ["general.architecture"] = "smallthinker",
                ["smallthinker.block_count"] = 2,
                ["smallthinker.embedding_length"] = 64,
                ["smallthinker.context_length"] = 512,
                ["smallthinker.vocab_size"] = 128,
                ["smallthinker.attention.head_count"] = 4,
                ["smallthinker.attention.head_count_kv"] = 2,
                ["smallthinker.attention.key_length"] = 16,
                ["smallthinker.rope.dimension_count"] = 16,
                ["smallthinker.feed_forward_length"] = 32,
                ["smallthinker.expert_feed_forward_length"] = 32,
                ["smallthinker.expert_count"] = 8,
                ["smallthinker.expert_used_count"] = 2,
            },
            new GgufTensorInfo("blk.0.ffn_gate_inp.weight", 2, [64, 8], DType.Float32, 0));

        var hp = ArchitectureModelResolver.ResolveHyperparams(source);

        Assert.True(hp.IsMoE);
        Assert.True(hp.ExpertGatedRelu);
        Assert.True(hp.MoeRouterFromLayerInput);
        Assert.True(hp.IsNeoxRope);
    }

    /// <summary>granitehybrid is unchanged: it replaces attention in its recurrent layers and is not the parallel family.</summary>
    [Fact]
    public void GraniteHybrid_StaysAReplacementMamba2Family_NotParallel()
    {
        var source = new ProbeTensorSource(
            new Dictionary<string, object>
            {
                ["general.architecture"] = "granitehybrid",
                ["granitehybrid.block_count"] = 2,
                ["granitehybrid.embedding_length"] = 64,
                ["granitehybrid.context_length"] = 512,
                ["granitehybrid.vocab_size"] = 128,
                ["granitehybrid.attention.head_count"] = 4,
                ["granitehybrid.attention.head_count_kv"] = new List<int> { 0, 2 },
                ["granitehybrid.attention.key_length"] = 16,
                ["granitehybrid.rope.dimension_count"] = 16,
                ["granitehybrid.feed_forward_length"] = 128,
                ["granitehybrid.attention.layer_norm_rms_epsilon"] = 1e-5f,
                ["granitehybrid.ssm.conv_kernel"] = 4,
                ["granitehybrid.ssm.inner_size"] = 64,
                ["granitehybrid.ssm.state_size"] = 16,
                ["granitehybrid.ssm.time_step_rank"] = 4,
                ["granitehybrid.ssm.group_count"] = 1,
            },
            new GgufTensorInfo("blk.0.ssm_in.weight", 2, [64, 152], DType.Float32, 0));

        var hp = ArchitectureModelResolver.ResolveHyperparams(source);

        Assert.False(hp.Mamba2ParallelWithAttention);
        Assert.NotNull(hp.IsMamba2Layer);               // layer 0 (kv 0) is a Mamba-2 replacement
        Assert.True(hp.IsMamba2Layer![0]);
        Assert.False(hp.IsMamba2Layer[1]);
    }

    [Fact]
    public void Qwen35Moe_PopulatesGdnConfigAndLayerTypeMask()
    {
        // Minimal metadata mirroring the qwen35moe GGUF (Qwen3.6-35B-A3B).
        var md = new Dictionary<string, object>
        {
            ["general.architecture"]                            = "qwen35moe",
            ["qwen35moe.block_count"]                           = 40,
            ["qwen35moe.embedding_length"]                      = 2048,
            ["qwen35moe.context_length"]                        = 262_144,
            ["qwen35moe.vocab_size"]                            = (ulong)248_320,
            ["qwen35moe.attention.head_count"]                  = 16,
            ["qwen35moe.attention.head_count_kv"]               = 2,
            ["qwen35moe.attention.key_length"]                  = 256,
            ["qwen35moe.attention.value_length"]                = 256,
            ["qwen35moe.attention.layer_norm_rms_epsilon"]      = 1e-6f,
            ["qwen35moe.full_attention_interval"]               = 4,
            ["qwen35moe.rope.dimension_count"]                  = 64,
            ["qwen35moe.rope.freq_base"]                        = 1e7f,
            ["qwen35moe.expert_count"]                          = 256,
            ["qwen35moe.expert_used_count"]                     = 8,
            ["qwen35moe.expert_feed_forward_length"]            = 512,
            ["qwen35moe.ssm.conv_kernel"]                       = 4,
            ["qwen35moe.ssm.group_count"]                       = 16,
            ["qwen35moe.ssm.inner_size"]                        = 4096,
            ["qwen35moe.ssm.state_size"]                        = 128,
            ["qwen35moe.ssm.time_step_rank"]                    = 32,
        };

        var hp = OpenTail.Stingray.Engine.ArchitectureModelResolver.ResolveHyperparams(md);

        Assert.True(hp.IsHybridSsm);
        Assert.True(hp.IsMoE);
        Assert.True(hp.IsNeoxRope);
        Assert.Equal(64, hp.RopeDim);
        Assert.Equal(256, hp.HeadDim);                  // from key_length, full-attn head dim
        Assert.Equal(40, hp.NumLayers);
        Assert.Equal(256, hp.NumExperts);
        Assert.Equal(8, hp.NumActiveExperts);

        // Layer-type mask: full attention at (i+1) % 4 == 0.
        Assert.NotNull(hp.LayerTypes);
        Assert.Equal(40, hp.LayerTypes!.Count);
        int attnCount = 0, gdnCount = 0;
        for (int i = 0; i < 40; i++)
        {
            bool expectAttn = ((i + 1) % 4) == 0;
            var expected = expectAttn ? LayerType.Attention : LayerType.GatedDeltaNet;
            Assert.Equal(expected, hp.LayerTypes[i]);
            if (expectAttn) attnCount++; else gdnCount++;
        }
        Assert.Equal(10, attnCount);
        Assert.Equal(30, gdnCount);

        // Spot check the attn indices match the observed file.
        Assert.Equal(LayerType.Attention,     hp.LayerTypes[3]);
        Assert.Equal(LayerType.Attention,     hp.LayerTypes[39]);
        Assert.Equal(LayerType.GatedDeltaNet, hp.LayerTypes[0]);
        Assert.Equal(LayerType.GatedDeltaNet, hp.LayerTypes[38]);

        // GdnConfig: derived dims should match the observed tensor shapes.
        Assert.NotNull(hp.Gdn);
        var gdn = hp.Gdn!;
        Assert.Equal(16,   gdn.NumKHeads);
        Assert.Equal(32,   gdn.NumVHeads);
        Assert.Equal(128,  gdn.HeadDim);
        Assert.Equal(4096, gdn.InnerSize);
        Assert.Equal(4,    gdn.ConvKernel);
        Assert.Equal(4,    gdn.FullAttentionInterval);
        Assert.Equal(2048, gdn.KeyDim);                  // 16 * 128
        Assert.Equal(4096, gdn.ValueDim);                // 32 * 128
        Assert.Equal(8192, gdn.ConvChannels);            // 2*2048 + 4096 — matches ssm_conv1d [4, 8192]
    }

    [Fact]
    public void NonHybridModel_HasNullLayerTypesAndGdn()
    {
        var md = new Dictionary<string, object>
        {
            ["general.architecture"]                       = "qwen3",
            ["qwen3.block_count"]                          = 28,
            ["qwen3.embedding_length"]                     = 2048,
            ["qwen3.attention.head_count"]                 = 16,
            ["qwen3.attention.head_count_kv"]              = 8,
            ["qwen3.attention.key_length"]                 = 128,
            ["qwen3.attention.layer_norm_rms_epsilon"]     = 1e-5f,
        };

        var hp = OpenTail.Stingray.Engine.ArchitectureModelResolver.ResolveHyperparams(md);

        Assert.False(hp.IsHybridSsm);
        Assert.Null(hp.LayerTypes);
        Assert.Null(hp.Gdn);
        // RopeDim falls back to HeadDim when no rope.dimension_count is present.
        Assert.Equal(hp.HeadDim, hp.RopeDim);
    }

    private sealed unsafe class ProbeTensorSource : IModelTensorSource
    {
        private readonly Dictionary<string, GgufTensorInfo> _tensors;

        public ProbeTensorSource(IReadOnlyDictionary<string, object> metadata, params GgufTensorInfo[] tensors)
        {
            Metadata = metadata;
            _tensors = tensors.ToDictionary(tensor => tensor.Name, StringComparer.Ordinal);
            Tensors = tensors;
        }

        public IReadOnlyList<GgufTensorInfo> Tensors { get; }
        public IReadOnlyDictionary<string, object> Metadata { get; }

        public GgufTensorInfo? FindTensor(string name) =>
            _tensors.TryGetValue(name, out var tensor) ? tensor : null;

        public ReadOnlySpan<byte> GetTensorData(GgufTensorInfo tensor) =>
            throw new NotSupportedException("Feature detection does not read tensor bytes.");

        public byte* GetTensorDataPtr(GgufTensorInfo tensor) =>
            throw new NotSupportedException("Feature detection does not read tensor bytes.");
    }
}
