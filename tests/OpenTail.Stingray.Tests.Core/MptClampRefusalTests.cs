using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// The MPT descriptor refuses a GGUF that sets <c>attention.clamp_kqv</c> (the QKV clamp is not implemented in this engine), and accepts one
/// that does not, setting the bias-free LayerNorm and no RoPE. Reads the descriptor's semantics directly (no model file needed).
/// </summary>
public sealed unsafe class MptClampRefusalTests
{
    [Fact]
    public void Mpt_RefusesAFileThatSetsAttentionClampKqv()
    {
        var hp = Hyperparams(clampKqv: 8f);

        var ex = Assert.Throws<NotSupportedException>(() => MptArchitecture.Descriptor.ApplyModelSemantics!(Context(hp)));

        Assert.Contains("clamp_kqv", ex.Message);
    }

    [Fact]
    public void Mpt_AcceptsAFileWithoutTheClampAndSetsLayerNormAndNoRope()
    {
        var hp = Hyperparams(clampKqv: 0f);

        var result = MptArchitecture.Descriptor.ApplyModelSemantics!(Context(hp));

        Assert.True(result.UsesLayerNorm);
        Assert.Equal(1, result.NoRopeLayerStep);
    }

    private static ModelHyperparams Hyperparams(float clampKqv) => new()
    {
        EmbeddingDim = 128,
        NumLayers = 2,
        VocabSize = 100,
        HeadDim = 32,
        NumHeads = 4,
        NumKvHeads = 4,
        AttentionClampKqv = clampKqv,
    };

    private static ModelArchitectureSemanticsContext Context(ModelHyperparams hp) => new()
    {
        Metadata = new Dictionary<string, object>(),
        TensorSource = new EmptyTensorSource(),
        CanonicalArchitecture = "mpt",
        MetadataArchitecture = "mpt",
        Baseline = hp,
    };

    /// <summary>A tensor source with no tensors: the MPT semantics read only the baseline hyperparameters.</summary>
    private sealed unsafe class EmptyTensorSource : IModelTensorSource
    {
        public IReadOnlyList<GgufTensorInfo> Tensors => Array.Empty<GgufTensorInfo>();
        public IReadOnlyDictionary<string, object> Metadata => new Dictionary<string, object>();
        public GgufTensorInfo? FindTensor(string name) => null;
        public ReadOnlySpan<byte> GetTensorData(GgufTensorInfo tensor) => throw new NotSupportedException();
        public byte* GetTensorDataPtr(GgufTensorInfo tensor) => throw new NotSupportedException();
    }
}
