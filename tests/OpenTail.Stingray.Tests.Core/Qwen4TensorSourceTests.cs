using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4TensorSourceTests
{
    private sealed unsafe class TensorSourceView(GgufModel model) : IModelTensorSource
    {
        public IReadOnlyList<GgufTensorInfo> Tensors => model.Tensors;
        public IReadOnlyDictionary<string, object> Metadata => model.Metadata;
        public GgufTensorInfo? FindTensor(string name) => model.FindTensor(name);
        public ReadOnlySpan<byte> GetTensorData(GgufTensorInfo tensor) => model.GetTensorData(tensor);
        public byte* GetTensorDataPtr(GgufTensorInfo tensor) => model.GetTensorDataPtr(tensor);
    }

    [Fact]
    public void TensorSet_ResolvesThroughSourceInterface()
    {
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path != null, "Qwen4-35B-A3B Q4_K_M checkpoint required.");
        using var model = GgufModel.Open(path!);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, Convert.ToInt32(model.Metadata["qwen4exp.block_count"]));
        var direct = Qwen4ExpTensorSet.Load(model, hp, hp.NumLayer);
        var wrapped = Qwen4ExpTensorSet.Load(new TensorSourceView(model), hp, hp.NumLayer);
        Assert.Equal(direct.Layers.Count, wrapped.Layers.Count);
        Assert.Equal(direct.TokEmbd.Name, wrapped.TokEmbd.Name);
        Assert.Equal(direct.Output.Name, wrapped.Output.Name);
        for (int i = 0; i < direct.Layers.Count; i++)
        {
            Assert.Equal(direct.Layers[i].HcAttnNorm?.Name, wrapped.Layers[i].HcAttnNorm?.Name);
            Assert.Equal(direct.Layers[i].FfnDownExps?.Name, wrapped.Layers[i].FfnDownExps?.Name);
        }
    }
}

