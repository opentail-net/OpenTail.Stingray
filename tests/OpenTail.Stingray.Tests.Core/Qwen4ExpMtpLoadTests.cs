using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Phase 4 loading: the qwen4exp MTP head, stored in the same file as the trunk, loads with the expected tensor shapes.
/// Real file only; skipped visibly when it is absent.
/// </summary>
public sealed class Qwen4ExpMtpLoadTests
{
    private static string? FindTrunk() => OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(
        Qwen4ExpTestSupport.TrunkFileName);

    [Fact]
    public void Head_LoadsFromTheTrunkFile_WithExpectedShapes()
    {
        string? trunkPath = FindTrunk();
        Assert.SkipUnless(trunkPath is not null, Qwen4ExpTestSupport.RequiredMessage);

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var trunkTensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);

        int headBlock = totalLayers - hp.NumLayerNextn;
        var head = Qwen4ExpMtpHead.Load(trunk, trunkTensors, headBlock, hp.EmbedDim, hp.HyperConnectionCount, hp);

        Assert.Equal(1, hp.NumLayerNextn);
        Assert.Equal(headBlock, head.BlockIndex);
        Assert.False(head.Layer.IsRecurrent);
        Assert.NotNull(head.Layer.AttnQ);
        Assert.NotNull(head.Layer.AttnK);
        Assert.NotNull(head.Layer.AttnOut);
        Assert.NotNull(head.Layer.FfnDownExps);
        Assert.NotNull(head.Layer.HcAttnDown);
        Assert.Equal(new long[] { 2 * hp.EmbedDim, hp.EmbedDim }, head.EhProj.Info.Dimensions.Select(d => (long)d).ToArray());
        Assert.Equal(trunkTensors.TokEmbd.Name, head.TokEmbd.Name);
    }

    [Fact]
    public void TrunkBlockWithoutNextnTensors_IsRejected()
    {
        string? trunkPath = FindTrunk();
        Assert.SkipUnless(trunkPath is not null, Qwen4ExpTestSupport.RequiredMessage);

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var trunkTensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);

        // The last attention block of the trunk has everything the head's layer needs, but no nextn tensors.
        int block = Array.FindLastIndex(trunkTensors.Layers.Take(totalLayers - hp.NumLayerNextn).ToArray(), l => !l.IsRecurrent);
        var ex = Assert.Throws<InvalidOperationException>(() =>
            Qwen4ExpMtpHead.Load(trunk, trunkTensors, block, hp.EmbedDim, hp.HyperConnectionCount, hp));
        Assert.Contains("nextn", ex.Message);
    }
}
