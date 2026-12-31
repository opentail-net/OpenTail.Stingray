using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4MoeRoutingWorkspaceTests
{
    [Fact]
    public void BucketsPreserveTokenOrderAndReuseBuffersAcrossLayers()
    {
        var workspace = new Qwen4MoeRoutingWorkspace();
        workspace.Prepare(3, 2, 3);
        int[] indices = workspace.TopIndices;
        int[] counts = workspace.Counts;
        int[] pairs = workspace.Pairs;
        new[] { 2, 1, 0, 2, 1, 2 }.CopyTo(indices, 0);
        workspace.Bucketize(2);
        Assert.Equal(new[] { 0, 1, 3, 6 }, counts);
        Assert.Equal(new[] { 2, 1, 4, 0, 3, 5 }, pairs);
        Assert.Equal(new[] { 3, 1, 0, 4, 2, 5 }, workspace.Places);
        Assert.Equal(new[] { 1, 0, 2, 0, 1, 2 }, workspace.Tokens);
        Assert.Equal(new[] { 0, 1, 2 }, workspace.UsedExperts);
        Assert.Equal(3, workspace.MaxCount);

        workspace.Prepare(3, 2, 3);
        Assert.Same(indices, workspace.TopIndices);
        Assert.Same(counts, workspace.Counts);
        Assert.Same(pairs, workspace.Pairs);
        new[] { 1, 0, 1, 0, 1, 0 }.CopyTo(indices, 0);
        workspace.Bucketize(2);
        Assert.Equal(new[] { 0, 3, 6, 6 }, counts);
        Assert.Equal(new[] { 1, 3, 5, 0, 2, 4 }, pairs);
        Assert.Equal(new[] { 0, 1 }, workspace.UsedExperts);
        Assert.Equal(3, workspace.MaxCount);

        workspace.Prepare(1, 1, 2);
        workspace.TopIndices[0] = 1;
        workspace.Bucketize(1);
        Assert.Equal(new[] { 0, 0, 1 }, workspace.Counts);
        Assert.Equal(new[] { 0 }, workspace.Pairs);
        Assert.Equal(new[] { 1 }, workspace.UsedExperts);
    }
    [Fact]
    public void GroupBuffersGrowAndAreReusedForSmallerBatches()
    {
        var workspace = new Qwen4MoeRoutingWorkspace();
        workspace.PrepareGroups(3);
        var outputs = workspace.GroupOutputs;
        var weights = workspace.GroupWeights;
        var inputs = workspace.GroupInputs;
        var lengths = workspace.GroupLengths;
        Assert.Equal(6, outputs.Length);
        workspace.PrepareGroups(2);
        Assert.Same(outputs, workspace.GroupOutputs);
        Assert.Same(weights, workspace.GroupWeights);
        Assert.Same(inputs, workspace.GroupInputs);
        Assert.Same(lengths, workspace.GroupLengths);
        workspace.PrepareGroups(4);
        Assert.Equal(8, workspace.GroupOutputs.Length);
        Assert.NotSame(outputs, workspace.GroupOutputs);
    }

    [Fact]
    public unsafe void CheckpointLayerMajorPrefillMatchesSequentialDecode()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MOE_WORKSPACE_PARITY") == "1",
            "Checkpoint workspace parity requires explicit opt-in.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var model = GgufModel.Open(path!);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, Convert.ToInt32(model.Metadata["qwen4exp.block_count"]));
        var tensors = Qwen4ExpTensorSet.Load(model, hp, hp.NumLayer);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
        var gate = tensors.Layers[0].FfnGateInpShexp!.Value;
        var managedGate = pass.GetManagedFloatWeights(gate);
        Assert.Equal(gate.Info.ElementCount, (long)managedGate.Length);
        Assert.Same(managedGate, pass.GetManagedFloatWeights(gate));
        var reference = new float[managedGate.Length];
        int bytes = checked((int)DTypeInfo.ByteSize(gate.Info.ElementCount, gate.DType));
        Dequantize.ToFloat32(new ReadOnlySpan<byte>(gate.DataPtr, bytes), reference, gate.DType, reference.Length);
        Assert.Equal(reference, managedGate);
        float[] source = [1, -2, 3, 4];
        fixed (float* ptr = source)
        {
            var info = gate.Info with { DType = DType.Float32, NDimensions = 1, Dimensions = [source.Length] };
            var tensor = new Qwen4ExpTensorRef("synthetic", info, (byte*)ptr);
            var copy = pass.GetManagedFloatWeights(tensor);
            Assert.Equal(source, copy);
            Assert.Same(copy, pass.GetManagedFloatWeights(tensor));
        }
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        int[] prompt = tokenizer.Encode("Explain how a local document search index stays consistent.").ToArray();
        Assert.True(prompt.Length >= 2);
        Assert.True(pass.CanPrefillLayerMajor(prompt.Length));
        var expected = pass.Prefill(prompt).ToArray();
        pass.ResetCache();
        ReadOnlySpan<float> actual = default;
        for (int i = 0; i < prompt.Length; i++) actual = pass.Forward(prompt[i], i);
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, xx = 0, yy = 0, error = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double x = expected[i], y = actual[i];
            dot += x * y; xx += x * x; yy += y * y; error += (x - y) * (x - y);
        }
        double cosine = dot / Math.Sqrt(xx * yy), relativeRms = Math.Sqrt(error / xx);
        Console.WriteLine($"Layer-major versus sequential: cosine {cosine:F8}, relative RMS {relativeRms:F8}");
        Assert.True(cosine >= 0.99999 && relativeRms < 0.005);
    }
}
