using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanControlProjectionTests
{
    [Fact]
    public unsafe void PleAndRouterSharedWorkspacesMatchSingleAndBatch()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int cols = 32, rows = 8, tokens = 19, topK = 3;
        static ushort[] Weights(float phase) => Enumerable.Range(0, cols * rows)
            .Select(i => (ushort)(BitConverter.SingleToUInt32Bits(0.1f * MathF.Sin(i * 0.17f + phase)) >> 16)).ToArray();
        ushort[] first = Weights(0.2f), second = Weights(1.4f);
        float[] inputs = Enumerable.Range(0, tokens * cols).Select(i => MathF.Cos(i * 0.13f)).ToArray();
        float[] result = new float[tokens * rows], logits = new float[rows], singleW = new float[topK];
        int[] singleI = new int[topK], indices = new int[tokens * topK];
        float[] weights = new float[tokens * topK];
        using var ple = new Qwen4VulkanPle(gpu);
        using var router = new Qwen4VulkanRouter(gpu);
        fixed (ushort* a = first, b = second)
        {
            var info = new GgufTensorInfo("weight", 2, [cols, rows], DType.BFloat16, 0);
            var w1 = new Qwen4ExpTensorRef("first", info, (byte*)a);
            var w2 = new Qwen4ExpTensorRef("second", info, (byte*)b);
            var smaller = new Qwen4ExpTensorRef("smaller", info with { Dimensions = [cols, 4] }, (byte*)b);
            float[] small = new float[tokens * 4], smallReference = new float[tokens * 4], reference = new float[tokens * rows];
            float[] one = new float[rows], smallOne = new float[4];
            Assert.True(ple.ProjectPair(w1, smaller, inputs.AsSpan(0, cols), one, smallOne));
            Assert.True(ple.Project(w1, inputs.AsSpan(0, cols), logits));
            for (int i = 0; i < rows; i++) Assert.InRange(Math.Abs(one[i] - logits[i]), 0, 0.0002f);
            float[] smallSingle = new float[4];
            Assert.True(ple.Project(smaller, inputs.AsSpan(0, cols), smallSingle));
            for (int i = 0; i < 4; i++) Assert.InRange(Math.Abs(smallOne[i] - smallSingle[i]), 0, 0.0002f);
            Assert.False(ple.ProjectPair(w1, w2, inputs.AsSpan(0, cols), one, logits));
            Assert.True(ple.ProjectPairBatch(w1, smaller, inputs, result, small, tokens, cols, rows, 4));
            Assert.True(ple.ProjectBatch(w1, inputs, reference, tokens, cols, rows));
            Assert.True(ple.ProjectBatch(smaller, inputs, smallReference, tokens, cols, 4));
            for (int i = 0; i < result.Length; i++) Assert.InRange(Math.Abs(result[i] - reference[i]), 0, 0.0002f);
            for (int i = 0; i < small.Length; i++) Assert.InRange(Math.Abs(small[i] - smallReference[i]), 0, 0.0002f);
            Assert.False(ple.ProjectPairBatch(w1, smaller, inputs, result, new float[1], tokens, cols, rows, 4));
            foreach (var (weight, data) in new[] { (w1, first), (w2, second), (w1, first) })
            {
                Assert.True(ple.ProjectBatch(weight, inputs, result, tokens, cols, rows));
                Assert.True(router.TryRouteBatch(weight, inputs, indices, weights, tokens, cols, rows, topK, 1));
                for (int t = 0; t < tokens; t++)
                {
                    var input = inputs.AsSpan(t * cols, cols);
                    Assert.True(ple.Project(weight, input, logits));
                    for (int r = 0; r < rows; r++)
                    {
                        double expected = 0;
                        for (int c = 0; c < cols; c++)
                            expected += BitConverter.UInt32BitsToSingle((uint)data[r * cols + c] << 16) * (double)input[c];
                        Assert.InRange(Math.Abs(logits[r] - expected), 0, 0.0002);
                        Assert.InRange(Math.Abs(result[t * rows + r] - expected), 0, 0.0002);
                    }
                    Assert.True(router.TryRoute(weight, input, logits, singleI, singleW, rows, topK, 1));
                    for (int k = 0; k < topK; k++)
                    {
                        Assert.Equal(singleI[k], indices[t * topK + k]);
                        Assert.InRange(Math.Abs(singleW[k] - weights[t * topK + k]), 0, 0.0002f);
                    }
                }
            }
        }
    }
}
