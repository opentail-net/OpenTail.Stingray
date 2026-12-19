using System.Diagnostics;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4ExpBatchHeadTests(ITestOutputHelper output)
{
    [Fact]
    public void SharedGdn_MatchesSequentialTrunkAcrossPositions()
    {
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4-35B-A3B Q4_K_M checkpoint required.");
        using var model = GgufModel.Open(path!);
        int layers = (int)Convert.ToInt64(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var adapter = new Qwen4ExpBatchedForwardPass(pass, hp, layers);
        var sequentialTrunk = new Qwen4ExpBatchedForwardPass(pass, hp, layers, shareGdnProjections: false);

        foreach (int count in new[] { 2, 4, 5 })
        for (int round = 0; round < 4; round++)
        {
            var independent = Enumerable.Range(0, count).Select(_ => adapter.CreateCache()).ToArray();
            var grouped = Enumerable.Range(0, count).Select(_ => adapter.CreateCache()).ToArray();
            try
            {
                double singleMs = 0, groupedMs = 0;
                for (int pos = 0; pos < 3; pos++)
                {
                    int[] tokens = Enumerable.Range(0, count).Select(i => 100 + i * 17 + pos).ToArray();
                    int[] positions = Enumerable.Repeat(pos, count).ToArray();
                    var reference = new float[count][];
                    float[][] actual = [];
                    void HeadOnly()
                    {
                        long start = Stopwatch.GetTimestamp();
                        reference = sequentialTrunk.BatchForwardMulti(tokens, positions, independent);
                        singleMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    }
                    void Group()
                    {
                        long start = Stopwatch.GetTimestamp();
                        actual = adapter.BatchForwardMulti(tokens, positions, grouped);
                        groupedMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    }
                    if (round % 2 == 0) { HeadOnly(); Group(); }
                    else { Group(); HeadOnly(); }
                    for (int i = 0; i < count; i++)
                        Assert.True(MemoryMarshal.AsBytes(reference[i].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual[i].AsSpan())),
                            $"Logits differ for sequence {i}, position {pos}");
                }
                output.WriteLine($"count={count} round={round} head_only={singleMs:F1}ms shared_gdn={groupedMs:F1}ms");
            }
            finally
            {
                foreach (var cache in independent.Concat(grouped)) cache.Dispose();
            }
        }
    }
}
