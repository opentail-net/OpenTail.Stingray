using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic (2026-12-31): how long the joint attention takes in one Qwen-Image 2.1 block, against the block's matrix products, at a
// 512 x 512 picture (1024 image tokens) with 256 text tokens. Shapes from QwenImage21Params: hidden 4096, 32 heads of 128, MLP 12288.
// The products use F16 weights as a stand-in for the quantized ones; the timing does not depend on the values. Printed only.
public sealed class QwenImage21AttentionBenchmarkTests : HeavyTestBase
{
    private const int Heads = 32, HeadDim = 128, Hidden = Heads * HeadDim, MlpHidden = 12288;
    private const int ImageTokens = 1024, TextTokens = 256;

    private static float[] RandomValues(int n, int seed)
    {
        var rng = new Random(seed);
        var values = new float[n];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 2 - 1);
        return values;
    }

    [Fact]
    public void QwenImage21Block_AttentionAgainstItsProducts()
    {
        using var backend = new VulkanBackend();
        int qSeq = ImageTokens, kvSeq = ImageTokens + TextTokens;

        var q = backend.Upload(RandomValues(qSeq * Hidden, 1), TensorShape.D2(qSeq, Hidden), exact: true);
        var k = backend.Upload(RandomValues(kvSeq * Hidden, 2), TensorShape.D2(kvSeq, Hidden), exact: true);
        var v = backend.Upload(RandomValues(kvSeq * Hidden, 3), TensorShape.D2(kvSeq, Hidden), exact: true);
        var attention = backend.Allocate(TensorShape.D2(qSeq, Hidden));
        double attentionMs;
        try
        {
            backend.MultiHeadAttentionTiled(attention, q, k, v, qSeq, kvSeq, Heads, HeadDim);
            backend.Synchronize();
            attentionMs = double.MaxValue;
            for (int trial = 0; trial < 3; trial++)
            {
                var sw = Stopwatch.StartNew();
                backend.MultiHeadAttentionTiled(attention, q, k, v, qSeq, kvSeq, Heads, HeadDim);
                backend.Synchronize();
                sw.Stop();
                attentionMs = Math.Min(attentionMs, sw.Elapsed.TotalMilliseconds);
            }
        }
        finally
        {
            backend.Free(q);
            backend.Free(k);
            backend.Free(v);
            backend.Free(attention);
        }
        double attentionGflop = 4.0 * qSeq * kvSeq * Hidden / 1e9;
        Console.WriteLine($"[QwenBlock] attention [{qSeq} queries x {kvSeq} keys, {Heads} heads of {HeadDim}] best={attentionMs:F2} ms, " +
            $"{attentionGflop:F2} GFLOP -> {attentionGflop / (attentionMs / 1000.0):F1} GFLOP/s");

        // One block's products over the image rows: Q, K, V and O (Hidden x Hidden each), then the MLP up and down.
        double productMs = 4 * TimeProduct(backend, qSeq, Hidden, Hidden)
            + TimeProduct(backend, qSeq, Hidden, MlpHidden)
            + TimeProduct(backend, qSeq, MlpHidden, Hidden);
        double productGflop = 2.0 * qSeq * (4.0 * Hidden * Hidden + 2.0 * Hidden * MlpHidden) / 1e9;
        Console.WriteLine($"[QwenBlock] products (Q, K, V, O, MLP up, MLP down) [{qSeq} rows]: best={productMs:F2} ms, " +
            $"{productGflop:F2} GFLOP -> {productGflop / (productMs / 1000.0):F1} GFLOP/s");
        Console.WriteLine($"[QwenBlock] attention share of the two: {attentionMs / (attentionMs + productMs) * 100:F1} %");
    }

    // Best time of one product [rows x inDim] x [inDim x outDim] with F16 weights.
    private static double TimeProduct(VulkanBackend backend, int rows, int inDim, int outDim)
    {
        var a = backend.Upload(RandomValues(rows * inDim, 7), TensorShape.D2(rows, inDim), exact: true);
        var rng = new Random(11);
        var halves = new Half[outDim * inDim];
        for (int i = 0; i < halves.Length; i++) halves[i] = (Half)(rng.NextDouble() * 2 - 1);
        var w = backend.UploadHalf(halves, TensorShape.D2(outDim, inDim));
        var c = backend.Allocate(TensorShape.D2(rows, outDim));
        try
        {
            backend.Sgemm(c, a, w, rows, inDim, outDim);
            backend.Synchronize();
            double best = double.MaxValue;
            for (int trial = 0; trial < 3; trial++)
            {
                var sw = Stopwatch.StartNew();
                backend.Sgemm(c, a, w, rows, inDim, outDim);
                backend.Synchronize();
                sw.Stop();
                best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
            }
            return best;
        }
        finally
        {
            backend.Free(a);
            backend.Free(w);
            backend.Free(c);
        }
    }
}
