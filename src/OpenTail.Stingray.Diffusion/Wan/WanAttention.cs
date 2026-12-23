using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>Multi-head attention of the picture and video models on the CPU: <see cref="PackedAttention"/> within the cap of <see cref="DiffusionParallel"/>.</summary>
public static class WanAttention
{
    public static void TiledMultiHeadAttention(
        ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v, Span<float> output,
        int qSeq, int kvSeq, int numHeads, int headDim) =>
        PackedAttention.Run(q, k, v, output, qSeq, kvSeq, numHeads, headDim, parallel: DiffusionParallel.Options());

    public static unsafe void TransposeToHeadContiguous(float* src, float* dst, int seq, int heads, int headDim)
    {
        int dim = heads * headDim;
        nint srcAddr = (nint)src;
        nint dstAddr = (nint)dst;
        DiffusionParallel.For(0, heads, h =>
        {
            float* pSrc = (float*)srcAddr;
            float* pDst = (float*)dstAddr;
            for (int t = 0; t < seq; t++)
            {
                float* srcToken = pSrc + (long)t * dim + (long)h * headDim;
                float* dstHead = pDst + ((long)h * seq + t) * headDim;
                for (int d = 0; d < headDim; d++)
                    dstHead[d] = srcToken[d];
            }
        });
    }

    public static unsafe void TransposeFromHeadContiguous(float* src, float* dst, int seq, int heads, int headDim)
    {
        int dim = heads * headDim;
        nint srcAddr = (nint)src;
        nint dstAddr = (nint)dst;
        DiffusionParallel.For(0, heads, h =>
        {
            float* pSrc = (float*)srcAddr;
            float* pDst = (float*)dstAddr;
            for (int t = 0; t < seq; t++)
            {
                float* srcHead = pSrc + ((long)h * seq + t) * headDim;
                float* dstToken = pDst + (long)t * dim + (long)h * headDim;
                for (int d = 0; d < headDim; d++)
                    dstToken[d] = srcHead[d];
            }
        });
    }
}
