using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>
/// Multi-head attention over a whole block of positions, shared by the causal prompt prefill (<see cref="BarkCausalGpt"/>)
/// and the non-causal fine model. Each head's two products are batched GEMMs (the same kernel as the projections); the
/// softmax is scalar over each row. Scale 1/sqrt(64), as in the reference.
/// </summary>
internal static class BarkAttention
{
    /// <summary>
    /// <paramref name="qkv"/> is [len, 3 * 768] (query, key, value per position); the merged heads go to
    /// <paramref name="merged"/> [len, 768]. With <paramref name="causal"/>, position i attends to positions 0..i.
    /// </summary>
    public static void Multihead(float[] qkv, int len, float[] merged, bool causal)
    {
        const int D = BarkArchitecture.Hidden;
        const int H = BarkArchitecture.HeadDim;
        const int Stride = 3 * D;
        float scale = 1f / MathF.Sqrt(H);
        var q = new float[len * H];
        var o = new float[len * H];
        var scores = new float[len * len];
        for (int head = 0; head < BarkArchitecture.Heads; head++)
        {
            int ho = head * H;
            // The keys and values are packed for the GEMM as temporary weights. Each packed copy is freed explicitly when its
            // block ends (PackedLinearF32 is disposable): left to the finalizer, its free timing was not under our control.
            var k = new float[len * H];
            var vt = new float[H * len];
            for (int i = 0; i < len; i++)
            {
                qkv.AsSpan(i * Stride + ho, H).CopyTo(q.AsSpan(i * H, H));
                qkv.AsSpan(i * Stride + D + ho, H).CopyTo(k.AsSpan(i * H, H));
                for (int d = 0; d < H; d++) vt[d * len + i] = qkv[i * Stride + 2 * D + ho + d];
            }

            // scores[i, j] = q_i . k_j, then the scaled softmax over the allowed j of each row.
            using (var keys = new PackedLinearF32(k, null, len, H))
                keys.Forward(q, scores, len);
            for (int i = 0; i < len; i++)
            {
                int row = i * len;
                int last = causal ? i : len - 1;
                float max = float.NegativeInfinity;
                for (int j = 0; j <= last; j++)
                {
                    float s = scores[row + j] * scale;
                    scores[row + j] = s;
                    if (s > max) max = s;
                }
                float sum = 0f;
                for (int j = 0; j <= last; j++)
                {
                    float e = MathF.Exp(scores[row + j] - max);
                    scores[row + j] = e;
                    sum += e;
                }
                float inv = 1f / sum;
                for (int j = 0; j <= last; j++) scores[row + j] *= inv;
                for (int j = last + 1; j < len; j++) scores[row + j] = 0f;
            }

            // o[i, d] = sum_j P[i, j] * v_j[d]
            using (var values = new PackedLinearF32(vt, null, H, len))
                values.Forward(scores, o, len);
            for (int i = 0; i < len; i++) o.AsSpan(i * H, H).CopyTo(merged.AsSpan(i * D + ho, H));
        }
    }
}
