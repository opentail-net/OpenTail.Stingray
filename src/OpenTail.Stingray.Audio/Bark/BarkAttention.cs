using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>
/// Multi-head attention over a whole block of positions (<see cref="PackedAttention"/>), shared by the causal prompt prefill
/// (<see cref="BarkCausalGpt"/>) and the non-causal fine model.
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
        var q = new float[len * D];
        var k = new float[len * D];
        var v = new float[len * D];
        for (int i = 0; i < len; i++)
        {
            var row = qkv.AsSpan(i * 3 * D, 3 * D);
            row[..D].CopyTo(q.AsSpan(i * D));
            row.Slice(D, D).CopyTo(k.AsSpan(i * D));
            row[(2 * D)..].CopyTo(v.AsSpan(i * D));
        }
        PackedAttention.Run(q, k, v, merged, len, len, BarkArchitecture.Heads, BarkArchitecture.HeadDim, range: causal ? i => (0, i + 1) : null);
    }
}
