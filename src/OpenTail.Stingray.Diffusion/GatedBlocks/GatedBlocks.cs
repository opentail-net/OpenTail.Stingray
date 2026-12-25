using System.Numerics.Tensors;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.GatedBlocks;

/// <summary>Consecutive rows that share their modulation.</summary>
public readonly record struct BlockRows(int Start, int Count);

/// <summary>
/// Runs a stack of blocks over rows [rows, hidden], in place. The transformer, the refiner of its prompt and the picture decoder are all made of the same block:
/// attention with normalised queries and keys, then a gated MLP, each after a normalisation and with a weight on its result.
/// </summary>
internal interface IGatedBlocks : IDisposable
{
    /// <param name="rope">From <see cref="GatedBlockShape.Rope"/>.</param>
    /// <param name="kinds">All rows, by kind.</param>
    /// <param name="modulation">For a block, each kind's <see cref="GatedBlockShape.Modulation"/>, or null to leave the block out.</param>
    void Run(float[] x, (float[] Cos, float[] Sin) rope, IReadOnlyList<BlockRows> kinds, Func<int, float[][]?> modulation);
}

/// <summary>How the two halves of a block's gated MLP become one.</summary>
internal enum BlockGate
{
    /// <summary>silu(first) * second.</summary>
    Silu,

    /// <summary>SiTU: 25 tanh(first / 25) * 4 tanh(second / 4) * sigmoid(second), so neither half can grow large.</summary>
    Situ,
}

/// <summary>What a block of a stack looks like, and what its tensors are called.</summary>
/// <param name="RotaryPairs">How many pairs of a head's values are rotated. The first half of the rotated values is paired with the second half; the values after them stay.</param>
/// <param name="Qkv">The product that gives queries, keys and values together, or the three that give them one by one.</param>
/// <param name="GateUp">The product that gives both halves of the gated MLP, or the two that give them one by one.</param>
/// <param name="QkvByHead">Whether the joint product holds queries, keys and values head by head, rather than all queries first.</param>
/// <param name="Bias">Whether every product has a bias.</param>
internal sealed record GatedBlockShape(string Prefix, int Count, int Hidden, int Heads, int HeadDim, int MlpHidden, int RotaryPairs, float Eps,
    string[] Qkv, string Out, string[] GateUp, string Down, string? NormQ, string? NormK, bool QkvByHead, bool Bias, BlockGate Gate = BlockGate.Silu)
{
    public const int Queries = 0, Keys = 1, Values = 2;

    public int Inner => Heads * HeadDim;

    public string Name(int block, string layer) => $"{Prefix}.{block}.{layer}";

    /// <summary>The product that holds the queries, the keys or the values.</summary>
    public string ProductOf(int part) => Qkv.Length == 1 ? Qkv[0] : Qkv[part];

    /// <summary>
    /// Which rows of that product are the queries, the keys or the values. Queries and keys come in an order that puts each rotated pair side by side, which is how
    /// the rotation here reads them. Both are reordered alike, so their products stay the same.
    /// </summary>
    public int[] RowsOf(int part)
    {
        var order = new int[Inner];
        for (int head = 0; head < Heads; head++)
        {
            int start = Qkv.Length > 1 ? head * HeadDim : QkvByHead ? (3 * head + part) * HeadDim : (part * Heads + head) * HeadDim;
            for (int i = 0; i < HeadDim; i++) order[head * HeadDim + i] = start + (part == Values ? i : InPairs(i));
        }
        return order;
    }

    private int InPairs(int i) => i >= 2 * RotaryPairs ? i : i / 2 + (i % 2) * RotaryPairs;

    /// <summary>The weights of a head's normalisation, in the order of <see cref="RowsOf"/>, or ones where the block has none.</summary>
    public float[] HeadNorm(IWeightLoader weights, int block, string? name)
    {
        if (name is null) return [.. Enumerable.Repeat(1f, HeadDim)];
        var stored = weights.ReadF32(Name(block, name));
        return [.. Enumerable.Range(0, HeadDim).Select(i => stored[InPairs(i)])];
    }

    /// <summary>Cosines and sines [rows, HeadDim / 2] of the angles of each row's rotated pairs. The rest of a head is not turned.</summary>
    public (float[] Cos, float[] Sin) Rope(int rows, Action<int, Span<float>> angles)
    {
        int pairs = HeadDim / 2;
        var cos = new float[rows * pairs];
        var sin = new float[rows * pairs];
        cos.AsSpan().Fill(1f);
        Span<float> row = stackalloc float[RotaryPairs];
        for (int r = 0; r < rows; r++)
        {
            row.Clear();
            angles(r, row);
            for (int p = 0; p < RotaryPairs; p++) (sin[r * pairs + p], cos[r * pairs + p]) = MathF.SinCos(row[p]);
        }
        return (cos, sin);
    }

    /// <summary>The two halves of a row of the gated MLP as one. Both halves are overwritten.</summary>
    public void Gated(Span<float> first, Span<float> second, Span<float> result)
    {
        if (Gate == BlockGate.Silu)
        {
            DiffusionOps.SiluInPlace(first);
            TensorPrimitives.Multiply(first, second, result);
            return;
        }
        const float ValueLimit = 25f, GateLimit = 4f;
        TensorPrimitives.Sigmoid(second, result);
        TensorPrimitives.Divide(second, GateLimit, second);
        TensorPrimitives.Tanh(second, second);
        TensorPrimitives.Multiply(result, second, result);
        TensorPrimitives.Divide(first, ValueLimit, first);
        TensorPrimitives.Tanh(first, first);
        TensorPrimitives.Multiply(result, first, result);
        TensorPrimitives.Multiply(result, ValueLimit * GateLimit, result);
    }

    /// <summary>
    /// A block's shift, scale and weight for the attention, then for the MLP, each [Hidden]. The weights of the two normalisations are put into the scales, as
    /// the operation is norm * (1 + scale) + shift.
    /// </summary>
    /// <param name="values">The same six without the normalisations' weights, or null for no shift, no scale and a weight of one.</param>
    public float[] Modulation(ReadOnlySpan<float> values, ReadOnlySpan<float> norm1, ReadOnlySpan<float> norm2)
    {
        var result = new float[6 * Hidden];
        if (values.IsEmpty)
        {
            result.AsSpan(2 * Hidden, Hidden).Fill(1f);
            result.AsSpan(5 * Hidden, Hidden).Fill(1f);
        }
        else
        {
            values.CopyTo(result);
        }
        for (int i = 0; i < Hidden; i++)
        {
            result[Hidden + i] = norm1[i] * (1f + result[Hidden + i]) - 1f;
            result[4 * Hidden + i] = norm2[i] * (1f + result[4 * Hidden + i]) - 1f;
        }
        return result;
    }
}
