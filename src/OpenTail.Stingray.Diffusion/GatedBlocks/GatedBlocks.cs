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
/// <param name="NormedResults">Whether what the attention and the MLP give is normalised too. The weights of those normalisations belong into the weights of <see cref="Modulation"/>.</param>
internal sealed record GatedBlockShape(string Prefix, int Count, int Hidden, int Heads, int HeadDim, int MlpHidden, int RotaryPairs, float Eps,
    string[] Qkv, string Out, string[] GateUp, string Down, string? NormQ, string? NormK, bool QkvByHead, bool Bias, BlockGate Gate = BlockGate.Silu, bool NormedResults = false)
{
    public const int Queries = 0, Keys = 1, Values = 2;

    public int Inner => Heads * HeadDim;

    /// <summary>How many keys and values there are. Fewer than <see cref="Heads"/> means that each serves the same number of neighbouring heads.</summary>
    public int KeyHeads { get; init; } = Heads;

    public string Name(int block, string layer) => $"{Prefix}.{block}.{layer}";

    /// <summary>The product that holds the queries, the keys or the values.</summary>
    public string ProductOf(int part) => Qkv.Length == 1 ? Qkv[0] : Qkv[part];

    /// <summary>How many rows that product has.</summary>
    public int StoredRows(int part) => (Qkv.Length == 1 ? Heads + 2 * KeyHeads : part == Queries ? Heads : KeyHeads) * HeadDim;

    /// <summary>Every product of every block, with the size of its matrix.</summary>
    public IEnumerable<LoraLayer> Layers()
    {
        for (int i = 0; i < Count; i++)
        {
            int block = i;
            LoraLayer Layer(string name, int rows, int columns) => new(Name(block, name), Name(block, name), rows, columns);
            for (int part = 0; part < Qkv.Length; part++) yield return Layer(Qkv[part], StoredRows(part), Hidden);
            yield return Layer(Out, Hidden, Inner);
            foreach (string name in GateUp) yield return Layer(name, 2 * MlpHidden / GateUp.Length, Hidden);
            yield return Layer(Down, Hidden, MlpHidden);
        }
    }

    /// <summary>
    /// Which rows of that product are the queries, the keys or the values. Queries and keys come in an order that puts each rotated pair side by side, which is how
    /// the rotation here reads them. Both are reordered alike, so their products stay the same. Shared keys and values are repeated for each of their heads.
    /// </summary>
    public int[] RowsOf(int part) =>
        Qkv.Length > 1 ? Order(part, 0, 1)
        : QkvByHead ? Order(part, part, 3)
        : Order(part, part == Queries ? 0 : Heads + (part - Keys) * KeyHeads, 1);

    /// <param name="first">The place of the part's first head, and <paramref name="step"/> how many heads further the next one is.</param>
    private int[] Order(int part, int first, int step)
    {
        var order = new int[Inner];
        int sharing = part == Queries ? 1 : Heads / KeyHeads;
        for (int head = 0; head < Heads; head++)
            for (int i = 0; i < HeadDim; i++) order[head * HeadDim + i] = (first + head / sharing * step) * HeadDim + (part == Values ? i : InPairs(i));
        return order;
    }

    /// <summary>Keys or values [rows, KeyHeads * HeadDim] that another model has worked out, as the blocks here order them, with empty rows after them.</summary>
    public float[] Arranged(float[] kept, int part, int rows, int emptyRows)
    {
        var order = Order(part, 0, 1);
        int width = KeyHeads * HeadDim;
        var arranged = new float[(rows + emptyRows) * Inner];
        DiffusionParallel.For(0, rows, row =>
        {
            var from = kept.AsSpan(row * width, width);
            var to = arranged.AsSpan(row * Inner, Inner);
            for (int i = 0; i < order.Length; i++) to[i] = from[order[i]];
        });
        return arranged;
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
