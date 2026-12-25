using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.GatedBlocks;

/// <summary><see cref="IGatedBlocks"/> on the processor. The weights stay as the file stores them.</summary>
/// <param name="addOns">Changes to the products, or null.</param>
internal sealed class GatedBlocksOnProcessor(IWeightLoader weights, GatedBlockShape shape, LowRankPairs? addOns = null) : IGatedBlocks
{
    // Budget 0: no unpacked or repacked copy of any matrix is kept.
    private readonly QuantizedWeightCache _linear = new(weights, budgetBytes: 0);
    private readonly int[][] _parts = [shape.RowsOf(GatedBlockShape.Queries), shape.RowsOf(GatedBlockShape.Keys), shape.RowsOf(GatedBlockShape.Values)];
    private readonly float[] _ones = [.. Enumerable.Repeat(1f, shape.Hidden)];

    /// <summary>Sees the rows after each block, to compare with a reference.</summary>
    public Action<int, float[]>? BlockOutput { get; set; }

    public void Run(float[] x, (float[] Cos, float[] Sin) rope, IReadOnlyList<BlockRows> kinds, Func<int, float[][]?> modulation)
    {
        int d = shape.Hidden, rows = x.Length / d, inner = shape.Inner, mlp = shape.MlpHidden;
        for (int block = 0; block < shape.Count; block++)
        {
            if (modulation(block) is not { } values) continue;

            var normed = Normed(x, rows, kinds, values, 0);
            var joint = shape.Qkv.Length == 1 ? Product(block, shape.Qkv[0], normed, rows, d, shape.StoredRows(0)) : null;
            float[] Part(int part) => Picked(joint ?? Product(block, shape.ProductOf(part), normed, rows, d, shape.StoredRows(part)), rows, _parts[part]);
            var (q, k, v) = (Part(GatedBlockShape.Queries), Part(GatedBlockShape.Keys), Part(GatedBlockShape.Values));
            DiffusionOps.RmsNorm(q, shape.HeadNorm(weights, block, shape.NormQ), shape.HeadDim, shape.Eps);
            DiffusionOps.RmsNorm(k, shape.HeadNorm(weights, block, shape.NormK), shape.HeadDim, shape.Eps);
            QwenImage21RoPE.Apply(q, rope.Cos, rope.Sin, rows, shape.Heads, shape.HeadDim);
            QwenImage21RoPE.Apply(k, rope.Cos, rope.Sin, rows, shape.Heads, shape.HeadDim);
            var attention = new float[rows * inner];
            PackedAttention.Run(q, k, v, attention, rows, rows, shape.Heads, shape.HeadDim, parallel: DiffusionParallel.Options());
            AddWeighted(x, Product(block, shape.Out, attention, rows, inner, d), kinds, values, 2 * d);

            normed = Normed(x, rows, kinds, values, 3 * d);
            int width = 2 * mlp / shape.GateUp.Length;
            var first = Product(block, shape.GateUp[0], normed, rows, d, width);
            var second = shape.GateUp.Length == 1 ? first : Product(block, shape.GateUp[1], normed, rows, d, width);
            var gated = new float[rows * mlp];
            DiffusionParallel.For(0, rows, row => shape.Gated(first.AsSpan(row * width, mlp), second.AsSpan(row * width + width - mlp, mlp), gated.AsSpan(row * mlp, mlp)));
            AddWeighted(x, Product(block, shape.Down, gated, rows, mlp, d), kinds, values, 5 * d);

            BlockOutput?.Invoke(block, x);
        }
    }

    private float[] Normed(float[] x, int rows, IReadOnlyList<BlockRows> kinds, float[][] values, int shift)
    {
        int d = shape.Hidden;
        var normed = new float[x.Length];
        RowKernels.RmsNormRows(x, normed, rows, d, _ones, shape.Eps);
        for (int i = 0; i < kinds.Count; i++)
        {
            var part = normed.AsSpan(kinds[i].Start * d, kinds[i].Count * d);
            DiffusionOps.ModulateRows(part, part, kinds[i].Count, d, values[i].AsSpan(shift, d), values[i].AsSpan(shift + d, d));
        }
        return normed;
    }

    private void AddWeighted(float[] x, float[] change, IReadOnlyList<BlockRows> kinds, float[][] values, int weight)
    {
        int d = shape.Hidden;
        if (shape.NormedResults) RowKernels.RmsNormRows(change, change, change.Length / d, d, _ones, shape.Eps);
        for (int i = 0; i < kinds.Count; i++)
            DiffusionOps.ApplyGatedResidualRows(x.AsSpan(kinds[i].Start * d, kinds[i].Count * d), change.AsSpan(kinds[i].Start * d, kinds[i].Count * d), kinds[i].Count, d, values[i].AsSpan(weight, d));
    }

    private float[] Picked(float[] product, int rows, int[] order)
    {
        int inner = shape.Inner, width = product.Length / rows;
        var result = new float[rows * inner];
        DiffusionParallel.For(0, rows, row =>
        {
            var from = product.AsSpan(row * width, width);
            var to = result.AsSpan(row * inner, inner);
            for (int i = 0; i < order.Length; i++) to[i] = from[order[i]];
        });
        return result;
    }

    // Activations stay in FP32: the int8 ones are too coarse for diffusion modulation.
    private float[] Product(int block, string layer, float[] x, int rows, int inDim, int outDim)
    {
        string name = shape.Name(block, layer);
        var product = _linear.Linear(name + ".weight", x, shape.Bias ? weights.ReadF32(name + ".bias") : default, rows, inDim, outDim, allowQ8: false);
        addOns?.AddTo(product, name, x, rows);
        return product;
    }

    public void Dispose() => _linear.Dispose();
}
