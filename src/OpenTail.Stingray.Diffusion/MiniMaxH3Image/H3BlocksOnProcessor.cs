using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.MiniMaxH3Image;

/// <summary><see cref="IH3Blocks"/> on the processor. The weights stay as the file stores them.</summary>
internal sealed class H3BlocksOnProcessor(IWeightLoader weights, H3BlockShape shape) : IH3Blocks
{
    // Budget 0: no unpacked or repacked copy of any matrix is kept.
    private readonly QuantizedWeightCache _linear = new(weights, budgetBytes: 0);
    private readonly int[][] _parts = [shape.RowsOf(H3BlockShape.Queries), shape.RowsOf(H3BlockShape.Keys), shape.RowsOf(H3BlockShape.Values)];
    private readonly float[] _ones = [.. Enumerable.Repeat(1f, shape.Hidden)];

    /// <summary>Sees the rows after each block, to compare with a reference.</summary>
    public Action<int, float[]>? BlockOutput { get; set; }

    public void Run(float[] x, (float[] Cos, float[] Sin) rope, IReadOnlyList<H3Rows> kinds, Func<int, float[][]> modulation)
    {
        int d = shape.Hidden, rows = x.Length / d, inner = shape.Inner, mlp = shape.MlpHidden;
        for (int block = 0; block < shape.Count; block++)
        {
            var values = modulation(block);

            var qkv = Product(block, shape.Qkv, Normed(x, rows, kinds, values, 0), rows, d, 3 * inner);
            var (q, k, v) = (Part(qkv, rows, H3BlockShape.Queries), Part(qkv, rows, H3BlockShape.Keys), Part(qkv, rows, H3BlockShape.Values));
            DiffusionOps.RmsNorm(q, shape.HeadNorm(weights, block, shape.NormQ), shape.HeadDim, shape.Eps);
            DiffusionOps.RmsNorm(k, shape.HeadNorm(weights, block, shape.NormK), shape.HeadDim, shape.Eps);
            QwenImage21RoPE.Apply(q, rope.Cos, rope.Sin, rows, shape.Heads, shape.HeadDim);
            QwenImage21RoPE.Apply(k, rope.Cos, rope.Sin, rows, shape.Heads, shape.HeadDim);
            var attention = new float[rows * inner];
            PackedAttention.Run(q, k, v, attention, rows, rows, shape.Heads, shape.HeadDim, parallel: DiffusionParallel.Options());
            AddWeighted(x, Product(block, shape.Out, attention, rows, inner, d), kinds, values, 2 * d);

            var gateUp = Product(block, shape.GateUp, Normed(x, rows, kinds, values, 3 * d), rows, d, 2 * mlp);
            var gated = new float[rows * mlp];
            DiffusionParallel.For(0, rows, row =>
            {
                var gate = gateUp.AsSpan(2 * row * mlp, mlp);
                DiffusionOps.SiluInPlace(gate);
                TensorPrimitives.Multiply(gate, gateUp.AsSpan((2 * row + 1) * mlp, mlp), gated.AsSpan(row * mlp, mlp));
            });
            AddWeighted(x, Product(block, shape.Down, gated, rows, mlp, d), kinds, values, 5 * d);

            BlockOutput?.Invoke(block, x);
        }
    }

    private float[] Normed(float[] x, int rows, IReadOnlyList<H3Rows> kinds, float[][] values, int shift)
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

    private void AddWeighted(float[] x, float[] change, IReadOnlyList<H3Rows> kinds, float[][] values, int weight)
    {
        int d = shape.Hidden;
        for (int i = 0; i < kinds.Count; i++)
            DiffusionOps.ApplyGatedResidualRows(x.AsSpan(kinds[i].Start * d, kinds[i].Count * d), change.AsSpan(kinds[i].Start * d, kinds[i].Count * d), kinds[i].Count, d, values[i].AsSpan(weight, d));
    }

    private float[] Part(float[] qkv, int rows, int part)
    {
        int inner = shape.Inner;
        var order = _parts[part];
        var result = new float[rows * inner];
        DiffusionParallel.For(0, rows, row =>
        {
            var from = qkv.AsSpan(3 * row * inner, 3 * inner);
            var to = result.AsSpan(row * inner, inner);
            for (int i = 0; i < order.Length; i++) to[i] = from[order[i]];
        });
        return result;
    }

    // Activations stay in FP32: the int8 ones are too coarse for diffusion modulation.
    private float[] Product(int block, string layer, float[] x, int rows, int inDim, int outDim) =>
        _linear.Linear(shape.Name(block, layer) + ".weight", x, shape.Bias ? weights.ReadF32(shape.Name(block, layer) + ".bias") : default, rows, inDim, outDim, allowQ8: false);

    public void Dispose() => _linear.Dispose();
}
