using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.SeedVr2;

/// <summary><see cref="ISeedVr2Blocks"/> on the processor. The weights stay in the file.</summary>
internal sealed class SeedVr2BlocksOnProcessor(IWeightLoader weights, SeedVr2Shape shape) : ISeedVr2Blocks
{
    private const int Picture = 0, Prompt = 1;

    private readonly QuantizedWeightCache _linear = new(weights, budgetBytes: 0, halvesStayInFile: true);
    private readonly float[] _ones = [.. Enumerable.Repeat(1f, shape.Hidden)];

    /// <summary>Sees the picture's and the prompt's rows after each block, to compare with a reference.</summary>
    public Action<int, float[], float[]>? BlockOutput { get; set; }

    public void Run(float[] picture, float[] text, SeedVr2Layout layout, Func<int, int, float[]> modulation)
    {
        int d = shape.Hidden;
        float[][] rows = [picture, (float[])text.Clone()];
        for (int block = 0; block < shape.Blocks; block++)
        {
            bool last = block == shape.Blocks - 1;   // the prompt's rows are not needed after its attention
            float[][] values = [modulation(block, Picture), modulation(block, Prompt)];
            var heads = new (float[] Q, float[] K, float[] V)[2];
            for (int kind = 0; kind < 2; kind++) heads[kind] = Heads(block, kind, Normed(rows[kind], values[kind], 0), kind == Picture ? layout.Rope[block % 2] : layout.TextRope);
            var attention = Attention(heads[Picture], heads[Prompt], layout.Windows[block % 2]);

            for (int kind = 0; kind < (last ? 1 : 2); kind++)
            {
                var x = rows[kind];
                int count = x.Length / d;
                string output = shape.Name(block, "attn.proj_out", kind, "");
                DiffusionOps.ApplyGatedResidualRows(x, Product(output, attention[kind], d, d, weights.ReadF32(output + ".bias")), count, d, values[kind].AsSpan(2 * d, d));

                var normed = Normed(x, values[kind], 3 * d);
                var gated = Product(shape.Name(block, "mlp", kind, ".proj_in_gate"), normed, d, shape.MlpHidden);
                DiffusionOps.SiluInPlace(gated);
                System.Numerics.Tensors.TensorPrimitives.Multiply(gated, Product(shape.Name(block, "mlp", kind, ".proj_in"), normed, d, shape.MlpHidden), gated);
                DiffusionOps.ApplyGatedResidualRows(x, Product(shape.Name(block, "mlp", kind, ".proj_out"), gated, shape.MlpHidden, d), count, d, values[kind].AsSpan(5 * d, d));
            }
            BlockOutput?.Invoke(block, rows[Picture], rows[Prompt]);
        }
    }

    private float[] Normed(float[] x, float[] values, int shift)
    {
        int d = shape.Hidden;
        var normed = new float[x.Length];
        RowKernels.RmsNormRows(x, normed, x.Length / d, d, _ones, SeedVr2Shape.Eps);
        DiffusionOps.ModulateRows(normed, normed, x.Length / d, d, values.AsSpan(shift, d), values.AsSpan(shift + d, d));
        return normed;
    }

    /// <summary>Queries, keys and values. The first two are normalised and turned.</summary>
    private (float[] Q, float[] K, float[] V) Heads(int block, int kind, float[] normed, (float[] Cos, float[] Sin) rope)
    {
        int d = shape.Hidden, rows = normed.Length / d;
        var joint = Product(shape.Name(block, "attn.proj_qkv", kind, ""), normed, d, 3 * d);
        float[] Part(int part, string? norm)
        {
            var result = new float[rows * d];
            DiffusionParallel.For(0, rows, row => joint.AsSpan((3 * row + part) * d, d).CopyTo(result.AsSpan(row * d)));
            if (norm is null) return result;
            DiffusionOps.RmsNorm(result, weights.ReadF32(shape.Name(block, norm, kind)), SeedVr2Shape.HeadDim, SeedVr2Shape.Eps);
            QwenImage21RoPE.Apply(result, rope.Cos, rope.Sin, rows, shape.Heads, SeedVr2Shape.HeadDim);
            return result;
        }
        return (Part(0, "attn.norm_q"), Part(1, "attn.norm_k"), Part(2, null));
    }

    /// <summary>Each window's rows and the prompt's attend to each other. The prompt gets the average of what the windows give it.</summary>
    private float[][] Attention((float[] Q, float[] K, float[] V) picture, (float[] Q, float[] K, float[] V) text, int[][] windows)
    {
        int d = shape.Hidden, prompt = text.Q.Length / d;
        float[] pictureOut = new float[picture.Q.Length], textOut = new float[text.Q.Length];
        foreach (var tokens in windows)
        {
            int count = tokens.Length, rows = count + prompt;
            float[] Gathered(float[] cells, float[] words)
            {
                var result = new float[rows * d];
                DiffusionParallel.For(0, count, i => cells.AsSpan(tokens[i] * d, d).CopyTo(result.AsSpan(i * d)));
                words.CopyTo(result, count * d);
                return result;
            }
            var output = new float[rows * d];
            PackedAttention.Run(Gathered(picture.Q, text.Q), Gathered(picture.K, text.K), Gathered(picture.V, text.V), output, rows, rows, shape.Heads, SeedVr2Shape.HeadDim, parallel: DiffusionParallel.Options());
            DiffusionParallel.For(0, count, i => output.AsSpan(i * d, d).CopyTo(pictureOut.AsSpan(tokens[i] * d)));
            System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(output.AsSpan(count * d), 1f / windows.Length, textOut, textOut);
        }
        return [pictureOut, textOut];
    }

    private float[] Product(string layer, float[] x, int inDim, int outDim, float[]? bias = null) => _linear.Linear(layer + ".weight", x, bias, x.Length / inDim, inDim, outDim, allowQ8: false);

    public void Dispose() => _linear.Dispose();
}
