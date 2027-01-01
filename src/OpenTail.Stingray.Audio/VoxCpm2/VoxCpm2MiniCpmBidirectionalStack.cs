using System.Numerics.Tensors;
using System.Runtime.Intrinsics;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// Shared bidirectional (non-causal) MiniCPM transformer stack, factored out of
/// <see cref="VoxCpm2LocalEncoder"/> since VoxCPM2's local encoder AND its DiT estimator's
/// decoder (`generator.cpp`'s `VoxCPM2DiTEstimatorRuntime`) both call the SAME real
/// `minicpm_transformer(..., is_causal=false)` helper over the SAME real config shape
/// (`hidden_dim=1024`, `ffn_dim=4096`, `num_heads=16`, `num_layers=12`, `kv_channels=128`,
/// `num_key_value_heads=2` -- confirmed identical for both `encoder_config` and `dit_config` in
/// the real checkpoint's `config.json`), just with different learned weights and different input
/// sequence construction. Real NEOX+longrope RoPE (see <see cref="VoxCpm2LocalEncoder"/>'s doc
/// comment for the full derivation) is shared too.
/// </summary>
public static class VoxCpm2MiniCpmBidirectionalStack
{
    public const int HiddenDim = 1024;
    public const int NumHeads = 16;
    public const int NumKvHeads = 2;

    /// <summary>Values per head in VoxCPM2. The first VoxCPM has half as many; the layers know theirs (<see cref="VoxCpm2MiniCpmLayerWeights.RopeFactors"/>).</summary>
    public const int HeadDim = 128;

    public const int FfnDim = 4096;
    public const float RopeTheta = 10000f;
    public const float RmsNormEps = 1e-5f;

    /// <summary>
    /// Runs one or more sequences of <paramref name="seqLen"/> rows, laid one after another in <paramref name="hidden"/>. They do not see each
    /// other; running them together reads the weights from memory once instead of once per sequence, which is most of the cost of so few rows.
    /// </summary>
    public static unsafe float[][] Run(float[][] hidden, VoxCpm2MiniCpmLayerWeights[] layers, float[] finalNorm, int seqLen)
    {
        int rows = hidden.Length;
        if (rows % seqLen != 0) throw new ArgumentException($"{rows} rows are not whole sequences of {seqLen}.", nameof(hidden));
        float[] factors = layers[0].RopeFactors;
        int halfDim = factors.Length, headDim = 2 * halfDim;
        var (cos, sin) = RopeTable(factors, seqLen);
        int qOut = NumHeads * headDim;
        int kvOut = NumKvHeads * headDim;

        var current = new float[rows * HiddenDim];
        for (int t = 0; t < rows; t++)
            Array.Copy(hidden[t], 0, current, t * HiddenDim, HiddenDim);

        var normed = new float[rows * HiddenDim];
        var q = new float[rows * qOut];
        var k = new float[rows * kvOut];
        var v = new float[rows * kvOut];
        var context = new float[rows * qOut];
        var attnOut = new float[rows * HiddenDim];
        var ffnNormed = new float[rows * HiddenDim];
        var gate = new float[rows * FfnDim];
        var up = new float[rows * FfnDim];
        var down = new float[rows * HiddenDim];

        fixed (float* currentPtr = current, normedPtr = normed,
               attnOutPtr = attnOut,
               ffnNormedPtr = ffnNormed, gatePtr = gate, upPtr = up, downPtr = down,
               finalNormPtr = finalNorm)
        {
            foreach (var layer in layers)
            {
                fixed (float* inNormPtr = layer.InputNorm, postNormPtr = layer.PostNorm)
                {
                    // 1. Input Norm
                    for (int t = 0; t < rows; t++)
                        SimdKernels.RmsNorm(normedPtr + t * HiddenDim, currentPtr + t * HiddenDim, inNormPtr, HiddenDim, RmsNormEps);

                    // 2. Q, K, V Projections (Batched GEMM)
                    layer.Q.Forward(normed, q, rows);
                    layer.K.Forward(normed, k, rows);
                    layer.V.Forward(normed, v, rows);

                    // 3. RoPE
                    for (int t = 0; t < rows; t++)
                    {
                        int at = t % seqLen * halfDim;
                        for (int h = 0; h < NumHeads; h++) Rotate(q.AsSpan(t * qOut + h * headDim, headDim), cos.AsSpan(at, halfDim), sin.AsSpan(at, halfDim));
                        for (int h = 0; h < NumKvHeads; h++) Rotate(k.AsSpan(t * kvOut + h * headDim, headDim), cos.AsSpan(at, halfDim), sin.AsSpan(at, halfDim));
                    }

                    // 4. Attention
                    Parallel.For(0, rows, row => Attend(q, k, v, context, row, seqLen, headDim));

                    // 5. O Projection (Batched GEMM)
                    layer.O.Forward(context, attnOut, rows);

                    // 6. Residual Add
                    TensorPrimitives.Add(new ReadOnlySpan<float>(currentPtr, rows * HiddenDim),
                                         new ReadOnlySpan<float>(attnOutPtr, rows * HiddenDim),
                                         new Span<float>(currentPtr, rows * HiddenDim));

                    // 7. Post Norm
                    for (int t = 0; t < rows; t++)
                        SimdKernels.RmsNorm(ffnNormedPtr + t * HiddenDim, currentPtr + t * HiddenDim, postNormPtr, HiddenDim, RmsNormEps);

                    // 8. Gate & Up Projections (Batched GEMM)
                    layer.Gate.Forward(ffnNormed, gate, rows);
                    layer.Up.Forward(ffnNormed, up, rows);

                    // 9. Fused SiLU(gate) * up
                    SimdKernels.SiLuMul(gatePtr, upPtr, rows * FfnDim);

                    // 10. Down Projection (Batched GEMM)
                    layer.Down.Forward(gate, down, rows);

                    // 11. Residual Add
                    TensorPrimitives.Add(new ReadOnlySpan<float>(currentPtr, rows * HiddenDim),
                                         new ReadOnlySpan<float>(downPtr, rows * HiddenDim),
                                         new Span<float>(currentPtr, rows * HiddenDim));
                }
            }

            // Final RmsNorm
            for (int t = 0; t < rows; t++)
                SimdKernels.RmsNorm(normedPtr + t * HiddenDim, currentPtr + t * HiddenDim, finalNormPtr, HiddenDim, RmsNormEps);
        }

        var output = new float[rows][];
        for (int t = 0; t < rows; t++)
        {
            output[t] = new float[HiddenDim];
            Array.Copy(normed, t * HiddenDim, output[t], 0, HiddenDim);
        }
        return output;
    }

    /// <summary>One row's attention to the rows of its own sequence.</summary>
    private static unsafe void Attend(float[] q, float[] k, float[] v, float[] context, int row, int seqLen, int headDim)
    {
        const int sharing = NumHeads / NumKvHeads;
        int qOut = NumHeads * headDim, kvOut = NumKvHeads * headDim;
        float scale = 1f / MathF.Sqrt(headDim);
        Span<float> scores = stackalloc float[seqLen];
        int first = row - row % seqLen;
        context.AsSpan(row * qOut, qOut).Clear();
        fixed (float* qRow = &q[row * qOut], kFirst = &k[first * kvOut], vFirst = &v[first * kvOut])
            for (int h = 0; h < NumHeads; h++)
            {
                int kvHead = h / sharing * headDim;
                for (int other = 0; other < seqLen; other++) scores[other] = SimdKernels.DotF32(qRow + h * headDim, kFirst + other * kvOut + kvHead, headDim) * scale;
                DenseKernels.SoftmaxInPlace(scores);
                var sum = context.AsSpan(row * qOut + h * headDim, headDim);
                for (int other = 0; other < seqLen; other++)
                    TensorPrimitives.FusedMultiplyAdd(new ReadOnlySpan<float>(vFirst + other * kvOut + kvHead, headDim), scores[other], sum, sum);
            }
    }

    /// <summary>The cosine and sine that <see cref="Rotate"/> needs at each position, [positions, factors].</summary>
    internal static unsafe (float[] Cos, float[] Sin) RopeTable(float[] factors, int positions)
    {
        var cos = new float[positions * factors.Length];
        var sin = new float[cos.Length];
        fixed (float* c = cos, s = sin, f = factors) SimdKernels.BuildRopeTable(c, s, positions, 2 * factors.Length, RopeTheta, f);
        return (cos, sin);
    }

    /// <summary>Turns a head's values in pairs, each of the first half with its counterpart in the second.</summary>
    internal static void Rotate(Span<float> head, ReadOnlySpan<float> cos, ReadOnlySpan<float> sin)
    {
        int half = head.Length / 2;
        for (int i = 0; i < half; i += Vector256<float>.Count)
        {
            Vector256<float> c = Vector256.Create(cos[i..]), s = Vector256.Create(sin[i..]), x0 = Vector256.Create<float>(head[i..]), x1 = Vector256.Create<float>(head[(half + i)..]);
            (x0 * c - x1 * s).CopyTo(head[i..]);
            (x0 * s + x1 * c).CopyTo(head[(half + i)..]);
        }
    }

    internal static unsafe float[][] RmsNormRows(float[][] rows, float[] weight)
    {
        var output = new float[rows.Length][];
        fixed (float* wPtr = weight)
        {
            for (int t = 0; t < rows.Length; t++)
            {
                output[t] = new float[rows[t].Length];
                fixed (float* outPtr = output[t], inPtr = rows[t])
                {
                    SimdKernels.RmsNorm(outPtr, inPtr, wPtr, rows[t].Length, RmsNormEps);
                }
            }
        }
        return output;
    }

    internal static unsafe float[] Linear(float[] input, float[] weight, float[] bias, int inDim, int outDim)
    {
        var output = new float[outDim];
        fixed (float* outPtr = output, wPtr = weight, inPtr = input)
        {
            if (bias.Length > 0)
            {
                fixed (float* bPtr = bias)
                {
                    SimdKernels.MatVecF32(outPtr, wPtr, bPtr, inPtr, outDim, inDim);
                }
            }
            else
            {
                SimdKernels.MatVecF32(outPtr, wPtr, null, inPtr, outDim, inDim);
            }
        }
        return output;
    }
}
