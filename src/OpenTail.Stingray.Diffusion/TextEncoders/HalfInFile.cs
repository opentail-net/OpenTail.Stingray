namespace OpenTail.Stingray.Diffusion.TextEncoders;

/// <summary>Products of the CLIP text encoders with weights that their file holds in half precision.</summary>
internal static class HalfInFile
{
    /// <summary>
    /// <see cref="DiffusionOps.Linear(float[], float[], float[], int, int, int)"/>, with the matrix multiplied where the file is mapped. Unpacking it first takes longer than the
    /// product of 77 tokens, and twice the file's memory. Matrices of another type are read with <paramref name="read"/>.
    /// </summary>
    public static unsafe float[] Linear(IWeightLoader file, string name, Func<string, float[]> read, float[] x, float[]? bias, int n, int inDim, int outDim)
    {
        if (!PackedSgemmF32.CanGemmStreaming(DType.Float16, inDim) || !file.TryGetHalf(name, out nint weights, out long count) || count != (long)inDim * outDim)
            return DiffusionOps.Linear(x, read(name), bias, n, inDim, outDim);

        var output = new float[n * outDim];
        fixed (float* px = x, po = output)
            PackedSgemmF32.GemmQuant(po, px, (byte*)weights, DType.Float16, n, outDim, inDim);
        if (bias is not null)
            for (int t = 0; t < n; t++)
            {
                var row = output.AsSpan(t * outDim, outDim);
                TensorPrimitives.Add(row, bias, row);
            }
        return output;
    }
}
