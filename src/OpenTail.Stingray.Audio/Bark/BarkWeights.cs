using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>Reads one of Bark's three networks from the checkpoint; <paramref name="prefix"/> starts all its names. Every length is checked.</summary>
internal sealed class BarkWeights(Func<string, float[]> read, Func<string, bool> contains, string prefix)
{
    public float[] Read(string name, int length)
    {
        name = prefix + name;
        if (!contains(name)) throw new InvalidDataException($"Bark checkpoint is missing tensor '{name}'.");
        float[] values = read(name);
        if (values.Length != length) throw new InvalidDataException($"Bark tensor '{name}' has {values.Length} values; expected {length}.");
        return values;
    }

    public DenseMatrix Matrix(string name, int outDim, int inDim, DensePrecision precision) => DenseMatrix.Create(Read(name, outDim * inDim), outDim, inDim, precision);

    /// <summary>The layers. No matrix has a bias; the norms of the fine model have one.</summary>
    public Gpt2Network Layers(DensePrecision precision, bool normBias)
    {
        const int D = BarkArchitecture.Hidden, Mlp = BarkArchitecture.MlpHidden;
        var layers = new Gpt2Layer[BarkArchitecture.Layers];
        for (int l = 0; l < layers.Length; l++)
        {
            string p = $"layers.{l}.";
            layers[l] = new Gpt2Layer
            {
                Norm1 = Read(p + "layernorm_1.weight", D),
                Norm1Bias = normBias ? Read(p + "layernorm_1.bias", D) : null,
                Qkv = Matrix(p + "attn.att_proj.weight", 3 * D, D, precision),
                Mix = Matrix(p + "attn.out_proj.weight", D, D, precision),
                Norm2 = Read(p + "layernorm_2.weight", D),
                Norm2Bias = normBias ? Read(p + "layernorm_2.bias", D) : null,
                Up = Matrix(p + "mlp.in_proj.weight", Mlp, D, precision),
                Down = Matrix(p + "mlp.out_proj.weight", D, Mlp, precision),
            };
        }
        return new Gpt2Network(layers, BarkArchitecture.Heads, exactGelu: true);
    }
}
