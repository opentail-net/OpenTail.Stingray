namespace OpenTail.Stingray.Diffusion.Chroma;

/// <summary>
/// Chroma's small network that gives every block its shifts, scales and gates, in one table (the order is <see cref="FluxParams"/>'s). Its only input is the noise level, so
/// all passes of a step share the table. Reference: stable-diffusion.cpp's <c>ChromaApproximator</c> and ComfyUI's <c>Approximator</c>.
/// </summary>
internal sealed class ChromaModulationTable(CachedWeightReader reader, QuantizedWeightCache linear, FluxParams p)
{
    private const string Prefix = "distilled_guidance_layer.";
    private const int Inputs = 64, Layers = 5;

    private readonly int _inner = reader.Get(Prefix + "in_proj.bias").Length;
    private float _level = float.NaN;
    private float[] _table = [];

    /// <returns>[<see cref="FluxParams.ModulationRows"/>, hidden]. The same array until another level is asked for.</returns>
    public float[] At(float level)
    {
        if (level == _level) return _table;
        int rows = p.ModulationRows;
        var x = Affine("in_proj", Input(level, rows), rows, Inputs, _inner);
        for (int i = 0; i < Layers; i++)
        {
            var change = (float[])x.Clone();
            DiffusionOps.RmsNorm(change, reader.Get($"{Prefix}norms.{i}.scale"), _inner, eps: 1e-6f);
            change = Affine($"layers.{i}.in_layer", change, rows, _inner, _inner);
            DiffusionOps.SiluInPlace(change);
            TensorPrimitives.Add(x, Affine($"layers.{i}.out_layer", change, rows, _inner, _inner), x);
        }
        (_level, _table) = (level, Affine("out_proj", x, rows, _inner, p.HiddenSize));
        return _table;
    }

    /// <summary>A row for each entry of the table: the level, a guidance of 0 (the model's guidance is two passes, not an input), and the entry's own number.</summary>
    internal static float[] Input(float level, int rows)
    {
        float[] shared = [.. FluxDiT.TimestepEmbedding(level, Inputs / 4), .. FluxDiT.TimestepEmbedding(0f, Inputs / 4)];
        var input = new float[rows * Inputs];
        for (int row = 0; row < rows; row++)
        {
            shared.CopyTo(input, row * Inputs);
            FluxDiT.TimestepEmbedding(row, Inputs / 2).CopyTo(input, row * Inputs + Inputs / 2);
        }
        return input;
    }

    private float[] Affine(string name, float[] x, int rows, int from, int to) => linear.Linear($"{Prefix}{name}.weight", x, reader.Get($"{Prefix}{name}.bias"), rows, from, to);
}
