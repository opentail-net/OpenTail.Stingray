using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Numbers from a fixed seed under every name asked for.</summary>
internal sealed class MadeUpWeights : IWeightLoader
{
    private readonly Dictionary<string, float[]> _values = [];

    public MadeUpWeights(params (string Name, int Size, float Reach)[] tensors)
    {
        var random = new Random(3);
        foreach (var (name, size, reach) in tensors) _values[name] = [.. Enumerable.Range(0, size).Select(_ => (random.NextSingle() * 2 - 1) * reach)];
    }

    public bool Contains(string name) => _values.ContainsKey(name);
    public float[] ReadF32(string name) => (float[])_values[name].Clone();
    public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
    {
        (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
        return false;
    }
    public void Dispose() { }
}
