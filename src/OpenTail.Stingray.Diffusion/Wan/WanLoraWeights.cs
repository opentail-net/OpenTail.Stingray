using OpenTail.Stingray.Core;
using System.Numerics.Tensors;
using System.Collections.Concurrent;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>Applies a Wan transformer LoRA when its GGUF weight is read, leaving untouched tensors quantized and mapped.</summary>
internal sealed class WanLoraWeights : IWeightLoader, IWeightLinearDelta
{
    private sealed record Pair(LoraPart Part, int Rows, int Columns);

    private readonly IWeightLoader _checkpoint;
    private readonly SafetensorsLoader _lora;
    private readonly Dictionary<string, List<Pair>> _pairs = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<LoraPart, (float[] Down, float[] Up)> _factorCache = new();
    private bool _disposed;

    internal int AdaptedWeightCount => _pairs.Count;

    private WanLoraWeights(IWeightLoader checkpoint, LoraFile lora)
    {
        _checkpoint = checkpoint;
        var parts = LoraPart.Open(lora, out var loraWeights);
        _lora = loraWeights;
        try
        {
            int used = 0;
            foreach (var part in parts)
            {
                string layer = part.Layer;
                foreach (string prefix in new[] { "base_model.model.", "model.diffusion_model.", "diffusion_model." })
                    if (layer.StartsWith(prefix, StringComparison.Ordinal))
                    {
                        layer = layer[prefix.Length..];
                        break;
                    }

                string weight = layer + ".weight";
                if (!_checkpoint.TryGetRaw(weight, out _, out _, out _, out int rows, out int columns))
                    throw new InvalidDataException($"{Path.GetFileName(lora.Path)} was made for another model: its {part.Layer} has no GGUF tensor '{weight}'.");

                int[] down = part.File.GetShape(part.Down), up = part.File.GetShape(part.Up);
                if (down.Length != 2 || up.Length != 2 || down[0] != part.Rank || up[1] != part.Rank || down[1] != columns || up[0] != rows)
                    throw new InvalidDataException($"{Path.GetFileName(lora.Path)} was made for another model: {part.Layer} does not fit [{rows}, {columns}].");

                if (!_pairs.TryGetValue(weight, out var pairs)) _pairs[weight] = pairs = [];
                pairs.Add(new(part, rows, columns));
                used++;
            }
            LoraPart.RequireAll(lora, used, parts.Count);
        }
        catch
        {
            _lora.Dispose();
            throw;
        }
    }

    public static IWeightLoader Open(string checkpointPath, LoraFile lora)
    {
        if (!checkpointPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException("Wan transformer LoRAs currently need a GGUF Wan checkpoint.");
        var checkpoint = GgufWeightLoader.Open(checkpointPath);
        try { return new WanLoraWeights(checkpoint, lora); }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    public bool Contains(string name) => _checkpoint.Contains(name);

    public float[] ReadF32(string name)
    {
        float[] weight = _checkpoint.ReadF32(name);
        if (!_pairs.TryGetValue(name, out var pairs)) return weight;
        foreach (var pair in pairs)
        {
            var (down, up) = Factors(pair.Part);
            Parallel.For(0, pair.Rows, row =>
            {
                var target = weight.AsSpan(row * pair.Columns, pair.Columns);
                for (int rank = 0; rank < pair.Part.Rank; rank++)
                    TensorPrimitives.MultiplyAdd(
                        down.AsSpan(rank * pair.Columns, pair.Columns),
                        pair.Part.Scale * up[row * pair.Part.Rank + rank], target, target);
            });
        }
        return weight;
    }

    public void AddLinearDelta(string weightName, ReadOnlySpan<float> input, Span<float> output, int rows, int inDim, int outDim)
    {
        if (!_pairs.TryGetValue(weightName, out var pairs)) return;
        if (pairs.Count != 1) throw new InvalidDataException($"Multiple Wan LoRAs target '{weightName}', which this adapter does not support.");
        var pair = pairs[0];
        if (pair.Rows != outDim || pair.Columns != inDim || input.Length != rows * inDim || output.Length != rows * outDim)
            throw new InvalidDataException($"Wan LoRA '{pair.Part.Layer}' does not fit a {rows} x {inDim} to {outDim} linear operation.");

        var (down, up) = Factors(pair.Part);
        int rank = pair.Part.Rank;
        var reduced = new float[rows * rank];
        for (int row = 0; row < rows; row++)
        {
            var values = input.Slice(row * inDim, inDim);
            for (int r = 0; r < rank; r++)
                reduced[row * rank + r] = TensorPrimitives.Dot(down.AsSpan(r * inDim, inDim), values);
        }

        for (int row = 0; row < rows; row++)
        {
            var values = reduced.AsSpan(row * rank, rank);
            for (int channel = 0; channel < outDim; channel++)
                output[row * outDim + channel] += pair.Part.Scale * TensorPrimitives.Dot(up.AsSpan(channel * rank, rank), values);
        }
    }

    private (float[] Down, float[] Up) Factors(LoraPart part) => _factorCache.GetOrAdd(part,
        static item => (item.File.ReadF32(item.Down), item.File.ReadF32(item.Up)));

    public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
    {
        return _checkpoint.TryGetRaw(name, out dataPtr, out byteLen, out dtype, out rows, out cols);
    }

    public bool TryGetHalf(string name, out nint data, out long count)
    {
        return _checkpoint.TryGetHalf(name, out data, out count);
    }

    public void ReleasePages() => _checkpoint.ReleasePages();

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _factorCache.Clear();
        _lora.Dispose();
        _checkpoint.Dispose();
    }
}
