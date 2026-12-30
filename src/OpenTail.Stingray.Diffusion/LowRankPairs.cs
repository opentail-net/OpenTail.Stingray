using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion;

/// <summary>A layer of a transformer that an add-on may change: its name in the model's file and in Diffusers, and its matrix's size.</summary>
/// <param name="JointRows">0, or how many rows the matrix has when Diffusers keeps its parts as layers of their own. This is then one of those parts.</param>
/// <param name="FirstRow">Where in the matrix that part starts.</param>
internal readonly record struct LoraLayer(string Name, string DiffusersName, int Rows, int Columns, int JointRows = 0, int FirstRow = 0)
{
    /// <summary>What add-ons call this layer.</summary>
    public string[] Names => JointRows > 0 ? [DiffusersName] : [Name, DiffusersName];
}

/// <summary>
/// Add-ons (LoRA) for a transformer whose matrices stay packed as the file has them: the change is not worked into a matrix but added to its product,
/// y += Up (Down x). Where several add-ons change one matrix, their pairs are joined into one whose rank is the sum of theirs.
/// </summary>
public sealed class LowRankPairs : IDisposable
{
    /// <summary>Down [Rank, columns] and Up [rows, Rank]. The strength is already in Up.</summary>
    internal sealed record Pair(float[] Down, float[] Up, int Rank)
    {
        /// <summary>
        /// The pair for these rows of the matrix, in this order, without the ranks that change none of them. Files that join queries, keys and values have a third of their ranks for each.
        /// </summary>
        public Pair? WithRows(int[] rows)
        {
            int[] used = [.. Enumerable.Range(0, Rank).Where(r => Array.Exists(rows, row => Up[row * Rank + r] != 0))];
            if (used.Length == 0) return null;
            int columns = Down.Length / Rank;
            var down = new float[used.Length * columns];
            var up = new float[rows.Length * used.Length];
            for (int r = 0; r < used.Length; r++) Down.AsSpan(used[r] * columns, columns).CopyTo(down.AsSpan(r * columns));
            for (int i = 0; i < rows.Length; i++)
                for (int r = 0; r < used.Length; r++) up[i * used.Length + r] = Up[rows[i] * Rank + used[r]];
            return new(down, up, used.Length);
        }
    }

    private readonly List<SafetensorsLoader> _files = [];
    private readonly Dictionary<string, List<(LoraPart File, LoraLayer Place)>> _parts = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Pair> _onProcessor = new(StringComparer.Ordinal);

    /// <param name="loras">Read until this object is disposed.</param>
    internal LowRankPairs(IReadOnlyList<LoraFile> loras, IEnumerable<LoraLayer> layers)
    {
        var places = new Dictionary<string, LoraLayer>(StringComparer.Ordinal);
        foreach (var layer in layers)
            foreach (string name in layer.Names)
            {
                places[LoraPart.PlainNetworkName(name)] = layer;
                places[name.Replace('.', '_')] = layer; // Some files write the network's names with nothing before them.
            }
        try
        {
            foreach (var lora in loras)
            {
                var parts = LoraPart.Open(lora, out var file);
                _files.Add(file);
                int used = 0;
                foreach (var part in parts)
                {
                    if (!places.TryGetValue(part.PlainName, out var layer)) continue;
                    if (file.GetShape(part.Down) is not [_, var columns] || file.GetShape(part.Up) is not [var rows, var rank] || (rows, columns, rank) != (layer.Rows, layer.Columns, part.Rank))
                        throw new InvalidDataException($"{Path.GetFileName(lora.Path)} was made for another model: its {part.Layer} does not fit {layer.Names[0]} [{layer.Rows}, {layer.Columns}].");
                    if (!_parts.TryGetValue(layer.Name, out var known)) _parts[layer.Name] = known = [];
                    known.Add((part, layer));
                    used++;
                }
                LoraPart.RequireAll(lora, used, parts.Count);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
        MaxRank = _parts.Values.Max(parts => parts.Sum(p => p.File.Rank));
    }

    /// <summary>The largest rank that <see cref="Read"/> returns; <see cref="ReadStacked"/> may return twice that.</summary>
    internal int MaxRank { get; }

    /// <summary>The pair of a layer, or null when no add-on changes it.</summary>
    internal Pair? Read(string layer)
    {
        if (!_parts.TryGetValue(layer, out var parts)) return null;
        int rank = parts.Sum(p => p.File.Rank), rows = Math.Max(parts[0].Place.Rows, parts[0].Place.JointRows), from = 0;
        var down = new List<float[]>();
        var up = new float[rows * rank];
        foreach (var (part, place) in parts)
        {
            down.Add(part.File.ReadF32(part.Down));
            float[] values = part.File.ReadF32(part.Up);
            for (int row = 0; row < place.Rows; row++)
                TensorPrimitives.Multiply(values.AsSpan(row * part.Rank, part.Rank), part.Scale, up.AsSpan((place.FirstRow + row) * rank + from, part.Rank));
            from += part.Rank;
        }
        return new(down is [var only] ? only : [.. down.SelectMany(d => d)], up, rank);
    }

    /// <summary>The pair of two layers of one size whose matrices are stacked, the upper one first, or null when no add-on changes either.</summary>
    internal Pair? ReadStacked(string upper, string lower, int rowsEach)
    {
        Pair? a = Read(upper), b = Read(lower);
        if (a is null && b is null) return null;
        int first = a?.Rank ?? 0, rank = first + (b?.Rank ?? 0);
        var up = new float[2 * rowsEach * rank];
        for (int row = 0; row < rowsEach; row++)
        {
            a?.Up.AsSpan(row * a.Rank, a.Rank).CopyTo(up.AsSpan(row * rank));
            b?.Up.AsSpan(row * b.Rank, b.Rank).CopyTo(up.AsSpan((rowsEach + row) * rank + first));
        }
        return new([.. a?.Down ?? [], .. b?.Down ?? []], up, rank);
    }

    /// <summary>Adds the change of a layer to its product, on the processor: y [n, rows] += Up (Down x [n, columns]).</summary>
    internal void AddTo(Span<float> y, string layer, ReadOnlySpan<float> x, int n)
    {
        if (!_onProcessor.TryGetValue(layer, out var pair))
        {
            if (Read(layer) is not { } read) return;
            _onProcessor[layer] = pair = read;
        }
        var low = new float[n * pair.Rank];
        DiffusionOps.Linear(x, pair.Down, ReadOnlySpan<float>.Empty, low, n, pair.Down.Length / pair.Rank, pair.Rank);
        TensorPrimitives.Add(y, DiffusionOps.Linear(low, pair.Up, null, n, pair.Rank, pair.Up.Length / pair.Rank), y);
    }

    public void Dispose()
    {
        foreach (var file in _files) file.Dispose();
    }
}

/// <summary>A pair of an add-on on a graphics device: Down [Rank, in] and Up [out, Rank].</summary>
internal sealed record DeviceLowRank(CoreTensor Down, CoreTensor Up, int Rank)
{
    /// <summary>At the precision the device multiplies fastest.</summary>
    public static DeviceLowRank Upload(IComputeBackend device, float[] down, float[] up, int rank) =>
        new(QuantizedGpuUpload.UploadFloats(device, down, TensorShape.D2(rank, down.Length / rank)), QuantizedGpuUpload.UploadFloats(device, up, TensorShape.D2(up.Length / rank, rank)), rank);

    public static DeviceLowRank? Upload(IComputeBackend device, LowRankPairs.Pair? pair) => pair is null ? null : Upload(device, pair.Down, pair.Up, pair.Rank);

    public static IEnumerable<CoreTensor> Tensors(params DeviceLowRank?[] pairs) => pairs.Where(p => p is not null).SelectMany(p => new[] { p!.Down, p.Up });

    /// <summary>dst [rows, outDim] += Up (Down src [rows, inDim]). The device's barrier after each dispatch orders the three steps.</summary>
    /// <param name="low">Working buffer of at least [rows, Rank].</param>
    /// <param name="change">Working buffer of the size of <paramref name="dst"/>, as the whole of it is added.</param>
    public void AddTo(IComputeBackend device, CoreTensor dst, CoreTensor src, int rows, int inDim, int outDim, CoreTensor low, CoreTensor change)
    {
        var ops = (IVisionOpsBackend)device;
        ops.Sgemm(low, src, Down, rows, inDim, Rank);
        ops.Sgemm(change, low, Up, rows, Rank, outDim);
        device.AddInPlace(dst, change);
    }
}
