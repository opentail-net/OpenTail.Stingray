using System.Text.Json;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.Flux3Klein;

/// <summary>
/// The turbo add-on of FLUX.3 Klein, for the slow model: low-rank pairs for the picture's blocks (rank 128, each scaled by alpha / rank), and a
/// bank of output heads, one per fine step of a 128-step grid. Eight or four steps take equal jumps of the grid, and the last layer of a jump
/// is its fine steps' heads, weighted by their share of the level change. The file stays open until disposed. The model checks every pair
/// against its own matrices when it is made, so a renamed or missing part is an error, not a quieter picture.
/// </summary>
public sealed class Flux3KleinTurbo : IDisposable
{
    /// <summary>The rank of every low-rank pair.</summary>
    public const int Rank = 128;

    /// <summary>The fine steps of the grid, which the head bank has one head for each of.</summary>
    public const int Grid = 128;

    private const string Prefix = "diffusion_model.", HeadsName = "pdd.heads";
    private const string LoraA = ".lora_A.weight", LoraB = ".lora_B.weight", Alpha = ".alpha";

    private readonly SafetensorsLoader _file;
    private readonly string _name;
    private readonly float[] _sigmas;
    private readonly int _channels, _hidden;

    /// <summary>Matrix name (as the model names it) to the file's tensor names of its A, B and alpha.</summary>
    private readonly Dictionary<string, (string A, string B, string Alpha)> _pairs = new(StringComparer.Ordinal);

    private Flux3KleinTurbo(SafetensorsLoader file, string name, float[] sigmas)
    {
        (_file, _name, _sigmas) = (file, name, sigmas);
        if (!file.Contains(HeadsName)) throw new InvalidDataException($"{name} has no {HeadsName}: it is not the FLUX.3 Klein turbo add-on.");
        int[] heads = file.GetShape(HeadsName);
        if (heads.Length != 3 || heads[0] != Grid)
            throw new InvalidDataException($"{name}: {HeadsName} should be [{Grid}, channels, hidden]; it is [{string.Join(", ", heads)}].");
        if (file.GetDtype(HeadsName) != "F32") throw new InvalidDataException($"{name}: {HeadsName} should be F32, not {file.GetDtype(HeadsName)}.");
        (_channels, _hidden) = (heads[1], heads[2]);

        // Every tensor is a pair part (A, B or alpha) or the heads; any other name is an error that names it.
        var names = file.TensorNames.ToList();
        var bases = new HashSet<string>(StringComparer.Ordinal);
        foreach (string tensor in names)
        {
            if (tensor == HeadsName) continue;
            if (!tensor.StartsWith(Prefix, StringComparison.Ordinal)) throw new InvalidDataException($"{name}: unexpected tensor {tensor}.");
            string rest = tensor[Prefix.Length..];
            if (rest.EndsWith(LoraA, StringComparison.Ordinal)) bases.Add(rest[..^LoraA.Length]);
            else if (!rest.EndsWith(LoraB, StringComparison.Ordinal) && !rest.EndsWith(Alpha, StringComparison.Ordinal))
                throw new InvalidDataException($"{name}: unexpected tensor {tensor}.");
        }
        foreach (string tensor in names)
        {
            if (tensor == HeadsName || !tensor.StartsWith(Prefix, StringComparison.Ordinal)) continue;
            string rest = tensor[Prefix.Length..];
            string? baseName = rest.EndsWith(LoraB, StringComparison.Ordinal) ? rest[..^LoraB.Length]
                : rest.EndsWith(Alpha, StringComparison.Ordinal) ? rest[..^Alpha.Length] : null;
            if (baseName is not null && !bases.Contains(baseName))
                throw new InvalidDataException($"{name}: {tensor} has no lora_A for {baseName}.");
        }
        foreach (string b in bases)
        {
            string a = Prefix + b + LoraA, up = Prefix + b + LoraB, alpha = Prefix + b + Alpha;
            if (!file.Contains(up)) throw new InvalidDataException($"{name}: {b} has a lora_A but no lora_B.");
            if (!file.Contains(alpha)) throw new InvalidDataException($"{name}: {b} has no alpha.");
            int[] downShape = file.GetShape(a), upShape = file.GetShape(up);
            if (downShape.Length != 2 || downShape[0] != Rank || upShape.Length != 2 || upShape[1] != Rank)
                throw new InvalidDataException($"{name}: the pair for {b} should be [{Rank}, in] and [out, {Rank}]; it is [{string.Join(", ", downShape)}] and [{string.Join(", ", upShape)}].");
            _pairs[b + ".weight"] = (a, up, alpha);
        }
    }

    /// <summary>
    /// Opens the add-on and reads its grid. Refuses a file that has no grid (so it is not this add-on), or whose tensors are not the add-on's shapes.
    /// </summary>
    public static Flux3KleinTurbo Open(string path)
    {
        if (!File.Exists(path)) throw new FileNotFoundException($"The FLUX.3 turbo add-on was not found: {path}", path);
        string name = Path.GetFileName(path);
        if (!SafetensorsLoader.ReadMetadata(path).TryGetValue("pdd_config", out string? json))
            throw new InvalidDataException($"{name} has no pdd_config in its metadata, so it is not the FLUX.3 Klein turbo add-on.");
        float[] sigmas = ReadSigmas(json, name);

        var file = SafetensorsLoader.Open(path);
        try
        {
            return new Flux3KleinTurbo(file, name, sigmas);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    /// <summary>The grid's noise levels (sigmas, already shifted): 128 or 129 values, the last one missing meaning 0.</summary>
    private static float[] ReadSigmas(string json, string name)
    {
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        if (!root.TryGetProperty("trajectory_steps", out var trajectory) || trajectory.GetInt32() != Grid)
            throw new InvalidDataException($"{name}: the pdd_config trajectory is not {Grid} steps.");
        if (!root.TryGetProperty("sigmas", out var values) || values.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException($"{name}: the pdd_config has no sigmas.");
        float[] sigmas = values.EnumerateArray().Select(e => (float)e.GetDouble()).ToArray();
        if (sigmas.Length is not (Grid or Grid + 1))
            throw new InvalidDataException($"{name}: the pdd_config has {sigmas.Length} sigmas; expected {Grid} or {Grid + 1}.");
        return sigmas;
    }

    /// <summary>
    /// Checks the pairs against the model's matrices: each pair must be one of them with its size, and each of them must have a pair.
    /// </summary>
    /// <param name="matrices">The model's matrices that the add-on can change: name, rows (out) and columns (in).</param>
    internal void Check(IEnumerable<(string Name, int Rows, int Cols)> matrices)
    {
        var want = matrices.ToDictionary(m => m.Name, m => (m.Rows, m.Cols), StringComparer.Ordinal);
        foreach (var (matrix, pair) in _pairs)
        {
            if (!want.TryGetValue(matrix, out var size))
                throw new InvalidDataException($"{_name} changes {matrix}, which the model does not have.");
            int[] down = _file.GetShape(pair.A), up = _file.GetShape(pair.B);
            if (down[1] != size.Cols || up[0] != size.Rows)
                throw new InvalidDataException($"{_name}: the pair for {matrix} is [{Rank}, {down[1]}] and [{up[0]}, {Rank}], but the model's matrix is {size.Rows} x {size.Cols}.");
        }
        foreach (string matrix in want.Keys)
            if (!_pairs.ContainsKey(matrix)) throw new InvalidDataException($"{_name} has no pair for {matrix}, which the model has.");
    }

    /// <summary>Whether the add-on has a pair for this matrix.</summary>
    public bool Contains(string matrix) => _pairs.ContainsKey(matrix);

    /// <summary>
    /// The pair of a matrix: A [<see cref="Rank"/>, in] and B [out, <see cref="Rank"/>], with B already multiplied by alpha / rank, so that
    /// the matrix's change is B (A x).
    /// </summary>
    public (float[] A, float[] B) ReadPair(string matrix)
    {
        var (a, b, alpha) = _pairs[matrix];
        float factor = _file.ReadF32(alpha)[0] / Rank;
        float[] down = _file.ReadF32(a), up = _file.ReadF32(b);
        if (factor != 1f)
            for (int i = 0; i < up.Length; i++) up[i] *= factor;
        return (down, up);
    }

    /// <summary>Whether the add-on runs this many steps: 8 or 4.</summary>
    public static bool IsStepCount(int steps) => steps is 8 or 4;

    /// <summary>The grid points where the steps start, then the end: 0, Grid / steps, and so on up to Grid.</summary>
    public static int[] Jumps(int steps)
    {
        if (!IsStepCount(steps)) throw new ArgumentException($"The FLUX.3 turbo add-on runs 8 or 4 steps, not {steps}.", nameof(steps));
        int block = Grid / steps;
        return [.. Enumerable.Range(0, steps + 1).Select(k => k * block)];
    }

    /// <summary>The noise levels of the steps: each step's level at its grid point, then 0 after the last step. <paramref name="steps"/> + 1 values.</summary>
    public float[] Levels(int steps)
    {
        int[] jumps = Jumps(steps);
        var levels = new float[steps + 1];
        for (int k = 0; k < steps; k++) levels[k] = SigmaAt(jumps[k]);
        return levels;
    }

    /// <summary>
    /// The last layer of one step: the heads of its fine steps, weighted by their share of the level change (the author's fuse_heads).
    /// Replaces <c>final_layer.image.linear</c>. Returns [channels, hidden].
    /// </summary>
    public float[] LastLayer(int steps, int step)
    {
        int[] jumps = Jumps(steps);
        int from = jumps[step], to = jumps[step + 1];
        float span = SigmaAt(from) - SigmaAt(to);
        int size = _channels * _hidden;
        var result = new float[size];
        unsafe
        {
            _file.TryGetMappedPointer(HeadsName, out byte* bytes, out long length, out string dtype);
            if (dtype != "F32" || length != (long)Grid * size * sizeof(float))
                throw new InvalidDataException($"{_name}: {HeadsName} is not the expected F32 bank.");
            float* heads = (float*)bytes;
            for (int i = from; i < to; i++)
            {
                float share = (SigmaAt(i) - SigmaAt(i + 1)) / span;
                float* head = heads + (long)i * size;
                for (int j = 0; j < size; j++) result[j] += share * head[j];
            }
        }
        return result;
    }

    private float SigmaAt(int index) => index < _sigmas.Length ? _sigmas[index] : 0f;

    public void Dispose() => _file.Dispose();
}
