using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Core;

/// <summary>
/// Reads model files into the system's file cache on a thread of its own, in the order in which their layers are used, so that whoever maps them finds the pages
/// there. Without it a mapped file is read a little at a time, when each layer is reached, while the graphics chip waits. Files that are in memory already cost
/// about 0.05 s per GB. It is only a hint: nothing depends on it, and a file that cannot be read is left for its user to report.
/// </summary>
public sealed partial class ModelReadAhead : IDisposable
{
    private const long Part = 8 << 20;

    private readonly Thread _thread;
    private volatile bool _stop;

    /// <param name="files">In the order of their use: GGUF or safetensors files, or folders of the latter. <c>Needed</c> says which tensors are used; null means all.</param>
    /// <returns>Null when switched off with <c>STINGRAY_PREFAULT=0</c>.</returns>
    public static ModelReadAhead? Start(params (string Path, Func<string, bool>? Needed)[] files) =>
        Environment.GetEnvironmentVariable("STINGRAY_PREFAULT") == "0" ? null : new ModelReadAhead(files);

    private ModelReadAhead((string Path, Func<string, bool>? Needed)[] files)
    {
        _thread = new Thread(() => Run(files)) { IsBackground = true, Name = "Model read-ahead" };
        _thread.Start();
    }

    /// <summary>Stops reading, and closes the file, before it returns.</summary>
    public void Dispose()
    {
        _stop = true;
        _thread.Join();
    }

    private void Run((string Path, Func<string, bool>? Needed)[] files)
    {
        // Twice: once for the cache, and once for the copy that most users make on the graphics chip. A file that does not fit would push out what was read before.
        long room = PhysicalMemory.AvailableBytes() / 2;
        foreach (var (path, needed) in files)
        {
            if (_stop) return;
            try
            {
                if (!path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
                {
                    using var file = Directory.Exists(path) ? SafetensorsLoader.OpenDirectory(path) : SafetensorsLoader.Open(path);
                    if (!Read(file.TensorNames.Where(name => needed is null || needed(name)).Select(name => Mapped(file, name)), ref room)) return;
                }
                else
                {
                    using var file = GgufModel.Open(path);
                    if (!Read(file.Tensors.Where(t => needed is null || needed(t.Name)).Select(t => Mapped(file, t)), ref room)) return;
                }
            }
            catch (Exception)
            {
                // Its user opens the same file and says what is wrong with it.
            }
        }
    }

    private bool Read(IEnumerable<(string Name, nint Data, long Bytes)> tensors, ref long room)
    {
        var parts = tensors.ToArray();
        room -= parts.Sum(p => p.Bytes);
        if (room < 0) return false;
        foreach (var (_, data, bytes) in InOrderOfUse(parts))
            for (long at = 0; at < bytes; at += Part)
            {
                if (_stop) return false;
                MappedPages.ReadAhead([((nint)(data + at), Math.Min(Part, bytes - at))]);
            }
        return true;
    }

    /// <summary>
    /// Files list their tensors by the alphabet, which would leave layers 2 to 9 for the end. Here layer 2 comes before layer 10, and before the big stacks of layers
    /// comes all the rest, a few percent of the file: much of it is used first, and would have to share the disk with the big layers being read.
    /// </summary>
    internal static IEnumerable<(string Name, nint Data, long Bytes)> InOrderOfUse(IReadOnlyCollection<(string Name, nint Data, long Bytes)> tensors)
    {
        static string Stack(string name) => Number().Match(name) is { Success: true } number ? name[..number.Index] : name;
        long total = tensors.Sum(t => t.Bytes);
        var big = tensors.GroupBy(t => Stack(t.Name)).Where(stack => stack.Sum(t => t.Bytes) > total / 10).Select(stack => stack.Key).ToHashSet();
        return tensors.OrderBy(t => big.Contains(Stack(t.Name))).ThenBy(t => Number().Replace(t.Name, m => m.Value.PadLeft(6, '0')), StringComparer.Ordinal);
    }

    private static unsafe (string, nint, long) Mapped(SafetensorsLoader file, string name) =>
        file.TryGetMappedPointer(name, out byte* data, out long bytes, out _) ? (name, (nint)data, bytes) : (name, 0, 0);

    private static unsafe (string, nint, long) Mapped(GgufModel file, GgufTensorInfo tensor) => (tensor.Name, (nint)file.GetTensorDataPtr(tensor), tensor.ByteSize);

    [GeneratedRegex(@"\d+")]
    private static partial Regex Number();
}
