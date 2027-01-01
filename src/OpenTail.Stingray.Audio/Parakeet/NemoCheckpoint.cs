using System.Formats.Tar;
using System.Globalization;
using System.IO.Compression;
using System.Text;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.Parakeet;

/// <summary>
/// NVIDIA NeMo's own file, <c>.nemo</c>: an archive (packed or not) with the settings in YAML, the pieces of text and a PyTorch checkpoint. Only what a recogniser needs is read:
/// plain values one level below a top section, the vocabulary and the weights.
/// </summary>
internal sealed class NemoCheckpoint : IDisposable
{
    private readonly Dictionary<(string Section, string Key), string> _settings = [];
    private readonly TorchCheckpointReader _weights;

    public string Path { get; }

    /// <summary>The pieces of text by their number, as SentencePiece writes them (a word begins with U+2581).</summary>
    public string[] Pieces { get; }

    public NemoCheckpoint(string path)
    {
        Path = path;
        string? yaml = null;
        string[]? pieces = null;
        MemoryStream? weights = null;
        using (var file = File.OpenRead(path))
        {
            bool packed = file.ReadByte() == 0x1F && file.ReadByte() == 0x8B;
            file.Position = 0;
            using Stream content = packed ? new GZipStream(file, CompressionMode.Decompress) : file;
            using var archive = new TarReader(content);
            while (archive.GetNextEntry() is { } entry)
            {
                if (entry.DataStream is not { } data) continue;
                string name = System.IO.Path.GetFileName(entry.Name);
                if (name == "model_config.yaml") yaml = ReadText(data);
                else if (name.EndsWith("tokenizer.vocab", StringComparison.Ordinal)) pieces = [.. ReadText(data).Split('\n').Where(static line => line.Contains('\t')).Select(static line => line[..line.IndexOf('\t')])];
                else if (name == "model_weights.ckpt")
                {
                    weights = new MemoryStream(checked((int)entry.Length));
                    data.CopyTo(weights);
                    weights.Position = 0;
                }
            }
        }
        if (yaml is null || weights is null || pieces is null)
            throw new InvalidDataException($"{path}: a .nemo file with model_config.yaml, model_weights.ckpt and a SentencePiece vocabulary (tokenizer.vocab) is needed.");
        Pieces = pieces;

        string section = "";
        foreach (string line in yaml.Split('\n'))
        {
            string text = line.TrimEnd();
            int colon = text.IndexOf(':');
            if (colon < 0) continue;
            if (text[0] != ' ') section = text[..colon];
            else if (text.Length > 2 && text[1] == ' ' && char.IsLetter(text[2])) _settings[(section, text[2..colon])] = text[(colon + 1)..].Trim();
        }
        _weights = TorchCheckpointReader.Open(weights, path);
    }

    private static string ReadText(Stream data)
    {
        using var reader = new StreamReader(data, Encoding.UTF8);
        return reader.ReadToEnd();
    }

    public string Text(string section, string key) => _settings.GetValueOrDefault((section, key)) ?? throw new InvalidDataException($"{Path}: no setting '{section}.{key}'.");

    public int Number(string section, string key) => int.Parse(Text(section, key), CultureInfo.InvariantCulture);

    public float[]? Tensor(string name) => _weights.Contains(name) ? _weights.ReadF32(name) : null;

    public void Dispose() => _weights.Dispose();
}
