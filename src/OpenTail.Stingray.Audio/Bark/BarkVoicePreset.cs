using System.Buffers.Binary;
using System.Globalization;
using System.IO.Compression;
using System.Text;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>
/// A Bark speaker preset ("voice history prompt"): the suno assets <c>prompts/*.npz</c> (for example <c>v2/en_speaker_6.npz</c>),
/// three arrays of token ids: <c>semantic_prompt</c> [n], <c>coarse_prompt</c> [2, n] and <c>fine_prompt</c> [8, n]. Every Bark
/// stage takes the preset as history, as the Hugging Face <c>BarkModel</c> does with <c>history_prompt</c>.
/// <para>
/// The reader parses the NumPy <c>.npy</c> members of the zip directly (int64 or int32, little endian, C order), so it needs no
/// reflection and no NumPy. Range rules follow suno's own asserts: semantic ids 0..9999, codec codes 0..1023, two coarse rows,
/// eight fine rows.
/// </para>
/// </summary>
public sealed class BarkVoicePreset
{
    /// <summary>Environment variable with the folder of presets. <c>name</c> and <c>v2/name</c> resolve to <c>name.npz</c> under it. Without it the checkpoint's own <c>speaker_embeddings</c> folder is used.</summary>
    public const string PresetsFolderVariable = "STINGRAY_TTS_BARK_VOICES";

    private const int SemanticMax = 9999;   // semantic ids are 0..9999 (suno: SEMANTIC_VOCAB_SIZE - 1)
    private const int CodeMax = 1023;       // codec codes are 0..1023 (suno: CODEBOOK_SIZE - 1)
    private const int CoarseRows = 2;       // N_COARSE_CODEBOOKS
    private const int FineRows = 8;         // N_FINE_CODEBOOKS
    private const long MaxMemberBytes = 64L * 1024 * 1024;

    /// <summary>The semantic history, <c>semantic_prompt</c>, one id per token.</summary>
    public int[] Semantic { get; }

    /// <summary>The coarse history, <c>coarse_prompt</c>: two codebook rows, each of the same length.</summary>
    public int[][] Coarse { get; }

    /// <summary>The fine history, <c>fine_prompt</c>: eight codebook rows, each of the same length.</summary>
    public int[][] Fine { get; }

    private BarkVoicePreset(int[] semantic, int[][] coarse, int[][] fine)
    {
        Semantic = semantic;
        Coarse = coarse;
        Fine = fine;
    }

    /// <summary>The voice of something Bark has just said, so the next piece of a longer text sounds like the same speaker (suno's <c>output_full</c>). Null when nothing was said.</summary>
    internal static BarkVoicePreset? FromSpeech(int[] semantic, int[][] fine)
    {
        int[] said = [.. semantic.Where(t => t <= SemanticMax)]; // without the token that ends it
        return said.Length == 0 || fine[0].Length == 0 ? null : new BarkVoicePreset(said, fine[..CoarseRows], fine);
    }

    /// <summary>
    /// Reads a preset from an .npz file. Throws <see cref="InvalidDataException"/> for a file that is not a preset (missing member,
    /// not an .npy array, an unsupported dtype or order) and <see cref="ArgumentException"/> for values or shapes outside the rules.
    /// </summary>
    public static BarkVoicePreset Load(string npzPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(npzPath);
        using ZipArchive zip = ZipFile.OpenRead(npzPath);
        return Read(npzPath, (name, max) => ReadMember(zip, name, npzPath, 0, max));
    }

    /// <summary>The same from the three files that Hugging Face's suno/bark-small keeps for a speaker: <c>v2/en_speaker_6_semantic_prompt.npy</c>, <c>_coarse_prompt</c> and <c>_fine_prompt</c>.</summary>
    private static BarkVoicePreset LoadFiles(string speaker) => Read(speaker, (name, max) => ParseNpy(File.ReadAllBytes($"{speaker}_{name}.npy"), name, 0, max));

    private static BarkVoicePreset Read(string npzPath, Func<string, int, (int[] Shape, int[] Values)> member)
    {
        var (semanticShape, semantic) = member("semantic_prompt", SemanticMax);
        if (semanticShape.Length != 1 || semantic.Length == 0)
            throw new ArgumentException($"Bark preset '{npzPath}': semantic_prompt must be a non-empty 1-D array (shape {FormatShape(semanticShape)}).");

        var (coarseShape, coarse) = member("coarse_prompt", CodeMax);
        if (coarseShape.Length != 2 || coarseShape[0] != CoarseRows)
            throw new ArgumentException($"Bark preset '{npzPath}': coarse_prompt must be [2, n] (shape {FormatShape(coarseShape)}).");

        var (fineShape, fine) = member("fine_prompt", CodeMax);
        if (fineShape.Length != 2 || fineShape[0] != FineRows)
            throw new ArgumentException($"Bark preset '{npzPath}': fine_prompt must be [8, n] (shape {FormatShape(fineShape)}).");

        return new BarkVoicePreset(semantic, Rows(coarse, CoarseRows, coarseShape[1]), Rows(fine, FineRows, fineShape[1]));
    }

    /// <summary>
    /// The preset for a request's voice, or null for the unprompted voice. The name (with an optional folder, such as
    /// <c>v2/en_speaker_6</c>, and an optional <c>.npz</c>) is looked up in <paramref name="presetsFolder"/>, as
    /// <c>name.npz</c> or as the three files of Hugging Face's checkpoint. Voices come from HTTP requests, so a file path is never opened as given: only files
    /// inside that folder can be read (rooted names, <c>..</c> segments and anything resolving outside it are refused). A name that is not found gives null: every request carries a voice, and the default
    /// one (<c>af_heart</c>) is a Kokoro name, not a Bark preset.
    /// </summary>
    internal static BarkVoicePreset? Resolve(string? voice, string? presetsFolder)
    {
        if (string.IsNullOrWhiteSpace(voice)) return null;
        string value = voice.Trim();
        bool npz = value.EndsWith(".npz", StringComparison.OrdinalIgnoreCase);
        string name = npz ? value[..^4] : value;
        if (name.Length == 0 || Path.IsPathRooted(name) || name.Contains(':') || name.Split('/', '\\').Contains(".."))
            throw new ArgumentException($"Bark voice '{voice}' is not a preset name (no rooted path, drive or '..' segments).");
        if (string.IsNullOrWhiteSpace(presetsFolder)) return null;
        string root = Path.GetFullPath(presetsFolder);
        string candidate = Path.GetFullPath(Path.Combine(root, name + ".npz"));
        string rootWithSep = root.EndsWith(Path.DirectorySeparatorChar) ? root : root + Path.DirectorySeparatorChar;
        if (!candidate.StartsWith(rootWithSep, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException($"Bark voice '{voice}' resolves outside the presets folder.");
        if (File.Exists(candidate)) return Load(candidate);
        string speaker = candidate[..^4];
        return File.Exists(speaker + SemanticFile) ? LoadFiles(speaker) : null;
    }

    private const string SemanticFile = "_semantic_prompt.npy";

    /// <summary>The speaker of a request that names none: of the ten English ones the one with the cleanest pauses, 62 dB below the speech (2026-12-26).</summary>
    public const string DefaultSpeaker = "v2/en_speaker_0";

    /// <summary>
    /// The speaker for a request. <paramref name="voice"/> is a preset's name, with or without <c>v2/</c>. Nothing, or the request's default <c>af_heart</c> (a Kokoro name), is
    /// <see cref="DefaultSpeaker"/> when it is installed, and <c>random</c> is no preset at all: the model then makes up a speaker, often a noisy one. A name that is not
    /// installed is refused with those that are.
    /// </summary>
    internal static BarkVoicePreset? Choose(string? voice, string? presetsFolder)
    {
        if (voice is "random") return null;
        if (string.IsNullOrWhiteSpace(voice) || voice is "af_heart") return Resolve(DefaultSpeaker, presetsFolder);
        return Resolve(voice, presetsFolder) ?? Resolve($"v2/{voice.Trim()}", presetsFolder) ?? throw new ArgumentException(Installed(presetsFolder) is { Length: > 0 } names
            ? $"Bark has no speaker '{voice}'. Installed: {string.Join(", ", names)}; or 'random' for a voice that the model makes up."
            : $"Bark has no speaker '{voice}': none are installed. Put the speaker_embeddings folder of huggingface.co/suno/bark-small beside the checkpoint.");
    }

    private static string[] Installed(string? folder) => !Directory.Exists(folder) ? [] :
    [
        .. Directory.EnumerateFiles(folder, "*", SearchOption.AllDirectories)
            .Select(file => file.EndsWith(SemanticFile, StringComparison.OrdinalIgnoreCase) ? file[..^SemanticFile.Length] : file.EndsWith(".npz", StringComparison.OrdinalIgnoreCase) ? file[..^4] : null)
            .Where(name => name is not null).Select(name => Path.GetRelativePath(folder, name!).Replace('\\', '/')).Distinct().Order(StringComparer.Ordinal),
    ];

    private static (int[] Shape, int[] Values) ReadMember(ZipArchive zip, string name, string path, int min, int max)
    {
        ZipArchiveEntry? entry = zip.GetEntry(name + ".npy");
        if (entry is null)
            throw new InvalidDataException($"Bark preset '{path}' has no '{name}.npy' member (a preset holds semantic_prompt, coarse_prompt and fine_prompt).");
        if (entry.Length > MaxMemberBytes)
            throw new InvalidDataException($"Bark preset '{path}': '{name}.npy' is {entry.Length} bytes, over the {MaxMemberBytes}-byte limit.");
        using Stream stream = entry.Open();
        using var buffer = new MemoryStream((int)entry.Length);
        stream.CopyTo(buffer);
        return ParseNpy(buffer.ToArray(), name, min, max);
    }

    /// <summary>Parses one .npy array of int64 or int32 (little endian, C order). Every value must lie in <paramref name="min"/>..<paramref name="max"/>.</summary>
    internal static (int[] Shape, int[] Values) ParseNpy(ReadOnlySpan<byte> npy, string name, int min, int max)
    {
        ReadOnlySpan<byte> magic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];
        if (npy.Length < 12 || !npy[..6].SequenceEqual(magic))
            throw new InvalidDataException($"'{name}.npy' is not a NumPy array (bad magic).");

        int headerStart, headerLength;
        switch (npy[6])
        {
            case 1:
                headerLength = BinaryPrimitives.ReadUInt16LittleEndian(npy.Slice(8));
                headerStart = 10;
                break;
            case 2:
            case 3:
                uint length = BinaryPrimitives.ReadUInt32LittleEndian(npy.Slice(8));
                if (length > npy.Length) throw new InvalidDataException($"'{name}.npy': header length {length} runs past the member.");
                headerLength = (int)length;
                headerStart = 12;
                break;
            default:
                throw new InvalidDataException($"'{name}.npy': unsupported .npy version {npy[6]}.{npy[7]}.");
        }
        if ((long)headerStart + headerLength > npy.Length)
            throw new InvalidDataException($"'{name}.npy': header runs past the member.");
        string header = Encoding.Latin1.GetString(npy.Slice(headerStart, headerLength));
        int dataStart = headerStart + headerLength;

        string descr = HeaderField(header, "'descr': '", "'", name);
        int elementSize = descr switch
        {
            "<i8" => 8,
            "<i4" => 4,
            _ => throw new InvalidDataException($"'{name}.npy': dtype '{descr}' is not int64 ('<i8') or int32 ('<i4')."),
        };
        // suno's coarse_prompt is stored Fortran-ordered (column major); np.load returns the logical array, so reorder to C order.
        bool fortran = HeaderField(header, "'fortran_order': ", ",", name) switch
        {
            "True" => true,
            "False" => false,
            var other => throw new InvalidDataException($"'{name}.npy': fortran_order '{other}' is not True or False."),
        };

        int[] shape = ParseShape(HeaderField(header, "'shape': (", ")", name), name);
        long count = 1;
        foreach (int d in shape) count *= d;
        if (shape.Length == 0 || count * elementSize > npy.Length - dataStart)
            throw new InvalidDataException($"'{name}.npy': shape {FormatShape(shape)} does not match the member's data.");

        var values = new int[count];
        ReadOnlySpan<byte> data = npy.Slice(dataStart, (int)count * elementSize);
        for (int i = 0; i < values.Length; i++)
        {
            long v = elementSize == 8
                ? BinaryPrimitives.ReadInt64LittleEndian(data.Slice(i * 8))
                : BinaryPrimitives.ReadInt32LittleEndian(data.Slice(i * 4));
            if (v < min || v > max)
                throw new ArgumentException($"Bark preset '{name}': value {v} at index {i} is outside {min}..{max}.");
            values[i] = (int)v;
        }
        return (shape, fortran ? ToCOrder(values, shape) : values);
    }

    /// <summary>Column-major (Fortran) data to row-major (C) order: element at C index i is read from its Fortran offset.</summary>
    private static int[] ToCOrder(int[] fortran, int[] shape)
    {
        var fstride = new long[shape.Length];
        long acc = 1;
        for (int k = 0; k < shape.Length; k++)
        {
            fstride[k] = acc;
            acc *= shape[k];
        }
        var result = new int[fortran.Length];
        for (int i = 0; i < result.Length; i++)
        {
            long rem = i;
            long offset = 0;
            for (int k = shape.Length - 1; k >= 0; k--)
            {
                offset += rem % shape[k] * fstride[k];
                rem /= shape[k];
            }
            result[i] = fortran[offset];
        }
        return result;
    }

    private static string HeaderField(string header, string key, string end, string name)
    {
        int start = header.IndexOf(key, StringComparison.Ordinal);
        if (start < 0) throw new InvalidDataException($"'{name}.npy': header has no {key.Trim()} field.");
        start += key.Length;
        int stop = header.IndexOf(end, start, StringComparison.Ordinal);
        if (stop < 0) throw new InvalidDataException($"'{name}.npy': header field {key.Trim()} is not terminated.");
        return header[start..stop].Trim();
    }

    private static int[] ParseShape(string text, string name)
    {
        var parts = text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var shape = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!int.TryParse(parts[i], NumberStyles.None, CultureInfo.InvariantCulture, out shape[i]) || shape[i] < 0)
                throw new InvalidDataException($"'{name}.npy': shape entry '{parts[i]}' is not a size.");
        }
        return shape;
    }

    private static int[][] Rows(int[] flat, int rows, int columns)
    {
        var result = new int[rows][];
        for (int r = 0; r < rows; r++) result[r] = flat.AsSpan(r * columns, columns).ToArray();
        return result;
    }

    private static string FormatShape(int[] shape) => "(" + string.Join(", ", shape) + ")";
}
