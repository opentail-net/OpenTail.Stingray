using System.Globalization;
using System.IO.Compression;
using System.Text;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Unicode's compatibility decomposition (NFKD): "é" becomes "e" and an accent, a Korean syllable its letters, "ﬁ" two letters. Several voices were
/// trained on text in this form. <see cref="string.Normalize()"/> cannot be used for it: this project runs with <c>InvariantGlobalization</c>, where
/// it returns the text unchanged (checked on .NET 10.0, 2027-01-01). The table is that of Unicode 16.0.
/// </summary>
public static class UnicodeDecomposition
{
    private const int HangulFirst = 0xAC00, HangulCount = 11172, VowelCount = 21, FinalCount = 28;

    private static readonly Lazy<(Dictionary<int, int[]> Parts, Dictionary<int, byte> Order)> s_table = new(Load);

    /// <summary>The text in NFKD form.</summary>
    public static string Nfkd(string text)
    {
        if (Ascii.IsValid(text)) return text;
        var (parts, order) = s_table.Value;
        var runes = new List<int>(text.Length * 2);
        foreach (var rune in text.EnumerateRunes())
        {
            int c = rune.Value, syllable = c - HangulFirst;
            if ((uint)syllable < HangulCount)
            {
                runes.Add(0x1100 + syllable / (VowelCount * FinalCount));
                runes.Add(0x1161 + syllable % (VowelCount * FinalCount) / FinalCount);
                if (syllable % FinalCount > 0) runes.Add(0x11A7 + syllable % FinalCount);
            }
            else if (parts.TryGetValue(c, out var made)) runes.AddRange(made);
            else runes.Add(c);
        }

        // Marks that follow one letter stand in the order of their class; marks of one class keep theirs.
        for (int i = 1; i < runes.Count; i++)
        {
            int mark = runes[i], rank = order.GetValueOrDefault(mark), at = i;
            if (rank == 0) continue;
            while (at > 0 && order.GetValueOrDefault(runes[at - 1]) > rank) { runes[at] = runes[at - 1]; at--; }
            runes[at] = mark;
        }

        var result = new StringBuilder(runes.Count);
        foreach (int c in runes) result.Append(new Rune(c).ToString());
        return result.ToString();
    }

    // One line for each character: "E9 65 301" (what it is made of) or "301=230" (the class of a mark).
    private static (Dictionary<int, int[]>, Dictionary<int, byte>) Load()
    {
        var parts = new Dictionary<int, int[]>();
        var order = new Dictionary<int, byte>();
        using var packed = typeof(UnicodeDecomposition).Assembly.GetManifestResourceStream("OpenTail.Stingray.Audio.Primitives.unicode-nfkd.txt.gz")
            ?? throw new InvalidOperationException("The Unicode table is missing from the program.");
        using var reader = new StreamReader(new GZipStream(packed, CompressionMode.Decompress));
        while (reader.ReadLine() is { } line)
        {
            int mark = line.IndexOf('=');
            if (mark > 0) { order[Hex(line[..mark])] = byte.Parse(line.AsSpan(mark + 1), CultureInfo.InvariantCulture); continue; }
            var codes = line.Split(' ');
            parts[Hex(codes[0])] = [.. codes.Skip(1).Select(Hex)];
        }
        return (parts, order);

        static int Hex(string s) => int.Parse(s, NumberStyles.HexNumber, CultureInfo.InvariantCulture);
    }
}
