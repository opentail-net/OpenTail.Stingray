using System.Globalization;
using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Audio.Xtts;

namespace OpenTail.Stingray.Audio.Chatterbox;

/// <summary>
/// Text to tokens for the original Chatterbox (<c>MTLTokenizer</c> and <c>punc_norm</c>): tidy punctuation, small letters, letters apart from their
/// accents, a language mark in front, then the same kind of word pieces as XTTS. Chinese characters are spelled in Cangjie codes.
/// </summary>
/// <remarks>
/// The maker prepares four languages with other packages when they are installed, and goes on without them when not: words apart (Chinese), kanji to
/// hiragana (Japanese), vowel signs (Hebrew), stress marks (Russian). None of them is here. Japanese with kanji is refused, because the model
/// has no letters for kanji and would leave the words out.
/// </remarks>
public sealed class ChatterboxLetters
{
    /// <summary>The maker's list for the multilingual models.</summary>
    public static readonly IReadOnlyList<string> Languages =
        ["ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh"];

    private readonly XttsBpeTokenizer _pieces;
    private readonly string? _cangjiePath;
    private Dictionary<string, string>? _cangjie;

    /// <param name="tokenizerPath"><c>grapheme_mtl_merged_expanded_v1.json</c>.</param>
    /// <param name="cangjiePath"><c>Cangjie5_TC.json</c>, needed for Chinese only.</param>
    public ChatterboxLetters(string tokenizerPath, string? cangjiePath = null)
    {
        _pieces = new XttsBpeTokenizer(tokenizerPath);
        _cangjiePath = cangjiePath;
    }

    /// <summary>The language's two letters, for "de-DE", "de" or null (English).</summary>
    /// <exception cref="ArgumentException">The model does not speak it.</exception>
    public static string Language(string? language)
    {
        if (string.IsNullOrWhiteSpace(language)) return "en";
        string code = language.Trim().Split('-', '_')[0].ToLowerInvariant();
        return Languages.Contains(code) ? code
            : throw new ArgumentException($"Chatterbox does not speak '{language}'. It speaks: {string.Join(", ", Languages)}.");
    }

    public List<int> Encode(string text, string language)
    {
        string letters = UnicodeDecomposition.Nfkd(Small(Tidy(text)));
        if (language == "zh") letters = Cangjie(letters);
        if (language == "ja" && letters.Any(c => c is >= '\u4E00' and <= '\u9FFF'))
            throw new ArgumentException("Chatterbox reads Japanese in hiragana and katakana only: write the kanji in kana.");
        return _pieces.Encode($"[{language}]{letters.Trim()}".Replace(" ", "[SPACE]", StringComparison.Ordinal));
    }

    /// <summary>The maker's <c>punc_norm</c>: single spaces, plain punctuation, a full stop at the end. Its capital at the start is left out, because all letters are made small next.</summary>
    internal static string Tidy(string text)
    {
        text = string.Join(' ', text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        if (text.Length == 0) return text;
        foreach (var (from, to) in ((string, string)[])[("...", ", "), ("…", ", "), (":", ","), (" - ", ", "), (";", ", "), ("—", "-"), ("–", "-"), (" ,", ","), ("“", "\""), ("”", "\""), ("‘", "'"), ("’", "'")])
            text = text.Replace(from, to, StringComparison.Ordinal);
        text = text.TrimEnd(' ');
        return text.Length > 0 && ".!?-,、，。？！".Contains(text[^1]) ? text : text + ".";
    }

    /// <summary>Small letters as Python makes them: also for the Turkish capital with a dot, and the Greek s at the end of a word.</summary>
    internal static string Small(string text)
    {
        var small = new StringBuilder(text.Length);
        for (int i = 0; i < text.Length; i++)
        {
            if (text[i] == 'İ') small.Append("i\u0307");
            else if (text[i] == 'Σ') small.Append(i > 0 && char.IsLetter(text[i - 1]) && (i + 1 == text.Length || !char.IsLetter(text[i + 1])) ? 'ς' : 'σ');
            else small.Append(char.ToLowerInvariant(text[i]));
        }
        return small.ToString();
    }

    private string Cangjie(string text)
    {
        _cangjie ??= ReadCangjie(_cangjiePath ?? throw new FileNotFoundException("Chatterbox needs Cangjie5_TC.json beside the model for Chinese."));
        var spelled = new StringBuilder();
        foreach (var rune in text.EnumerateRunes())
        {
            string glyph = rune.ToString();
            if (Rune.GetUnicodeCategory(rune) != UnicodeCategory.OtherLetter || !_cangjie.TryGetValue(glyph, out string? code)) { spelled.Append(glyph); continue; }
            foreach (char c in code) spelled.Append("[cj_").Append(c).Append(']');
            spelled.Append("[cj_.]");
        }
        return spelled.ToString();
    }

    /// <summary>Each character's code. Characters that share one are numbered from the second on, as the maker does.</summary>
    private static Dictionary<string, string> ReadCangjie(string path)
    {
        using var file = JsonDocument.Parse(File.ReadAllBytes(path));
        var order = new List<(string Glyph, string Code)>();
        foreach (var line in file.RootElement.EnumerateArray())
        {
            string[] parts = line.GetString()!.Split('\t');
            order.Add((parts[0], parts[1]));
        }
        var last = new Dictionary<string, string>(StringComparer.Ordinal); // a character listed twice keeps its last code
        foreach (var (glyph, code) in order) last[glyph] = code;
        var among = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (var (glyph, code) in order) (among.TryGetValue(code, out var list) ? list : among[code] = []).Add(glyph);
        return last.ToDictionary(e => e.Key, e => among[e.Value].IndexOf(e.Key) is var n and > 0 ? e.Value + n.ToString(CultureInfo.InvariantCulture) : e.Value, StringComparer.Ordinal);
    }
}
