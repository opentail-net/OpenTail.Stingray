namespace OpenTail.Stingray.Audio.Supertonic;

/// <summary>Text to the numbers of Supertonic 3's characters, tidied as the makers' own helper does it (<c>py/helper.py</c> of supertone-inc/supertonic).</summary>
internal sealed class SupertonicText(byte[] characterTable)
{
    /// <summary>The languages that the model was taught, and <c>na</c> for a text without one.</summary>
    public static readonly string[] Languages = ["en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl",
        "sv", "tr", "uk", "vi", "na"];

    private static readonly (string From, string To)[] s_signs = [("–", "-"), ("‑", "-"), ("‐", "-"), ("—", "-"), ("_", " "), ("“", "\""), ("”", "\""), ("‘", "'"), ("’", "'"), ("´", "'"), ("`", "'"),
        ("[", " "), ("]", " "), ("|", " "), ("/", " "), ("#", " "), ("→", " "), ("←", " "), ("©", ""), ("\\", ""), ("@", " at "), ("e.g.,", "for example, "), ("i.e.,", "that is, "),
        (" ,", ","), (" .", "."), (" !", "!"), (" ?", "?"), (" ;", ";"), (" :", ":"), (" '", "'")];
    private static readonly Regex s_quotes = new("\"{2,}|'{2,}", RegexOptions.Compiled), s_space = new(@"\s+", RegexOptions.Compiled), s_ended = new(@"[.!?;:,'"")\]}…。」』】〉》›»]$", RegexOptions.Compiled);

    private readonly int[] _ids = Read(characterTable);

    /// <summary>The text as the model should see it, without its language.</summary>
    public static string Tidy(string text)
    {
        var kept = new StringBuilder(text.Length);
        foreach (var rune in UnicodeDecomposition.Nfkd(text).EnumerateRunes())
            if (rune.Value is not ((>= 0x2600 and <= 0x27BF) or (>= 0x1F1E6 and <= 0x1F1FF) or (>= 0x1F300 and <= 0x1FAFF))) kept.Append(rune.ToString()); // pictures
        string result = kept.ToString();
        foreach (var (from, to) in s_signs) result = result.Replace(from, to, StringComparison.Ordinal);
        result = s_space.Replace(s_quotes.Replace(result, run => run.Value[..1]), " ").Trim();
        return result.Length == 0 || s_ended.IsMatch(result) ? result : result + ".";
    }

    /// <summary>The characters of a tidy text between the marks of its language. Characters that the model has never seen are left out.</summary>
    public int[] Encode(string tidy, string language) => [.. $"<{language}>{tidy}</{language}>".Select(c => _ids[c]).Where(id => id >= 0)];

    /// <summary>The language of a request, such as <c>pt</c> for <c>pt-BR</c>.</summary>
    public static string Language(string? asked)
    {
        if (string.IsNullOrWhiteSpace(asked)) return "en";
        string code = asked.Trim().ToLowerInvariant().Split('-', '_')[0];
        return Languages.Contains(code) ? code : throw new ArgumentException($"Supertonic does not speak '{asked}'. Its languages: {string.Join(", ", Languages)} (na: none of them).");
    }

    private static int[] Read(byte[] json)
    {
        var ids = new int[char.MaxValue + 1];
        var reader = new Utf8JsonReader(json);
        int count = 0;
        while (reader.Read())
            if (reader.TokenType == JsonTokenType.Number && count < ids.Length) ids[count++] = reader.GetInt32();
        return count == ids.Length && ids.Max() < SupertonicTextEncoder.Letters ? ids : throw new InvalidDataException("Supertonic: the file's table of characters cannot be read.");
    }
}
