namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// American English in the phonemes that eSpeak NG writes, for voices trained on them: from <see cref="CmuDictG2P"/>, with eSpeak's long vowels, its flapped t, its two-letter "tʃ" and "dʒ", and
/// the short words that it leaves unstressed. An approximation: eSpeak itself is not called.
/// </summary>
internal static partial class EspeakEnglish
{
    [GeneratedRegex("(?<=[aɛɪiʊuʌɔɑəɚæɜoeː]ɹ?)t(?=[əɚɪiɐ])")] private static partial Regex FlappedT();
    [GeneratedRegex("(?<=[ˈˌ])i|i(?=.)")] private static partial Regex LongI();
    [GeneratedRegex("ɔ(?![ɪː])")] private static partial Regex LongO();
    [GeneratedRegex(@"\s+")] private static partial Regex Spaces();

    private static readonly Dictionary<string, string> s_unstressed = new(StringComparer.OrdinalIgnoreCase)
    {
        ["a"] = "ɐ", ["an"] = "ɐn", ["the"] = "ðə", ["to"] = "tə", ["of"] = "ʌv", ["and"] = "ænd", ["in"] = "ɪn", ["is"] = "ɪz", ["it"] = "ɪt", ["that"] = "ðæt", ["was"] = "wʌz",
        ["for"] = "fɔːɹ", ["you"] = "juː", ["with"] = "wɪð", ["at"] = "æt", ["by"] = "baɪ", ["be"] = "biː", ["are"] = "ɑːɹ", ["i"] = "aɪ", ["we"] = "wiː", ["he"] = "hiː", ["she"] = "ʃiː",
        ["they"] = "ðeɪ", ["have"] = "hæv", ["from"] = "fɹʌm", ["or"] = "ɔːɹ", ["as"] = "æz", ["on"] = "ɔn", ["your"] = "jʊɹ", ["can"] = "kæn", ["my"] = "maɪ", ["has"] = "hɐz", ["had"] = "hæd",
        ["will"] = "wɪl", ["would"] = "wʊd", ["but"] = "bʌt", ["if"] = "ɪf", ["his"] = "hɪz", ["her"] = "hɜː", ["their"] = "ðɛɹ", ["were"] = "wɜː", ["me"] = "miː", ["i'm"] = "aɪm", ["it's"] = "ɪts",
    };

    /// <summary>The phonemes of a text. Words and punctuation marks stand apart, one space between them.</summary>
    public static string Phonemes(string text)
    {
        var said = new StringBuilder();
        foreach (string word in CmuDictG2P.Words(text))
        {
            if (string.IsNullOrWhiteSpace(word)) said.Append(' ');
            else if (word.Length == 1 && !char.IsLetterOrDigit(word[0])) said.Append(' ').Append(word).Append(' ');
            else if (s_unstressed.TryGetValue(word, out string? known)) said.Append(known);
            else said.Append(CmuDictG2P.TryPronounce(word, out string ipa) ? FromKokoro(ipa) : word.ToLowerInvariant());
        }
        return Spaces().Replace(said.ToString(), " ").Trim();
    }

    /// <summary>One word, from the phonemes of <see cref="CmuDictG2P"/> to eSpeak's.</summary>
    internal static string FromKokoro(string ipa)
    {
        ipa = ipa.Replace("ʧ", "tʃ").Replace("ʤ", "dʒ").Replace("ɜɹ", "ɜː").Replace("ɑ", "ɑː").Replace("u", "uː");
        return FlappedT().Replace(LongI().Replace(LongO().Replace(ipa, "ɔː"), "iː"), "ɾ");
    }
}
