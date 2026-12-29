namespace OpenTail.Stingray.Server;

/// <summary>Internal rendering of the LFM3-Omni GGUF's TTS chat template.</summary>
internal static class Lfm3SpeechPrompt
{
    internal const string Bos = "<|startoftext|>";
    internal const string AudioStart = "<|audio_start|>";
    internal const string MixedStart = "<|mixed_start|>";
    internal const string TextEnd = "<|text_end|>";
    internal const string ImEnd = "<|im_end|>";

    private static readonly IReadOnlyDictionary<string, string> Languages =
        new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["ar"] = "Arabic", ["da"] = "Danish", ["de"] = "German", ["el"] = "Greek",
            ["en"] = "American English", ["en-us"] = "American English", ["en-gb"] = "British English",
            ["fi"] = "Finnish", ["fr"] = "French", ["he"] = "Hebrew", ["it"] = "Italian",
            ["ja"] = "Japanese", ["ko"] = "Korean", ["nl"] = "Dutch", ["pl"] = "Polish",
            ["pt"] = "Portuguese", ["es"] = "Spanish", ["sv"] = "Swedish", ["tr"] = "Turkish",
            ["zh"] = "Chinese",
        };

    internal readonly record struct Controls(int Bos, int AudioStart, int MixedStart, int TextEnd, int ImEnd);

    /// <summary>Resolve the exact control tokens required by the native speech pipeline.</summary>
    internal static Controls Resolve(ITokenizer tokenizer)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        int Require(string token) =>
            tokenizer.SpecialTokens.TryGetValue(token, out int id) && id >= 0
                ? id : throw new NotSupportedException($"LFM3 speech requires the '{token}' token.");
        return new Controls(Require(Bos), Require(AudioStart), Require(MixedStart), Require(TextEnd), Require(ImEnd));
    }

    /// <summary>
    /// Match tokenizer.chat_template.tts. ISO codes are case insensitive, a language name can
    /// be supplied directly, and the template defaults to American English and a female voice.
    /// </summary>
    internal static string Render(string text, string? language = null, string? voice = null)
    {
        ArgumentNullException.ThrowIfNull(text);
        string code = string.IsNullOrEmpty(language) ? "en" : language.ToLowerInvariant();
        string lang = Languages.TryGetValue(code, out string? name) ? name : language!;
        string normalizedVoice = voice?.ToLowerInvariant() is "male" ? "male" : "female";
        return Bos + "<|im_start|>system\nPerform TTS in " + lang + " using a " + normalizedVoice +
            " voice.<|im_end|>\n<|im_start|>user\n" + text +
            "<|im_end|>\n<|im_start|>assistant\n<think></think>" + AudioStart;
    }
}
