using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.AceMusicFlash;

/// <summary>
/// ACE-Music's words: what the language model reads and writes, and what the sound model's two readers get.
/// Reference: ComfyUI comfy/text_encoders/ace_music_flash.py.
/// </summary>
internal sealed partial class AceMusicWords
{
    /// <summary>The first music word, and how many there are: one for every 25th of a second.</summary>
    public const int MusicStart = 248077, Codes = 32768;

    /// <summary>The words that a score is made of: all text.</summary>
    public const int TextWords = 248044;

    /// <summary>The word that closes the plan.</summary>
    public const int PlanEnd = 248069;

    /// <summary>The words that end any text.</summary>
    public static readonly int[] Ends = [248044, 248046];

    public const int FramesPerSecond = 25;

    public const string ScoreStart = "\n<abc>\n", ScoreEnd = "</abc>";

    private const string Task = "Generate audio semantic tokens based on the given conditions:";

    private readonly GgufTokenizer _writer, _reader;

    /// <param name="model">The packed file, which carries both tokenizers.</param>
    public AceMusicWords(GgufModel model) => (_writer, _reader) = (Tokenizer(model, "lm/tokenizer.json"), Tokenizer(model, "dit/tokenizer/tokenizer.json"));

    private static GgufTokenizer Tokenizer(GgufModel model, string name)
    {
        var read = HuggingFaceTokenizerSource.FromJson(AudioCppEmbeddedFiles.Get(model, name));
        return read.Source is { } source ? GgufTokenizer.FromSource(source)
            : throw new InvalidDataException($"ACE-Music: {name} cannot be read: {(read.Rejections is [var first, ..] ? first.Detail : "no reason given")}");
    }

    /// <summary>For the language model.</summary>
    public int[] Encode(string text) => [.. _writer.Encode(text.Normalize(NormalizationForm.FormC))];

    /// <summary>For the sound model's readers.</summary>
    public int[] EncodeForSound(string text) => [.. _reader.Encode(text.Normalize(NormalizationForm.FormC))];

    public string Decode(IEnumerable<int> words) => _writer.Decode(words);

    /// <summary>What the language model reads first. The plan, the score and the music follow it.</summary>
    public static string Chat(string style, string lyrics, bool withScore)
    {
        string sung = lyrics.ReplaceLineEndings("\n");
        if (sung.EndsWith('\n')) sung = sung[..^1];   // it ends the last line, and does not begin another
        sung = string.Join('\n', sung.Split('\n').Select(line => line.Trim()));
        if (string.IsNullOrWhiteSpace(Marks().Replace(sung, ""))) sung = "[Instrumental]";
        string user = $"# Caption\n{style.Trim()}\n\n# Lyric\n{sung}\n";
        if (user.Length > MostUserText) user = user[..MostUserText];
        return $"<|im_start|>system\n# Instruction\n{Task}<|im_end|>\n<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {(withScore ? "true" : "false")}<|im_end|>\n<|im_start|>assistant\n";
    }

    private const int MostUserText = 4096;

    /// <summary>Marks such as [chorus].</summary>
    [GeneratedRegex(@"\[[^\]]*\]")]
    private static partial Regex Marks();

    /// <summary>The plan's line for the length of the song.</summary>
    public static string DurationLine(float seconds) => "duration: " + seconds.ToString("G7", CultureInfo.InvariantCulture);

    /// <summary>
    /// A plan's text up to the place of its length, followed by the length that was asked for; the model writes on from there.
    /// Null if the plan already says so.
    /// </summary>
    public static string? UpToDuration(string plan, float seconds)
    {
        string line = DurationLine(seconds);
        var stated = Duration().Match(plan);
        if (stated.Success && stated.Value == line) return null;
        var place = stated.Success ? stated : AfterDuration().Match(plan);
        return (place.Success ? plan[..place.Index] : plan) + line + "\n";
    }

    [GeneratedRegex("^duration:.*$", RegexOptions.Multiline)]
    private static partial Regex Duration();

    [GeneratedRegex("^(keyscale|language|timesignature):|</think>", RegexOptions.Multiline)]
    private static partial Regex AfterDuration();

    /// <summary>The entries of a finished plan, or null if it is not finished or holds none. It is YAML of a simple kind: a name, a colon and a text, which may go on in indented lines.</summary>
    public static Dictionary<string, string>? Entries(string plan)
    {
        const string start = "<think>", end = "</think>";
        if (!plan.EndsWith(end, StringComparison.Ordinal)) return null;
        plan = plan[..^end.Length];
        if (plan.StartsWith(start, StringComparison.Ordinal)) plan = plan[start.Length..];

        var entries = new Dictionary<string, string>();
        string? name = null;
        foreach (string line in plan.Split('\n'))
        {
            string text = line.Trim();
            if (Entry().Match(line) is { Success: true } entry)
            {
                name = entry.Groups[1].Value;
                text = entry.Groups[2].Value.Trim();
                entries[name] = text is "|" or "|-" or ">" or ">-" ? "" : text;
            }
            else if (name is not null && text.Length > 0)
            {
                entries[name] = $"{entries[name]} {text}".TrimStart();
            }
        }
        foreach (string key in entries.Keys.ToArray()) entries[key] = Unquoted(entries[key]);
        return entries.Count > 0 ? entries : null;
    }

    [GeneratedRegex(@"^([A-Za-z_][\w ]*):(?: +(.*))?$")]
    private static partial Regex Entry();

    private static string Unquoted(string text) => text switch
    {
        ['\'', .. var inside, '\''] => inside.Replace("''", "'", StringComparison.Ordinal),
        ['"', .. var inside, '"'] => inside.Replace("\\\"", "\"", StringComparison.Ordinal).Replace("\\n", "\n", StringComparison.Ordinal).Replace("\\\\", "\\", StringComparison.Ordinal),
        "null" or "~" => "",
        _ => text,
    };

    /// <summary>A score without its closing mark; one that was cut off ends with its last whole bar, or is empty.</summary>
    public static string WholeBars(string score)
    {
        int end = score.IndexOf(ScoreEnd, StringComparison.Ordinal);
        if (end >= 0) return score[..end];
        var key = ScoreKey().Match(score);   // the last line before the notes
        int bar = score.LastIndexOf('|');
        return key.Success && bar >= key.Index + key.Length ? score[..(bar + 1)] + "\n" : "";
    }

    [GeneratedRegex("^K:[^\\n]*\\n", RegexOptions.Multiline)]
    private static partial Regex ScoreKey();

    /// <summary>The song's description for the sound model.</summary>
    public static string Description(IReadOnlyDictionary<string, string> plan, string style, float seconds)
    {
        string Or(string name, string otherwise) => plan.GetValueOrDefault(name) is { Length: > 0 } value ? value : otherwise;
        string caption = Or("caption", style);
        if (caption.Trim().ToLowerInvariant() is "" or "n/a" or "none" or "null") caption = style;
        string meter = Or("timesignature", "N/A").Replace("time signature", "", StringComparison.Ordinal).Trim();
        return $"# Instruction\n{Task}\n\n# Caption\n{caption}\n\n# Metas\n- bpm: {Or("bpm", "N/A")}\n- timesignature: {meter}\n- keyscale: {Or("keyscale", "N/A")}\n"
            + $"- duration: {(int)MathF.Ceiling(seconds)} seconds\n<|endoftext|>\n";
    }

    /// <summary>The lyrics for the sound model, with the language that the plan names.</summary>
    public static string Lyrics(IReadOnlyDictionary<string, string> plan, string lyrics)
    {
        string language = "zxx";   // the code for "nothing is spoken"
        if (!string.IsNullOrWhiteSpace(Marks().Replace(lyrics, " ")))
        {
            language = plan.GetValueOrDefault("language", "").Split(',')[0].Trim();
            if (language.ToLowerInvariant() is "" or "unknown" or "und" or "zxx" or "none" or "null" or "n/a") language = "en";
        }
        return $"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n";
    }
}
