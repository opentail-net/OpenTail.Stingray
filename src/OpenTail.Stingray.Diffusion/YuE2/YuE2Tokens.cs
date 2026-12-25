using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Songs;

namespace OpenTail.Stingray.Diffusion.YuE2;

/// <summary>
/// YuE2's words: text, marks around the score and the music, and one word per 25th of a second of music.
/// Reference: ComfyUI comfy/text_encoders/yue2.py (adapted from M-A-P's YuE2, Apache-2.0).
/// </summary>
public sealed class YuE2Tokens
{
    public const int Start = 151643, ScoreStart = 151847, ScoreEnd = 151848, MusicStart = 151851, MusicEnd = 151852;

    /// <summary>The first music word, and how many there are.</summary>
    public const int FirstCode = 151853, Codes = 32768;

    /// <summary>The words that a score is made of: all text.</summary>
    public const int TextWords = Start;

    /// <summary>Everything the model can look back on: the prompt, the score, the music's words and its sound.</summary>
    public const int Context = 24576;

    public const int FramesPerSecond = 25;

    private const string TokenizerName = "text_encoders.yue2_tokenizer_json";

    private readonly GgufTokenizer _text;

    private YuE2Tokens(GgufTokenizer text) => _text = text;

    /// <summary>The tokenizer that YuE2's file carries.</summary>
    public static YuE2Tokens Read(SafetensorsLoader file)
    {
        var read = HuggingFaceTokenizerSource.FromJson(file.ReadRaw(TokenizerName, out _));
        return read.Source is { } source ? new(GgufTokenizer.FromSource(source))
            : throw new InvalidDataException($"YuE2: the file's tokenizer cannot be read: {(read.Rejections is [var first, ..] ? first.Detail : "no reason given")}");
    }

    public int[] Encode(string text) => [.. _text.Encode(text.Normalize(NormalizationForm.FormC))];

    public string Decode(IEnumerable<int> words) => _text.Decode(words);

    /// <summary>What the model reads before it writes: the task, the style in a few words and the lyrics.</summary>
    public int[] Prompt(string style, string lyrics, SongScore score) => [Start, .. Encode(Render(style, lyrics, score)), ScoreStart];

    internal static string Render(string style, string lyrics, SongScore score)
    {
        string task = score switch
        {
            SongScore.None => "Generate music with codec tokens from the given conditions.",
            SongScore.Melody => "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.",
            _ => "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.",
        };
        return $"{task}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n";
    }

    /// <summary>The stretches of music that the sound model makes one at a time, so that a stretch's words and its sound both fit the context.</summary>
    /// <param name="before">Words before the music: prompt, score and marks.</param>
    public static (int From, int To)[] Stretches(int frames, int before, int context = Context)
    {
        int size = (context - before - 3) / 2;
        if (frames < 1 || size < 1) throw new ArgumentException("YuE2: the prompt leaves no room for music. Use a shorter style, lyrics or score.");
        return [.. Enumerable.Range(0, (frames + size - 1) / size).Select(i => (i * size, Math.Min(frames, (i + 1) * size)))];
    }
}
