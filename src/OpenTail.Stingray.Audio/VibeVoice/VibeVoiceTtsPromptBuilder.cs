using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Audio.VibeVoice;

/// <summary>What one speaker says in one go. Speakers count from 0.</summary>
public readonly record struct VibeVoicePromptLine(int Speaker, string Text);

/// <summary>
/// The prompt of VibeVoice, ported from audio.cpp's <c>tokenizer_text.cpp</c>: what to do, a clip for each speaker whose voice is to be copied, the script, and the token that starts the
/// speech.
/// </summary>
public static class VibeVoiceTtsPromptBuilder
{
    private const string Task = " Transform the text provided by various speakers into speech output, utilizing the distinct voice of each respective speaker.\n";
    private static readonly Regex Label = new(@"^Speaker\s+(\d{1,4})\s*:\s*(.*)$", RegexOptions.IgnoreCase | RegexOptions.Compiled);

    /// <summary>
    /// The lines of a script: <c>Speaker 1: Hello.</c> The lowest number is the first speaker, the next one the second. A line without a speaker goes on with the one before, and a text
    /// without any speaker is all said by one; the reference refuses such a text and leaves out such a line.
    /// </summary>
    public static List<VibeVoicePromptLine> ParseScript(string script)
    {
        var said = new List<(int Number, string Text)>();
        string intro = "";
        foreach (string line in script.Split('\n', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            var label = Label.Match(line);
            if (label.Success) said.Add((int.Parse(label.Groups[1].ValueSpan), $"{intro} {label.Groups[2].Value}".Trim()));
            else if (said.Count > 0) said[^1] = (said[^1].Number, $"{said[^1].Text} {line}".Trim());
            else { intro = $"{intro} {line}".Trim(); continue; }
            intro = "";
        }
        if (intro.Length > 0) said.Add((0, intro));
        int[] numbers = [.. said.Select(line => line.Number).Distinct().Order()];
        return [.. said.Where(line => line.Text.Length > 0).Select(line => new VibeVoicePromptLine(Array.IndexOf(numbers, line.Number), line.Text))];
    }

    /// <summary>The prompt as tokens. Each frame of a clip is one <see cref="VibeVoiceTtsWeights.Speech"/>, for the caller to put the clip's own embedding in its place.</summary>
    /// <param name="clipFrames">The frames of the clips, for the first speaker, the second and so on. A speaker without one gets a voice of the model's choice.</param>
    public static int[] BuildPrompt(Func<string, IEnumerable<int>> tokenize, IReadOnlyList<VibeVoicePromptLine> script, params ReadOnlySpan<int> clipFrames)
    {
        List<int> ids = [.. tokenize(Task)];
        if (clipFrames.Length > 0) ids.AddRange(tokenize(" Voice input:\n"));
        for (int speaker = 0; speaker < clipFrames.Length; speaker++)
        {
            ids.AddRange(tokenize($" Speaker {speaker}:"));
            ids.Add(VibeVoiceTtsWeights.SpeechStart);
            ids.AddRange(Enumerable.Repeat(VibeVoiceTtsWeights.Speech, clipFrames[speaker]));
            ids.Add(VibeVoiceTtsWeights.SpeechEnd);
            ids.AddRange(tokenize("\n"));
        }
        ids.AddRange(tokenize(" Text input:\n"));
        foreach (var line in script) ids.AddRange(tokenize($" Speaker {line.Speaker}: {line.Text}\n"));
        ids.AddRange(tokenize(" Speech output:\n"));
        ids.Add(VibeVoiceTtsWeights.SpeechStart);
        return [.. ids];
    }
}
