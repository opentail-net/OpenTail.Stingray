
namespace OpenTail.Stingray.Audio;

/// <summary>
/// Common interface for Text-to-Speech (TTS) synthesis engines.
/// </summary>
public interface ITextToSpeechPipeline : IDisposable
{
    string Architecture { get; }
    int DefaultSampleRate { get; }

    /// <summary>
    /// Synthesizes text to audio samples at native sample rate.
    /// </summary>
    AudioGenerationResult Generate(AudioGenerationRequest request);

    /// <summary>
    /// Synthesizes text in streaming fashion, yielding clause/sentence audio waveforms as they are generated.
    /// </summary>
    IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default);
}

public record AudioGenerationRequest
{
    public required string Text { get; init; }
    public string Voice { get; init; } = "af_heart";
    public float Speed { get; init; } = 1.0f;
    public string? OutputPath { get; init; }
    public string? ReferenceAudioPath { get; init; }
    public string? ReferenceText { get; init; }

    /// <summary>
    /// Free-text steering for engines that take a description or an instruction (Parler-TTS: the caption that sets speaker, pitch,
    /// pace and recording). Null when the caller gave none. Engines that do not read it refuse it at the server (features plan 8.x).
    /// </summary>
    public string? Instructions { get; init; }
    public Action<int, int>? Progress { get; init; }

    /// <summary>RNG seed for engines that sample (see <see cref="TtsEngines.HonorsSeed"/>). Null keeps each engine's own default
    /// (some are fixed-seed, others random). Engines without a sampling step ignore it.</summary>
    public int? Seed { get; init; }

    /// <summary>Steps of the flow-matching engines that let the caller choose (F5-TTS, VoxCPM2, VibeVoice). Null keeps the engine's default; other engines ignore it.</summary>
    public int? Steps { get; init; }

    /// <summary>The language of the text, such as <c>de</c> or <c>pt-BR</c>, for engines that speak several and must be told (the original Chatterbox). Null is the engine's default.</summary>
    public string? Language { get; init; }

    /// <summary>Optional Phonon model controls. Other engines do not use these settings.</summary>
    public Phonon.PhononOptions? Phonon { get; init; }
}

/// <summary>
/// Shared sentence-splitting logic for <see cref="ITextToSpeechPipeline.GenerateStreamAsync"/>
/// implementations that don't have a native token/frame streaming path: splits the request text
/// into clauses/sentences and calls the pipeline's synchronous <c>Generate</c> once per clause.
/// </summary>
public static class TtsStreamingHelper
{
    private static readonly Regex SentenceSplit = new(@"(?<=[.!?\n])\s+", RegexOptions.Compiled);
    private static readonly Regex ClauseSplit = new(@"(?<=[,;:])\s+", RegexOptions.Compiled);
    private static readonly Regex WordSplit = new(@"\s+", RegexOptions.Compiled);

    /// <summary>
    /// The text in pieces that each fit what a model can read at once: as many whole sentences together as fit; a sentence too long for that is cut after a comma, a semicolon or a colon,
    /// a clause too long between two words, and a word too long in the middle.
    /// </summary>
    public static List<string> SplitToFit(string text, Func<string, bool> fits)
    {
        text = text.Trim();
        if (text.Length < 2 || fits(text)) return [text];
        foreach (var cut in (Regex[])[SentenceSplit, ClauseSplit, WordSplit])
        {
            string[] parts = cut.Split(text);
            if (parts.Length < 2) continue;
            var pieces = new List<string>();
            string piece = parts[0];
            foreach (string part in parts.Skip(1))
            {
                string longer = piece + " " + part;
                if (fits(longer)) { piece = longer; continue; }
                pieces.AddRange(SplitToFit(piece, fits));
                piece = part;
            }
            pieces.AddRange(SplitToFit(piece, fits));
            return pieces;
        }
        return [.. SplitToFit(text[..(text.Length / 2)], fits), .. SplitToFit(text[(text.Length / 2)..], fits)];
    }

    /// <summary>Says a piece of text. When its speech does not end within the model's room, the piece is said again in two halves, unless it is shorter than <paramref name="shortest"/>.</summary>
    internal static IEnumerable<T> SayWhole<T>(string piece, int shortest, Func<string, (T Speech, bool Ended)> say)
    {
        var (speech, ended) = say(piece);
        return ended || piece.Length < shortest ? [speech] : SplitToFit(piece, text => text.Length <= piece.Length / 2 + 1).SelectMany(half => SayWhole(half, shortest, say));
    }

    /// <summary>The sentences of a text, each on its own.</summary>
    internal static IEnumerable<string> Sentences(string text) => SentenceSplit.Split(text).Select(s => s.Trim()).Where(s => s.Length > 0);

    public static async IAsyncEnumerable<float[]> SplitAndGenerateAsync(
        AudioGenerationRequest request,
        Func<AudioGenerationRequest, AudioGenerationResult> generate,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(request.Text)) yield break;

        foreach (string trimmed in Sentences(request.Text))
        {
            ct.ThrowIfCancellationRequested();

            var req = request with { Text = trimmed, OutputPath = null };
            var res = generate(req);
            if (res.Samples.Length > 0)
            {
                yield return res.Samples;
            }
            await Task.Yield();
        }
    }
}

public sealed class AudioGenerationResult
{
    public float[] Samples { get; }
    public int SampleRate { get; }
    public TimeSpan Duration => TimeSpan.FromSeconds((double)Samples.Length / SampleRate);

    public AudioGenerationResult(float[] samples, int sampleRate = 24000)
    {
        Samples = samples;
        SampleRate = sampleRate;
    }

    public void SaveWav(string path)
    {
        WavWriter.WriteWav(path, Samples, SampleRate);
    }

    public byte[] ToWavBytes()
    {
        return WavWriter.ToWavBytes(Samples, SampleRate);
    }
}
