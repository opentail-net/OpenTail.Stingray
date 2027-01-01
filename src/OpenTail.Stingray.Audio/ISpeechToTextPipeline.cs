namespace OpenTail.Stingray.Audio;

/// <summary>
/// Common interface for Speech-to-Text (STT / ASR) transcription and translation engines.
/// </summary>
public interface ISpeechToTextPipeline : IDisposable
{
    string Architecture { get; }
    int SampleRate { get; }

    /// <summary>
    /// Transcribes or translates audio samples into text with timestamps and segments.
    /// </summary>
    SpeechToTextResult Transcribe(SpeechToTextRequest request);

    /// <summary>
    /// Transcribes incoming streaming audio chunks in real-time.
    /// </summary>
    IAsyncEnumerable<SpeechSegment> TranscribeStreamAsync(
        IAsyncEnumerable<ReadOnlyMemory<float>> audioStream,
        SpeechToTextRequest baseRequest,
        CancellationToken ct = default);
}

public enum SpeechTask
{
    Transcribe = 0,
    Translate = 1
}

public sealed record SpeechToTextRequest
{
    public required float[] AudioSamples { get; init; }
    public int SampleRate { get; init; } = 16000;
    public string? Language { get; init; }
    public SpeechTask Task { get; init; } = SpeechTask.Transcribe;
    public bool EnableTimestamps { get; init; } = true;
    public bool UseVad { get; init; } = false;
    public float Temperature { get; init; } = 0.0f;
    public int BeamSize { get; init; } = 1;
    public string? InitialPrompt { get; init; }

    /// <summary>Names and terms the recording is expected to contain, so that they are spelt like this. Only the transducers of the Parakeet family (TDT, Phonon-2) read it, up to <see cref="Primitives.ExpectedWords.Most"/>.</summary>
    public IReadOnlyList<string> ExpectedWords { get; init; } = [];
    public Action<int, int>? Progress { get; init; }

    /// <summary>Stops a long transcription between its pieces. Only Parakeet, which cuts long recordings into pieces, reads it.</summary>
    public CancellationToken Cancellation { get; init; }
}

public sealed record SpeechSegment
{
    public int Id { get; init; }
    public TimeSpan Start { get; init; }
    public TimeSpan End { get; init; }
    public required string Text { get; init; }
    public int[] Tokens { get; init; } = [];
    public float Probability { get; init; } = 1.0f;

    /// <summary>Who says it (A, B and so on), or null when nobody asked or nobody is heard. See <see cref="SpeakerNames"/>.</summary>
    public string? Speaker { get; init; }
}

public sealed class SpeechToTextResult
{
    public string Text { get; }
    public string Language { get; }
    public TimeSpan Duration { get; }
    public IReadOnlyList<SpeechSegment> Segments { get; }

    public SpeechToTextResult(
        string text,
        string language,
        TimeSpan duration,
        IReadOnlyList<SpeechSegment> segments)
    {
        Text = text;
        Language = language;
        Duration = duration;
        Segments = segments;
    }
}
