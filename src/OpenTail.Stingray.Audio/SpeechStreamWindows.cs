using System.Runtime.CompilerServices;

namespace OpenTail.Stingray.Audio;

/// <summary>Feeds a streaming request to a recognizer in consecutive, fixed-duration windows.</summary>
internal static class SpeechStreamWindows
{
    internal static async IAsyncEnumerable<SpeechSegment> TranscribeAsync(
        ISpeechToTextPipeline pipeline,
        IAsyncEnumerable<ReadOnlyMemory<float>> audioStream,
        SpeechToTextRequest baseRequest,
        int windowSeconds,
        [EnumeratorCancellation] CancellationToken ct)
    {
        // The buffer contains input PCM. Transcribe handles any resampling for the model.
        int inputRate = baseRequest.SampleRate > 0 ? baseRequest.SampleRate : pipeline.SampleRate;
        int windowSamples = checked(inputRate * windowSeconds);
        var buffer = new List<float>();
        long consumedSamples = 0;

        await foreach (var chunk in audioStream.WithCancellation(ct))
        {
            var remaining = chunk;
            while (!remaining.IsEmpty)
            {
                ct.ThrowIfCancellationRequested();
                int count = Math.Min(windowSamples - buffer.Count, remaining.Length);
                buffer.AddRange(remaining.Span[..count]);
                remaining = remaining[count..];

                if (buffer.Count == windowSamples)
                {
                    foreach (var segment in TranscribeWindow())
                        yield return segment;
                    consumedSamples += windowSamples;
                    buffer.Clear();
                }
            }
        }

        ct.ThrowIfCancellationRequested();
        if (buffer.Count > 0)
            foreach (var segment in TranscribeWindow())
                yield return segment;

        IEnumerable<SpeechSegment> TranscribeWindow()
        {
            var offset = TimeSpan.FromSeconds((double)consumedSamples / inputRate);
            var result = pipeline.Transcribe(baseRequest with { AudioSamples = buffer.ToArray() });
            foreach (var segment in result.Segments)
            {
                ct.ThrowIfCancellationRequested();
                yield return segment with { Start = segment.Start + offset, End = segment.End + offset };
            }
        }
    }
}
