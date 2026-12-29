namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>Coordinates internal LFM3 speech frames with a language-model feedback callback.</summary>
internal static class Lfm3SpeechGenerator
{
    internal enum StopReason { None, EndOfSpeech, FrameLimit }
    internal readonly record struct Chunk(float[] Samples, StopReason Reason)
    {
        internal bool IsFinal => Reason != StopReason.None;
    }

    /// <summary>
    /// Generate mono 24 kHz PCM using a fresh waveform decoder for each enumeration. The callback
    /// advances the language model with a feedback embedding and returns its next hidden state.
    /// </summary>
    internal static IEnumerable<Chunk> Generate(Lfm3SpeechDepthformer depthformer, Lfm3WaveformDecoder decoder,
        float[] initialHidden, Func<float[], float[]> advanceLanguage, int maxFrames, Random random,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(depthformer);
        ArgumentNullException.ThrowIfNull(decoder);
        return GenerateCore(initialHidden, advanceLanguage, maxFrames, random,
            (hidden, codes) => depthformer.Predict(hidden, codes),
            codes => depthformer.Feedback(codes), codes => decoder.Push(codes), decoder.Finish, cancellationToken);
    }

    // Delegate boundaries keep frame lifecycle and cancellation independently testable.
    internal static IEnumerable<Chunk> GenerateCore(float[] initialHidden, Func<float[], float[]> advanceLanguage,
        int maxFrames, Random random, Func<float[], int[], float[]> predict, Func<int[], float[]> feedback,
        Func<int[], float[]> push, Func<float[]> finish, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(initialHidden);
        ArgumentNullException.ThrowIfNull(advanceLanguage);
        ArgumentNullException.ThrowIfNull(random);
        ArgumentNullException.ThrowIfNull(predict);
        ArgumentNullException.ThrowIfNull(feedback);
        ArgumentNullException.ThrowIfNull(push);
        ArgumentNullException.ThrowIfNull(finish);
        if (initialHidden.Length != Lfm3SpeechDepthformer.LanguageWidth)
            throw new ArgumentException("Invalid initial language hidden width.", nameof(initialHidden));
        if (maxFrames <= 0) throw new ArgumentOutOfRangeException(nameof(maxFrames));

        float[] hidden = (float[])initialHidden.Clone();
        var history = new List<int[]>(64);
        bool pending = false, flushed = false;
        try
        {
            for (int frame = 0; frame < maxFrames; frame++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var codes = Lfm3SpeechCodeSampler.SampleFrame(mask => predict(hidden, mask), history, random);
                cancellationToken.ThrowIfCancellationRequested();
                if (codes.IsEnd)
                {
                    flushed = true;
                    yield return new Chunk(finish(), StopReason.EndOfSpeech);
                    yield break;
                }

                // Mark pending before decoding so an interrupted partial decode is also cleaned up.
                pending = true;
                float[] samples = push(codes.Codes);
                cancellationToken.ThrowIfCancellationRequested();
                float[] embedding = feedback(codes.Codes);
                if (embedding.Length != Lfm3SpeechDepthformer.LanguageWidth)
                    throw new InvalidDataException("Invalid speech feedback width.");
                hidden = advanceLanguage(embedding);
                if (hidden.Length != Lfm3SpeechDepthformer.LanguageWidth)
                    throw new InvalidDataException("Invalid language hidden width after speech feedback.");
                if (history.Count == 64) history.RemoveAt(0);
                history.Add(codes.Codes);
                if (samples.Length > 0) yield return new Chunk(samples, StopReason.None);
            }
            cancellationToken.ThrowIfCancellationRequested();
            flushed = true;
            yield return new Chunk(finish(), StopReason.FrameLimit);
        }
        finally
        {
            // Early disposal or cancellation discards the tail and releases the decoder's state.
            if (pending && !flushed) _ = finish();
        }
    }
}
