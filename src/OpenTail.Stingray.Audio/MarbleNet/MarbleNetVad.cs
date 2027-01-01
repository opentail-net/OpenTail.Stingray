namespace OpenTail.Stingray.Audio.MarbleNet;

public readonly struct MarbleNetSpeechSegment(int startSample, int endSample, float confidence)
{
    public int StartSample { get; } = startSample;
    public int EndSample { get; } = endSample;
    public float Confidence { get; } = confidence;
}

/// <summary>From what MarbleNet's network says to the stretches in which somebody speaks.</summary>
public static class MarbleNetVad
{
    /// <summary>Real per-frame speech probability, ported from `runtime.cpp`'s
    /// `speech_probability` (softmax over 2 classes; a real `classes==1` sigmoid branch exists in
    /// the reference for single-logit checkpoints but MarbleNet's real `num_classes=2`, so only
    /// the softmax path is reachable here).</summary>
    public static float SpeechProbability(ReadOnlySpan<float> logits)
    {
        float maxLogit = MathF.Max(logits[0], logits[1]);
        float silence = MathF.Exp(logits[0] - maxLogit);
        float speech = MathF.Exp(logits[1] - maxLogit);
        return speech / (silence + speech);
    }

    /// <summary>Real threshold-based segment decode, ported from `runtime.cpp`'s
    /// `decode_segments`: contiguous runs of `probability &gt;= threshold` frames become one
    /// segment, `frame -&gt; sample` via `hopLength * outputStride`, then rescaled to
    /// `targetSampleRate` if different from the model's real 16kHz.</summary>
    public static List<MarbleNetSpeechSegment> DecodeSegments(MarbleNetVadWeights w, ReadOnlySpan<float> logits, int targetSampleRate, float threshold = 0.5f)
    {
        var segments = new List<MarbleNetSpeechSegment>();
        bool active = false;
        int startFrame = 0;
        double confidenceSum = 0;
        int confidenceCount = 0;
        int frameToSamples = MarbleNetVadWeights.HopLength * w.Network.Stride, classes = w.Network.Classes, frames = logits.Length / classes;

        void Emit(int endFrame)
        {
            int startSample = startFrame * frameToSamples * targetSampleRate / MarbleNetVadWeights.SampleRate;
            int endSample = endFrame * frameToSamples * targetSampleRate / MarbleNetVadWeights.SampleRate;
            float confidence = (float)(confidenceSum / Math.Max(confidenceCount, 1));
            segments.Add(new MarbleNetSpeechSegment(startSample, endSample, confidence));
        }

        for (int f = 0; f < frames; f++)
        {
            float probability = SpeechProbability(logits.Slice(f * classes, classes));
            if (probability >= threshold)
            {
                if (!active) { active = true; startFrame = f; confidenceSum = 0; confidenceCount = 0; }
                confidenceSum += probability;
                confidenceCount++;
                continue;
            }
            if (!active) continue;
            Emit(f);
            active = false;
        }
        if (active) Emit(frames);
        return segments;
    }
}
