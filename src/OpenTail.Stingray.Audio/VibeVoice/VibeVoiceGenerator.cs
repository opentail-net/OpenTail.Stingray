using System.Diagnostics;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.VibeVoice;

/// <summary>
/// The loop of VibeVoice, ported from audio.cpp's <c>generator.cpp</c>. At every step the language model chooses one of four tokens: a speaker starts, a speaker ends, the text ends, or
/// 0.13 s of speech. Those are drawn from noise by the noise model, which is led by what the language model has read (<c>positive</c>) and pushed away from what it would say without any
/// text (<c>negative</c>, a second pass over the same weights that has read only the start token). The sound goes back into both: as drawn, and as the semantic encoder hears it.
/// The control token is the likeliest one, as in the reference by default. The noise is .NET's own, so a seed does not give the reference's voice.
/// </summary>
public static class VibeVoiceGenerator
{
    /// <summary>
    /// A clip as embeddings, [frame * hidden]. As in the reference, the voice's features are blurred a little, by an amount that is drawn once for each clip.
    /// </summary>
    public static float[] ReadVoice(VibeVoiceTtsWeights w, float[] sound, Random rng)
    {
        float[][] mean = VibeVoiceTokenizerEncoder.Encode(w.AcousticEncoder, sound, w.LayerNormEps);
        float[][] features = VibeVoiceAcousticLatentSampler.Sample(mean, w.FixStd, rng);
        foreach (float[] row in features)
            for (int t = 0; t < row.Length; t++) row[t] = (row[t] + w.BiasFactor) * w.ScalingFactor;
        float[][] projected = VibeVoiceConnector.Project(w.AcousticConnector, features);
        int frames = projected[0].Length;
        var rows = new float[frames * w.HiddenSize];
        for (int c = 0; c < w.HiddenSize; c++)
            for (int t = 0; t < frames; t++) rows[t * w.HiddenSize + c] = projected[c][t];
        return rows;
    }

    /// <summary>Says a prompt of <see cref="VibeVoiceTtsPromptBuilder"/>, 0.13 s at a time, until the model ends or has taken <paramref name="most"/> steps.</summary>
    /// <param name="clips">The clips' embeddings (<see cref="ReadVoice"/>), one after another, for the prompt's speech tokens.</param>
    /// <param name="guidance">How far to push away from speech without a text.</param>
    public static IEnumerable<float[]> Speak(VibeVoiceTtsWeights w, ForwardPass positive, ForwardPass negative, int[] prompt, float[] clips, int steps, float guidance, int most, Random rng)
    {
        bool profile = Environment.GetEnvironmentVariable("STINGRAY_TTS_PROFILE") == "1", trace = Environment.GetEnvironmentVariable("STINGRAY_TTS_TRACE") is not null;
        var clock = Stopwatch.StartNew();
        var spent = new double[6];
        void Spent(int stage) { spent[stage] += clock.Elapsed.TotalSeconds; clock.Restart(); }

        var noise = new GaussianRandom(rng);
        var scheduler = new VibeVoiceDpmSolverScheduler(w.NoiseSchedule);
        scheduler.SetTimesteps(steps);
        var decoder = VibeVoiceTokenizerStreamingState.ForDecoder(w.Decoder);
        var listener = VibeVoiceTokenizerStreamingState.ForEncoder(w.SemanticEncoder);

        positive.ResetCache();
        float[] scores = positive.PrefillEmbeddings(Embed(w, prompt, clips), prompt.Length, 0).ToArray();
        float[] led = positive.LastHidden.ToArray();
        var embedding = new float[w.HiddenSize];
        int unled = 0; // what the negative pass has read
        float[] free = [];
        void Restart()
        {
            var start = new float[w.HiddenSize];
            w.Embed(VibeVoiceTtsWeights.SpeechStart, start);
            negative.ResetCache();
            negative.ForwardEmbedding(start, 0);
            free = negative.LastHidden.ToArray();
            unled = 1;
        }
        Restart();
        Spent(0);

        int step = 0;
        for (; step < most; step++)
        {
            if (trace) Console.WriteLine($"vibevoice_tts.step.{step}.control_logits start={scores[0]:F4} end={scores[1]:F4} diff={scores[2]:F4} eos={scores[3]:F4}");
            int token = VibeVoiceTtsWeights.ControlTokens[scores.AsSpan().IndexOf(scores.Max())];
            if (token == VibeVoiceTtsWeights.End) break;
            if (token == VibeVoiceTtsWeights.Speech)
            {
                float[] drawn = VibeVoiceDiffusionSampler.Sample(w.NoiseModel, scheduler, led, free, noise.NextArray(w.NoiseModel.LatentSize), guidance);
                Spent(1);
                float[] sound = VibeVoiceTokenizerDecoder.DecodeStreaming(w.Decoder, decoder, [.. drawn.Select(v => new[] { v / w.ScalingFactor - w.BiasFactor })], w.LayerNormEps)[0];
                Spent(2);
                yield return sound;
                clock.Restart();
                float[][] heard = VibeVoiceTokenizerEncoder.EncodeStreaming(w.SemanticEncoder, listener, sound, w.LayerNormEps);
                float[][] asDrawn = VibeVoiceConnector.Project(w.AcousticConnector, [.. drawn.Select(v => new[] { v })]), asHeard = VibeVoiceConnector.Project(w.SemanticConnector, heard);
                for (int c = 0; c < embedding.Length; c++) embedding[c] = asDrawn[c][0] + asHeard[c][0];
                Spent(3);
                negative.ForwardEmbedding(embedding, unled++);
                free = negative.LastHidden.ToArray();
                Spent(4);
            }
            else
            {
                if (token == VibeVoiceTtsWeights.SpeechStart) Restart();
                else
                {
                    decoder.ResetToZero();
                    listener.ResetToZero();
                }
                w.Embed(token, embedding);
            }
            clock.Restart();
            scores = positive.ForwardEmbedding(embedding, prompt.Length + step).ToArray();
            led = positive.LastHidden.ToArray();
            Spent(5);
        }
        if (profile)
            Console.WriteLine($"[VibeVoice] {step} steps: prompt {spent[0]:F2}s, noise model {spent[1]:F2}s, sound {spent[2]:F2}s, listening {spent[3]:F2}s, negative pass {spent[4]:F2}s, positive pass {spent[5]:F2}s");
    }

    private static float[] Embed(VibeVoiceTtsWeights w, ReadOnlySpan<int> prompt, ReadOnlySpan<float> clips)
    {
        var rows = new float[prompt.Length * w.HiddenSize];
        for (int i = 0; i < prompt.Length; i++)
        {
            var row = rows.AsSpan(i * w.HiddenSize, w.HiddenSize);
            if (prompt[i] != VibeVoiceTtsWeights.Speech) { w.Embed(prompt[i], row); continue; }
            clips[..w.HiddenSize].CopyTo(row);
            clips = clips[w.HiddenSize..];
        }
        return rows;
    }
}
