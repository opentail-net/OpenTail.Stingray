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
    /// Music or a hum under the voice is there from the first moment, or not at all, and it is a matter of luck: the makers call it spontaneous. Of 24 clips (2026-12-27) the clean ones had
    /// a frame under -61 dB among their first two, and those with a noise under them none under -53 dB. So the first two frames are drawn again until one of them is quieter than this.
    /// </summary>
    private const double QuietStart = 0.0018; // -55 dB
    private const int StartFrames = 2, MostStarts = 6;

    /// <summary>A clip as embeddings, [frame * hidden].</summary>
    public static float[] ReadVoice(VibeVoiceTtsWeights w, float[] sound) => ReadVoice(w, VibeVoiceTokenizerEncoder.Encode(w.AcousticEncoder, sound, w.LayerNormEps));

    /// <summary>
    /// The same from what the acoustic encoder makes of a clip, [latent][frame]. The reference blurs it with noise, by an amount that is drawn once for each clip. That is
    /// left out: on the 7B, with six voices and two texts, the average is about the same without it (4.3 of 5 for naturalness, 4.2 with), but the worst clip is far better (3.97, 3.11 with) and
    /// fewer have a noise under the voice (2026-12-27).
    /// </summary>
    public static float[] ReadVoice(VibeVoiceTtsWeights w, float[][] latents)
    {
        float[][] features = [.. latents.Select(row => row.Select(x => (x + w.BiasFactor) * w.ScalingFactor).ToArray())];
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
        float[] firstScores = scores, firstLed = led;
        var start = new List<float[]>(StartFrames); // held back until it is known to be good
        int starts = 1;
        var embedding = new float[w.HiddenSize];
        int unled = 0; // what the negative pass has read
        float[] free = [];
        void Restart()
        {
            var first = new float[w.HiddenSize];
            w.Embed(VibeVoiceTtsWeights.SpeechStart, first);
            negative.ResetCache();
            negative.ForwardEmbedding(first, 0);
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
                if (start.Count < StartFrames)
                {
                    start.Add(sound);
                    if (start.Count == StartFrames && starts < MostStarts && start.TrueForAll(frame => Loudness(frame) > QuietStart))
                    {
                        if (profile) Console.WriteLine($"[VibeVoice] start {starts} has a noise under it ({string.Join(", ", start.Select(frame => $"{20 * Math.Log10(Loudness(frame)):F0} dB"))}): drawn again");
                        starts++;
                        start.Clear();
                        positive.TruncateTo(prompt.Length);
                        (scores, led) = (firstScores, firstLed);
                        decoder.ResetToZero();
                        listener.ResetToZero();
                        Restart();
                        step = -1;
                        continue;
                    }
                    if (start.Count == StartFrames) foreach (float[] frame in start) yield return frame;
                }
                else yield return sound;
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
        if (start.Count < StartFrames) foreach (float[] frame in start) yield return frame;
        if (profile)
            Console.WriteLine($"[VibeVoice] {step} steps: prompt {spent[0]:F2}s, noise model {spent[1]:F2}s, sound {spent[2]:F2}s, listening {spent[3]:F2}s, negative pass {spent[4]:F2}s, positive pass {spent[5]:F2}s");
    }

    private static double Loudness(float[] sound) => Math.Sqrt(TensorPrimitives.SumOfSquares(sound) / sound.Length);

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
