
namespace OpenTail.Stingray.Audio.CosyVoice;

/// <summary>
/// Speech tokens to sound at 24 kHz: the speech encoder, the spectrogram network in guided steps, and the HiFT vocoder. CosyVoice 2 and the original
/// Chatterbox are the same network here, with other weights.
/// </summary>
public static class CosyVoiceSoundDecoder
{
    /// <param name="flow">The speech encoder's weights.</param>
    /// <param name="cfm">The spectrogram network's weights.</param>
    /// <param name="hift">The vocoder's weights.</param>
    /// <param name="speaker">The speaker vector, 192 values.</param>
    /// <param name="promptTokens">The reference clip's speech tokens; empty for none.</param>
    /// <param name="promptMel">The reference clip's spectrogram, frame after frame, 80 bands each; empty for none.</param>
    /// <param name="speechTokens">What to say.</param>
    /// <param name="steps">Steps of the spectrogram network; its makers use 10.</param>
    /// <param name="rng">Where the noise comes from.</param>
    /// <returns>The sound of <paramref name="speechTokens"/> alone, without the reference clip.</returns>
    public static float[] Generate(CosyVoiceFlowWeights flow, CosyVoiceCfmDecoderWeights cfm, CosyVoiceHiftWeights hift,
        float[] speaker, int[] promptTokens, float[] promptMel, int[] speechTokens, int steps, Random rng)
    {
        var mel = Spectrogram(flow, cfm, speaker, promptTokens, promptMel, speechTokens, steps, rng, out int frames);
        return frames <= 0 ? [] : CosyVoiceHiftVocoder.Generate(hift, mel, frames, rng);
    }

    /// <summary>The spectrogram of <paramref name="speechTokens"/> alone, [80, <paramref name="frames"/>].</summary>
    internal static float[] Spectrogram(CosyVoiceFlowWeights flow, CosyVoiceCfmDecoderWeights cfm,
        float[] speaker, int[] promptTokens, float[] promptMel, int[] speechTokens, int steps, Random rng, out int frames)
    {
        const int bands = CosyVoiceCfmDecoderWeights.OutChannels;
        var (mu, totalFrames) = CosyVoiceFlowEncoder.Forward(flow, promptTokens, speechTokens);
        var projected = CosyVoiceFlowEncoder.ProjectSpeakerEmbedding(flow, speaker);

        int promptFrames = Math.Min(promptMel.Length / bands, totalFrames);
        float[]? cond = null;
        if (promptFrames > 0)
        {
            cond = new float[bands * totalFrames]; // channel-first [80, t]
            for (int f = 0; f < promptFrames; f++)
                for (int c = 0; c < bands; c++)
                    cond[c * totalFrames + f] = promptMel[f * bands + c];
        }

        var mel = CosyVoiceCfmDecoder.Generate(cfm, mu, projected, totalFrames, rng, steps, cond);

        frames = totalFrames - promptFrames;
        if (frames <= 0) return [];
        if (promptFrames == 0) return mel;
        var spoken = new float[bands * frames];
        for (int c = 0; c < bands; c++)
            Array.Copy(mel, c * totalFrames + promptFrames, spoken, c * frames, frames);
        return spoken;
    }
}
