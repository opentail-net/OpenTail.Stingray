using OpenTail.Stingray.Audio.CosyVoice;

namespace OpenTail.Stingray.Audio.Chatterbox;

/// <summary>A voice of the original Chatterbox: what its two networks are told about the speaker.</summary>
/// <param name="Speaker">The voice encoder's vector, 256 values, for the text network.</param>
/// <param name="TextPrompt">Up to 150 speech tokens of the reference clip, for the text network.</param>
/// <param name="SoundSpeaker">The CAM++ vector, 192 values, for the sound network.</param>
/// <param name="SoundPrompt">The reference clip's speech tokens, for the sound network.</param>
/// <param name="SoundPromptMel">The reference clip's spectrogram, frame after frame, 80 bands each: two frames for a token.</param>
public sealed record ChatterboxVoice(float[] Speaker, int[] TextPrompt, float[] SoundSpeaker, int[] SoundPrompt, float[] SoundPromptMel)
{
    private const int SoundRate = CosyVoiceMelExtractor.SampleRate, SpeechRate = CosyVoiceSpeechTokenizer.SampleRate;
    private const int SoundSeconds = 10, TextSeconds = 6; // the maker's

    /// <summary>
    /// Learns a voice from a clip of speech (the maker's <c>prepare_conditionals</c>): the text network hears its first 6 seconds as tokens, the sound
    /// network its first 10, and the voice encoder all of it. The maker asks for about ten seconds.
    /// </summary>
    /// <param name="voiceEncoder">The maker's <c>ve.safetensors</c>.</param>
    /// <param name="sound">The sound network's file, which also holds CAM++ and the speech tokenizer.</param>
    public static ChatterboxVoice FromClip(string clip, string voiceEncoder, SafetensorsLoader sound)
    {
        var (samples, rate, channels) = WavReader.ReadWav(clip);
        float[] at24 = AudioResampler.Resample(channels == 1 ? samples : AudioDownmixer.DownmixToMono(samples, channels), rate, SoundRate);
        if (at24.Length < SoundRate) throw new ArgumentException("The reference clip is too short: Chatterbox needs at least a second of speech, and about ten are best.");
        float[] at16 = AudioResampler.Resample(at24, SoundRate, SpeechRate), first = at24[..Math.Min(at24.Length, SoundSeconds * SoundRate)];
        float[] firstAt16 = AudioResampler.Resample(first, SoundRate, SpeechRate, quality: ResampleQuality.Torchaudio);

        float[] mel = CosyVoiceMelExtractor.ForCosyVoice2.ExtractMel(first);
        int[] prompt = Tokens(firstAt16);
        int aligned = Math.Min(prompt.Length, mel.Length / CosyVoiceMelExtractor.NumMels / 2); // two frames for a token
        return new ChatterboxVoice(
            ChatterboxVoiceEncoder.Speaker(voiceEncoder, at16), Tokens(at16[..Math.Min(at16.Length, TextSeconds * SpeechRate)]),
            CamPlusNetwork.Embed(sound, "speaker_encoder.", CamPlusSpeakerEncoder.ExtractFbank(firstAt16)), prompt[..aligned], mel[..(2 * aligned * CosyVoiceMelExtractor.NumMels)]);

        int[] Tokens(float[] speech)
        {
            var (bands, frames) = CosyVoiceSpeechTokenizer.ExtractMel(speech);
            return SpeechTokenNetwork.Tokens(sound, "tokenizer.", bands, frames);
        }
    }

    /// <summary>Reads the built-in voice, the maker's <c>conds.pt</c>.</summary>
    public static ChatterboxVoice Load(string path)
    {
        var parts = TorchCheckpointReader.Read(path);
        float[] Get(string name) => parts.TryGetValue(name, out var t) ? t.Data : throw new InvalidDataException($"{path} has no '{name}'.");
        int[] Tokens(string name) => [.. Get(name).Select(v => (int)v)];
        return new ChatterboxVoice(Get("t3.speaker_emb"), Tokens("t3.cond_prompt_speech_tokens"), Get("gen.embedding"), Tokens("gen.prompt_token"), Get("gen.prompt_feat"));
    }
}
