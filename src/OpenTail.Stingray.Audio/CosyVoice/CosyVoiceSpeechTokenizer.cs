
namespace OpenTail.Stingray.Audio.CosyVoice;

/// <summary>
/// Real speech-token extractor for CosyVoice3's zero-shot reference-audio conditioning. Matches
/// <c>examples/cosyvoice.cpp</c>'s <c>cosyvoice_frontend_context::extract_speech_token</c>
/// tensor-for-tensor:
/// <list type="bullet">
/// <item><description>Sample rate: 16000 Hz</description></item>
/// <item><description>N_FFT: 400, WinLength: 400, HopLength: 160</description></item>
/// <item><description>Reflect padding of 200 samples on each side, matching Whisper's centered PyTorch STFT</description></item>
/// <item><description>Frame count: floor(len / hop_length) -- matches the reference's own <c>[..., :-1]</c> trim</description></item>
/// <item><description>Periodic Hann window</description></item>
/// <item><description>128-bin mel filterbank via the same librosa-style basis as <see cref="CosyVoiceMelExtractor"/>, params (16000, 400, 128, 0, 8000)</description></item>
/// <item><description>Mel energy is the POWER-spectrum-weighted sum (no sqrt)</description></item>
/// <item><description>log10(max(1e-10, energy)), then dynamic-range normalize: max -= 8; v = (max(v,max)+4)/4</description></item>
/// <item><description>Fed to `cosyvoice_speech_tokenizer_v2.onnx` as [1,128,T] float32 `feats` + [1] int32 `feats_length`</description></item>
/// </list>
/// </summary>
public static class CosyVoiceSpeechTokenizer
{
    public const int SampleRate = 16000;
    public const int Nfft = 400;
    public const int WinLength = 400;
    public const int HopLength = 160;
    public const int NumMels = 128;

    private static readonly Lazy<float[][]> s_melBasis = new(() => CosyVoiceMelExtractor.BuildMelBasis(SampleRate, Nfft, NumMels, 0.0f, 8000.0f));
    private static readonly Lazy<float[]> s_hannWindow = new(() => BuildHannWindow(WinLength));

    /// <summary>
    /// Runs the real `cosyvoice_speech_tokenizer_v2.onnx` graph on 16kHz mono reference audio and
    /// returns its speech-token IDs, or null if the ONNX file isn't available at the given path.
    /// </summary>
    public static int[]? Extract(string speechTokenizerOnnxPath, ReadOnlySpan<float> pcm16k)
    {
        using var session = OnnxModelSession.TryLoad(speechTokenizerOnnxPath);
        if (session is null) return null;

        var (mel, numFrames) = ExtractMel(pcm16k);
        if (numFrames == 0) return null;

        string featsName = session.InputNames.FirstOrDefault(n => n.Contains("feats") && !n.Contains("length"))
            ?? session.InputNames.First();
        string lengthName = session.InputNames.FirstOrDefault(n => n.Contains("length"))
            ?? session.InputNames.Skip(1).First();

        var feats = mel;
        var length = new[] { numFrames };
        return session.RunToIntArray((featsName, feats, [1, NumMels, numFrames]), (lengthName, length, [1]));
    }

    /// <summary>
    /// Extracts the mel-basis-and-window-consistent [128, T] channel-first log-mel feature that
    /// `cosyvoice_speech_tokenizer_v2.onnx` expects. Returns (mel, numFrames).
    /// </summary>
    public static (float[] Mel, int NumFrames) ExtractMel(ReadOnlySpan<float> pcm16k)
    {
        int len = pcm16k.Length;
        int numFrames = len / HopLength;
        // PyTorch's reflect padding requires the input to exceed the padding size.
        if (numFrames <= 0 || len <= Nfft / 2) return ([], 0);

        float[] mel = MelEnergies(pcm16k, numFrames, s_melBasis.Value);
        float maxValue = float.NegativeInfinity;
        for (int i = 0; i < mel.Length; i++)
        {
            float v = MathF.Log10(MathF.Max(1e-10f, mel[i]));
            mel[i] = v;
            if (v > maxValue) maxValue = v;
        }

        maxValue -= 8f;
        for (int i = 0; i < mel.Length; i++)
        {
            float v = MathF.Max(mel[i], maxValue);
            mel[i] = (v + 4f) / 4f;
        }

        return (mel, numFrames);
    }

    /// <summary>The power spectrogram in mel bands, [band, frame]: frames of 25 ms every 10 ms, the first one centred on the first sample, with the sound mirrored beyond both ends.</summary>
    internal static float[] MelEnergies(ReadOnlySpan<float> pcm16k, int frames, float[][] bands)
    {
        int len = pcm16k.Length;
        var padded = new float[len + Nfft];
        for (int i = 0; i < Nfft / 2; i++)
        {
            padded[i] = pcm16k[Nfft / 2 - i];
            padded[i + len + Nfft / 2] = pcm16k[len - 2 - i];
        }
        pcm16k.CopyTo(padded.AsSpan(Nfft / 2, len));

        var mel = new float[bands.Length * frames];
        Parallel.For(0, frames, f =>
        {
            float[] windowed = new float[WinLength], power = new float[Nfft / 2 + 1];
            TensorPrimitives.Multiply(padded.AsSpan(f * HopLength, WinLength), s_hannWindow.Value, windowed);
            SpectralKernels.ComputePowerSpectrum(windowed, power);
            for (int m = 0; m < bands.Length; m++) mel[m * frames + f] = TensorPrimitives.Dot<float>(power, bands[m]);
        });
        return mel;
    }

    private static float[] BuildHannWindow(int winLength)
    {
        var w = new float[winLength];
        for (int i = 0; i < winLength; i++)
            w[i] = 0.5f * (1.0f - MathF.Cos(2.0f * MathF.PI * i / winLength));
        return w;
    }
}
