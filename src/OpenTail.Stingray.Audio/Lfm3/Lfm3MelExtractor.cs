using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.Whisper;

namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>Internal LFM3 audio frontend for mono 16 kHz PCM. Output is [mel, frame].</summary>
internal sealed class Lfm3MelExtractor
{
    internal const int SampleRate = 16000;
    internal const int Window = 400;
    internal const int Hop = 160;
    internal const int MelBins = 128;
    private readonly float[] _window = SpectralKernels.CreateHannWindow(Window);
    private readonly float[] _filters = WhisperMelExtractor.CreateSlaneyMelFilterbank(MelBins, Window, SampleRate, 0, 8000);

    internal float[] Extract(ReadOnlySpan<float> pcm, out int frames)
    {
        if (pcm.IsEmpty) throw new ArgumentException("Audio must contain samples.", nameof(pcm));
        frames = 1 + (int)Math.Max(0, ((long)pcm.Length - Window + Hop - 1) / Hop);
        var padded = new float[checked((frames - 1) * Hop + Window)];
        pcm.CopyTo(padded);
        var mel = new float[checked(MelBins * frames)];
        int count = frames;
        Parallel.For(0, count, frame =>
        {
            Span<float> input = stackalloc float[Window];
            Span<float> power = stackalloc float[Window / 2 + 1];
            for (int j = 0; j < Window; j++) input[j] = padded[frame * Hop + j] * _window[j];
            SpectralKernels.ComputePowerSpectrum(input, power);
            for (int m = 0; m < MelBins; m++)
            {
                double energy = 0;
                for (int k = 0; k < power.Length; k++) energy += (double)power[k] * _filters[m * power.Length + k];
                mel[m * count + frame] = (MathF.Log10(MathF.Max((float)energy, 1e-12f)) + 4) / 4;
            }
        });
        return mel;
    }
}
