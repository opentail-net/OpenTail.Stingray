using OpenTail.Stingray.Audio.Whisper;

namespace OpenTail.Stingray.Audio.CohereTranscribe;

/// <summary>
/// The 128-band log-mel spectrogram of Cohere Transcribe 2.0, in the reference's order: a deterministic dither seeded by the
/// length, pre-emphasis, a 400-sample symmetric Hann window centred in a 512-point frame with zero padding, the slaney mel
/// filterbank on power, <c>log(x + 2^-24)</c>, then per-band normalisation over the valid frames.
/// </summary>
internal sealed class CohereTranscribeMel
{
    private const int FrameLength = 512;
    private const int HopLength = 160;
    private const int WindowLength = 400;
    private const float Preemphasis = 0.97f;
    private const float DitherDeviation = 1e-5f;

    private readonly float[] _window = SpectralKernels.InTheMiddle(SpectralKernels.CreateSymmetricHannWindow(WindowLength), FrameLength);
    private readonly float[] _filterbank = WhisperMelExtractor.CreateSlaneyMelFilterbank(CohereTranscribeConfig.MelBins, FrameLength, CohereTranscribeConfig.SampleRate,
        fmin: 0, fmax: CohereTranscribeConfig.SampleRate / 2f);

    /// <summary>The frames of a recording: one per whole hop.</summary>
    public static int ValidFrames(int samples) => samples / HopLength;

    /// <summary>The spectrogram of a 16 kHz recording, [samples / 160, 128]. It needs at least 16 samples, because the dither works on blocks of 16.</summary>
    public float[] Features(ReadOnlySpan<float> samples)
    {
        if (samples.Length < 16) throw new ArgumentException("The spectrogram needs at least 16 samples.", nameof(samples));
        var x = samples.ToArray();
        AddDither(x);
        int valid = ValidFrames(x.Length);
        var mel = new float[valid * CohereTranscribeConfig.MelBins];
        SpectralKernels.LogMel(x, mel, valid, _window, _filterbank, HopLength, Preemphasis);
        SpectralKernels.NormalizeBands(mel, valid, CohereTranscribeConfig.MelBins);
        return mel;
    }

    /// <summary>Adds the reference's dither: uniform values from a Mersenne twister seeded with the length, turned into Gaussian ones by Box-Muller on 16-value blocks.</summary>
    private static void AddDither(float[] x)
    {
        int n = x.Length;
        var rng = new MersenneTwister((uint)n);
        var noise = new float[n];
        for (int i = 0; i < n; i++) noise[i] = rng.NextUniform();
        for (int i = 0; i + 16 <= n; i += 16) BoxMuller(noise, i);
        if (n % 16 != 0)
        {
            int tail = n - 16;
            for (int i = 0; i < 16; i++) noise[tail + i] = rng.NextUniform();
            BoxMuller(noise, tail);
        }
        for (int i = 0; i < n; i++) x[i] += DitherDeviation * noise[i];
    }

    private static void BoxMuller(float[] values, int at)
    {
        for (int i = 0; i < 8; i++)
        {
            float radius = MathF.Sqrt(-2f * MathF.Log(1f - values[at + i]));
            float theta = 6.2831853071795864769f * values[at + i + 8];
            values[at + i] = radius * MathF.Cos(theta);
            values[at + i + 8] = radius * MathF.Sin(theta);
        }
    }
}

/// <summary>The 32-bit Mersenne twister (std::mt19937), with the reference's uniform draw: the low 24 bits over 2^24.</summary>
internal sealed class MersenneTwister
{
    private const int N = 624, M = 397;
    private readonly uint[] _state = new uint[N];
    private int _index = N;

    public MersenneTwister(uint seed)
    {
        _state[0] = seed;
        for (int i = 1; i < N; i++)
            _state[i] = 1812433253u * (_state[i - 1] ^ (_state[i - 1] >> 30)) + (uint)i;
    }

    public uint NextUInt32()
    {
        if (_index >= N)
        {
            for (int i = 0; i < N; i++)
            {
                uint y = (_state[i] & 0x80000000u) | (_state[(i + 1) % N] & 0x7fffffffu);
                _state[i] = _state[(i + M) % N] ^ (y >> 1) ^ ((y & 1) != 0 ? 0x9908b0dfu : 0u);
            }
            _index = 0;
        }
        uint value = _state[_index++];
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680u;
        value ^= (value << 15) & 0xefc60000u;
        value ^= value >> 18;
        return value;
    }

    public float NextUniform() => (float)(NextUInt32() & 0xffffffu) * (1f / 16777216f);
}
