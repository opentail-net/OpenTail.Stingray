using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.CosyVoice;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Chatterbox;

/// <summary>
/// Chatterbox's voice encoder (<c>ve.safetensors</c>, the maker's <c>voice_encoder.py</c>): speech to a vector of 256 values that says whose
/// voice it is. Three LSTM layers hear 1.6 seconds at a time, a new stretch every 0.77 seconds, and the vector is the mean over all stretches.
/// </summary>
internal static class ChatterboxVoiceEncoder
{
    private const int Window = 160, Step = 77, Bands = 40, Width = 256, Layers = 3; // 77 frames: the maker's 1.3 stretches a second
    private const double LeastCovered = 0.8; // a last stretch counts if the clip fills this much of it

    private static readonly Lazy<float[][]> s_bands = new(() => CosyVoiceMelExtractor.BuildMelBasis(16000, CosyVoiceSpeechTokenizer.Nfft, Bands, 0, 8000));

    public static float[] Speaker(string path, ReadOnlySpan<float> pcm16k)
    {
        ReadOnlySpan<float> sound = pcm16k[Loud(pcm16k)];
        int frames = 1 + sound.Length / CosyVoiceSpeechTokenizer.HopLength;
        float[] energies = CosyVoiceSpeechTokenizer.MelEnergies(sound, frames, s_bands.Value);

        int count = Stretches(frames);
        var stretches = new float[count][];
        for (int s = 0; s < count; s++)
        {
            stretches[s] = new float[Window * Bands]; // silence where the clip has ended
            for (int f = 0; f < Window && s * Step + f < frames; f++)
                for (int b = 0; b < Bands; b++) stretches[s][f * Bands + b] = energies[b * frames + s * Step + f];
        }

        using var file = SafetensorsLoader.Open(path);
        for (int layer = 0; layer < Layers; layer++)
        {
            float[] Part(string name) => file.ReadF32($"lstm.{name}_l{layer}");
            float[] ih = Part("weight_ih"), hh = Part("weight_hh"), biasIh = Part("bias_ih"), biasHh = Part("bias_hh");
            for (int s = 0; s < count; s++) stretches[s] = LstmKernels.Layer(stretches[s], ih, hh, biasIh, biasHh, Window, layer == 0 ? Bands : Width, Width);
        }
        float[] weight = file.ReadF32("proj.weight"), bias = file.ReadF32("proj.bias"), speaker = new float[Width];
        foreach (float[] stretch in stretches)
        {
            float[] one = DenseKernels.Linear(stretch[^Width..], weight, bias, Width, Width);
            TensorPrimitives.Max(one, 0f, one);
            TensorPrimitives.Divide(one, TensorPrimitives.Norm<float>(one), one);
            TensorPrimitives.Add(speaker, one, speaker);
        }
        TensorPrimitives.Divide(speaker, TensorPrimitives.Norm<float>(speaker), speaker);
        return speaker;
    }

    /// <summary>How many stretches a clip of so many frames gives.</summary>
    internal static int Stretches(int frames)
    {
        (int count, int rest) = Math.DivRem(Math.Max(frames - Window + Step, 0), Step);
        return count == 0 || (rest + Window - Step) / (double)Window >= LeastCovered ? count + 1 : count;
    }

    /// <summary>The clip without the quiet before and after: what is more than 20 dB below its loudest 128 ms (librosa's <c>effects.trim</c>).</summary>
    internal static Range Loud(ReadOnlySpan<float> x)
    {
        const int frame = 2048, hop = 512;
        const double least = 1e-10;
        var power = new double[1 + x.Length / hop];
        for (int i = 0; i < power.Length; i++)
        {
            int from = Math.Max(0, i * hop - frame / 2), to = Math.Min(x.Length, i * hop + frame / 2);
            power[i] = Math.Max(least, TensorPrimitives.SumOfSquares(x[from..to]) / (double)frame);
        }
        double limit = 0.01 * power.Max();
        int first = Array.FindIndex(power, p => p > limit), last = Array.FindLastIndex(power, p => p > limit);
        return (first * hop)..Math.Min(x.Length, (last + 1) * hop);
    }
}
