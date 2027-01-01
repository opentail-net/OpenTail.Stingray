using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.Whisper;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Audio.Vad;

/// <summary>
/// Smart Turn v3 (Pipecat): hears from the last 8 seconds whether someone has finished speaking or only pauses, from the words and their melody. It is the encoder of Whisper tiny with a head
/// that weighs the times and gives one probability. Ask it when a voice detector notices a pause.
/// </summary>
public sealed class SmartTurn
{
    public const int SampleRate = 16000;
    private const int Samples = 8 * SampleRate, Times = 400, Width = 384;
    private const string FileName = "smart-turn-v3.2-f32.gguf";

    private readonly WhisperEncoder _encoder;
    private readonly WhisperMelExtractor _mel = new();
    private readonly PackedLinearF32 _score1, _score2, _judge1, _judge2, _judge3;
    private readonly float[] _normWeight, _normBias;
    private readonly Lock _one = new(); // the encoder works in buffers of its own

    private SmartTurn(AudioCppPackedTensorSource file)
    {
        float[] Read(string name) => file.GetTensor("weights/" + name);
        PackedLinearF32 Layer(string name)
        {
            float[] weight = Read($"head.{name}.weight"), bias = Read($"head.{name}.bias");
            return new(weight, bias, bias.Length, weight.Length / bias.Length);
        }
        var config = WhisperConfig.Tiny with { AudioCtx = Times };
        _encoder = new(config, new(config.AudioLayer, Read, (name, outputs, inputs) => WhisperLinearWeight.FromArray(Read(name), outputs, inputs)));
        (_score1, _score2) = (Layer("pool.0"), Layer("pool.2"));
        (_judge1, _judge2, _judge3) = (Layer("classifier.0"), Layer("classifier.4"), Layer("classifier.6"));
        (_normWeight, _normBias) = (Read("head.classifier.1.weight"), Read("head.classifier.1.bias"));
    }

    public static SmartTurn Load(string path)
    {
        using var file = GgufModel.Open(path);
        return new(new AudioCppPackedTensorSource(file));
    }

    /// <summary>The model from <c>STINGRAY_SMART_TURN_PATH</c> or a models folder, or null when it is not on this computer.</summary>
    public static SmartTurn? TryLoadDefault()
    {
        string? named = Environment.GetEnvironmentVariable("STINGRAY_SMART_TURN_PATH");
        string? path = !string.IsNullOrEmpty(named) && File.Exists(named) ? named : ModelLocator.FindDeep(FileName);
        return path is null ? null : Load(path);
    }

    /// <summary>How likely it is that the speaker has finished, from 0 to 1; the makers take more than 0.5 as yes. Only the last 8 seconds count.</summary>
    public float Finished(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty) throw new ArgumentException("There is no sound to judge.", nameof(samples));
        var heard = new float[Samples]; // silence comes before a short turn, not after it
        if (samples.Length > Samples) samples = samples[^Samples..];
        samples.CopyTo(heard.AsSpan(Samples - samples.Length));
        double mean = 0, spread = 0;
        foreach (float value in heard) mean += value;
        mean /= Samples;
        foreach (float value in heard) spread += (value - mean) * (value - mean);
        TensorPrimitives.Subtract(heard, (float)mean, heard);
        TensorPrimitives.Multiply(heard, 1f / MathF.Sqrt((float)(spread / Samples) + 1e-7f), heard);

        lock (_one)
        {
            float[] times = _encoder.Forward(_mel.ExtractMel(heard, padTo30Seconds: false), Times * 2);
            float[] inner = new float[Times * _score1.OutDim], weights = new float[Times];
            _score1.Forward(times, inner, Times);
            TensorPrimitives.Tanh(inner, inner);
            _score2.Forward(inner, weights, Times);
            TensorPrimitives.Subtract(weights, TensorPrimitives.Max(weights), weights);
            TensorPrimitives.SoftMax(weights, weights);
            var whole = new float[Width];
            for (int t = 0; t < Times; t++) TensorPrimitives.MultiplyAdd(times.AsSpan(t * Width, Width), weights[t], whole, whole);

            float[] wide = new float[_judge1.OutDim], narrow = new float[_judge2.OutDim], answer = new float[1];
            _judge1.Forward(whole, wide, 1);
            wide = DenseKernels.LayerNorm(wide, _normWeight, _normBias);
            ErfGelu.InPlace(wide);
            _judge2.Forward(wide, narrow, 1);
            ErfGelu.InPlace(narrow);
            _judge3.Forward(narrow, answer, 1);
            return 1f / (1f + MathF.Exp(-answer[0]));
        }
    }
}
