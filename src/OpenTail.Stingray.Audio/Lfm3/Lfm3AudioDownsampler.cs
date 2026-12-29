using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>Internal CPU downsampler for the LFM3 audio encoder.</summary>
internal sealed unsafe class Lfm3AudioDownsampler : IDisposable
{
    private const int Channels = 256;
    private readonly GgufModel _model;
    private readonly bool _ownsModel;
    private readonly float[][] _kernels = new float[5][];
    private readonly float[][] _biases = new float[5][];
    private readonly VisionTensorRef _projection;
    private readonly float[] _projectionBias;

    private Lfm3AudioDownsampler(GgufModel model, bool ownsModel)
    {
        _model = model;
        _ownsModel = ownsModel;
        if (model.GetMetadata("clip.audio.projector_type", "") != "lfm3a" ||
            !model.GetMetadata("clip.has_audio_encoder", false) ||
            model.GetMetadata("clip.audio.num_mel_bins", 0) != Lfm3MelExtractor.MelBins)
            throw new NotSupportedException("An LFM3 audio projector with 128 mel bins is required.");

        _kernels[0] = Read("a.conv1d.0.weight", [3, 3, 1, Channels]);
        _biases[0] = Read("a.conv1d.0.bias", [1, 1, Channels]);
        _kernels[1] = Read("a.conv1d.2.weight", [3, 3, 1, Channels]);
        _biases[1] = Read("a.conv1d.2.bias", [1, 1, Channels]);
        _kernels[2] = Read("a.conv1d.3.weight", [1, 1, Channels, Channels]);
        _biases[2] = Read("a.conv1d.3.bias", [1, 1, Channels]);
        _kernels[3] = Read("a.conv1d.5.weight", [3, 3, 1, Channels]);
        _biases[3] = Read("a.conv1d.5.bias", [1, 1, Channels]);
        _kernels[4] = Read("a.conv1d.6.weight", [1, 1, Channels, Channels]);
        _biases[4] = Read("a.conv1d.6.bias", [1, 1, Channels]);
        _projection = Require("a.pre_encode.out.weight", DType.Q8_0, [4096, 768]);
        _projectionBias = Read("a.pre_encode.out.bias", [768]);
    }

    internal static Lfm3AudioDownsampler Open(string path)
    {
        var model = GgufModel.Open(path);
        try { return new Lfm3AudioDownsampler(model, ownsModel: true); }
        catch { model.Dispose(); throw; }
    }

    /// <summary>Borrow the encoder's mapping. The caller retains ownership of the model.</summary>
    internal static Lfm3AudioDownsampler FromModel(GgufModel model) => new(model, ownsModel: false);

    private VisionTensorRef Require(string name, DType dtype, long[] shape)
    {
        var tensor = VisionOps.GetTensor(_model, name);
        if (!tensor.IsValid || tensor.Info.DType != dtype || !tensor.Info.Dimensions.SequenceEqual(shape))
            throw new InvalidDataException($"LFM3 audio tensor '{name}' has an unexpected type or shape.");
        return tensor;
    }

    private float[] Read(string name, long[] shape) =>
        VisionOps.DequantizeToFloat32(Require(name, DType.Float32, shape));

    /// <summary>Convert [mel, time] features to contiguous 768-wide rows.</summary>
    internal float[] Forward(float[] mel, int frames, out int rows)
    {
        if (frames <= 0 || mel.Length != checked(frames * Lfm3MelExtractor.MelBins))
            throw new ArgumentException("Invalid LFM3 mel shape.", nameof(mel));
        var input = new float[mel.Length];
        for (int t = 0; t < frames; t++)
        for (int f = 0; f < 128; f++)
            input[t * 128 + f] = mel[f * frames + t];
        int time = frames, freq = 128;
        input = ConvStride2(input, ref time, ref freq, 1, Channels, _kernels[0], _biases[0], false);
        input = ConvStride2(input, ref time, ref freq, Channels, Channels, _kernels[1], _biases[1], true);
        input = Pointwise(input, time, freq, _kernels[2], _biases[2]);
        input = ConvStride2(input, ref time, ref freq, Channels, Channels, _kernels[3], _biases[3], true);
        input = Pointwise(input, time, freq, _kernels[4], _biases[4]);
        rows = time;
        var flat = new float[input.Length];
        for (int t = 0; t < time; t++)
        for (int c = 0; c < Channels; c++)
        for (int f = 0; f < freq; f++)
            flat[t * 4096 + c * freq + f] = input[(t * freq + f) * Channels + c];
        var output = new float[checked(time * 768)];
        fixed (float* bias = _projectionBias)
            VisionOps.MatVecAny(flat, _projection, bias, time, 4096, 768, output, MidpointRounding.ToEven);
        return output;
    }

    internal static float[] ConvStride2(float[] input, ref int time, ref int freq, int inChannels,
        int outChannels, float[] kernel, float[] bias, bool depthwise)
    {
        int oldTime = time, oldFreq = freq;
        int newTime = (time + 1) / 2, newFreq = (freq + 1) / 2;
        var output = new float[checked(newTime * newFreq * outChannels)];
        Parallel.For(0, newTime, t =>
        {
            for (int f = 0; f < newFreq; f++)
            for (int c = 0; c < outChannels; c++)
            {
                float sum = bias[c];
                for (int ky = 0; ky < 3; ky++)
                for (int kx = 0; kx < 3; kx++)
                {
                    int it = 2 * t + ky - 1, ix = 2 * f + kx - 1;
                    if ((uint)it >= (uint)oldTime || (uint)ix >= (uint)oldFreq) continue;
                    int first = (it * oldFreq + ix) * inChannels;
                    // GGUF stores time as the contiguous kernel axis, followed by frequency.
                    if (depthwise) sum += input[first + c] * kernel[c * 9 + kx * 3 + ky];
                    else
                        for (int ic = 0; ic < inChannels; ic++)
                            sum += input[first + ic] * kernel[(c * inChannels + ic) * 9 + kx * 3 + ky];
                }
                output[(t * newFreq + f) * outChannels + c] = sum;
            }
        });
        if (inChannels == 1) Silu(output);
        time = newTime;
        freq = newFreq;
        return output;
    }

    private static float[] Pointwise(float[] input, int time, int freq, float[] kernel, float[] bias)
    {
        var output = new float[input.Length];
        fixed (float* w = kernel)
        fixed (float* b = bias)
            VisionOps.MatVecAny(input, (byte*)w, DType.Float32, b, time * freq, Channels, Channels, output);
        Silu(output);
        return output;
    }

    private static void Silu(float[] values)
    {
        for (int i = 0; i < values.Length; i++) values[i] /= 1f + MathF.Exp(-values[i]);
    }

    public void Dispose()
    {
        if (_ownsModel) _model.Dispose();
    }
}
