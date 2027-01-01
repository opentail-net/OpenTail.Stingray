namespace OpenTail.Stingray.Audio.Supertonic;

/// <summary>
/// Turns the numbers of the flow network into sound of 44.1 kHz. Each of its rows holds six short frames of 24 values; ten ConvNeXt layers that look back only, and a last layer writes the 512
/// samples of each frame directly. Checked against the makers' <c>vocoder.onnx</c>.
/// </summary>
internal sealed class SupertonicVocoder
{
    public const int SampleRate = 44100, FramesPerRow = 6, SamplesPerFrame = 512, SamplesPerRow = FramesPerRow * SamplesPerFrame;
    private const int Values = SupertonicFlow.Latent / FramesPerRow, Dim = 512, Wide = 2048, Kernel = 7, HeadKernel = 3;

    private readonly float[] _mean, _deviation, _scale, _bias;
    private readonly PackedLinearF32 _in, _head, _out;
    private readonly ConvNextBlock[] _blocks;
    private readonly float _slope;

    public SupertonicVocoder(SupertonicWeights weights)
    {
        const string Name = "vocoder.tts.", Decoder = Name + "ae.decoder.", Norm = Decoder + "final_norm.norm.";
        float scale = weights.Values(Name + "ttl.normalizer.scale", 1)[0];
        _mean = weights.Values(Name + "ae.latent_mean", Values);
        _deviation = [.. weights.Values(Name + "ae.latent_std", Values).Select(d => d / scale)];
        _in = Window(weights, Decoder + "embed.net", Dim, Values, Kernel);
        _blocks = weights.Blocks(Decoder.TrimEnd('.'), Dim, [1, 2, 4, 1, 2, 4, 1, 1, 1, 1], Kernel, ".dwconv.net", looksAhead: false);
        float[] mean = weights.Values(Norm + "running_mean", Dim), variance = weights.Values(Norm + "running_var", Dim);
        _scale = [.. weights.Values(Norm + "weight", Dim).Select((w, i) => w / MathF.Sqrt(variance[i] + 1e-5f))];
        _bias = [.. weights.Values(Norm + "bias", Dim).Select((b, i) => b - mean[i] * _scale[i])];
        _head = Window(weights, Decoder + "head.layer1.net", Wide, Dim, HeadKernel);
        _slope = weights.Values(Decoder + "head.act.weight", 1)[0];
        _out = weights.Linear(Decoder + "head.layer2", SamplesPerFrame, Wide, bias: false);
    }

    /// <summary>The sound of <paramref name="latent"/>, [row, 144].</summary>
    public float[] Decode(float[] latent)
    {
        int frames = latent.Length / SupertonicFlow.Latent * FramesPerRow;
        var x = new float[frames * Values];
        for (int i = 0; i < x.Length; i++)
        {
            int frame = i / Values, value = i % Values;
            x[i] = latent[frame / FramesPerRow * SupertonicFlow.Latent + value * FramesPerRow + frame % FramesPerRow] * _deviation[value] + _mean[value];
        }
        x = Apply(_in, x, frames, Values, Kernel);
        var room = new SupertonicWeights.Room(frames, Dim);
        foreach (var block in _blocks) block.Apply(x, frames, room.Filtered, room.Wide, room.Result);
        for (int f = 0; f < frames; f++) TensorPrimitives.MultiplyAdd(x.AsSpan(f * Dim, Dim), _scale, _bias, x.AsSpan(f * Dim, Dim));
        float[] wide = Apply(_head, x, frames, Dim, HeadKernel);
        for (int i = 0; i < wide.Length; i++) if (wide[i] < 0) wide[i] *= _slope;
        return SupertonicWeights.Apply(_out, wide, frames);
    }

    /// <summary>A filter of <paramref name="kernel"/> rows as one matrix over those rows side by side.</summary>
    private static PackedLinearF32 Window(SupertonicWeights weights, string name, int outDim, int inDim, int kernel)
    {
        float[] file = weights.Values(name + ".weight", outDim * inDim * kernel), rows = new float[file.Length]; // [out, in, tap]
        for (int i = 0; i < file.Length; i++) rows[i / (inDim * kernel) * inDim * kernel + i % kernel * inDim + i / kernel % inDim] = file[i];
        return new(rows, weights.Values(name + ".bias", outDim), outDim, inDim * kernel);
    }

    /// <summary>Each row sees itself and those before it; before the first stand copies of it.</summary>
    private static float[] Apply(PackedLinearF32 filter, float[] x, int rows, int dim, int kernel)
    {
        var windows = new float[rows * kernel * dim];
        for (int i = 0; i < rows * kernel; i++) x.AsSpan(Math.Max(0, i / kernel - kernel + 1 + i % kernel) * dim, dim).CopyTo(windows.AsSpan(i * dim));
        return SupertonicWeights.Apply(filter, windows, rows);
    }
}
