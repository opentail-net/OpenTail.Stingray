namespace OpenTail.Stingray.Audio.Supertonic;

/// <summary>Reads the weights of Supertonic 3 from audio.cpp's packed file, which keeps the names of the makers' ONNX files. Everything is copied, so the file can be closed afterwards.</summary>
internal sealed class SupertonicWeights(GgufModel model)
{
    /// <summary>After so many bytes the part of the file that was read leaves the memory again, so that loading does not take twice the room of the model.</summary>
    private const long KeepMapped = 32 << 20;

    private readonly AudioCppPackedTensorSource _file = new(model);
    private long _mapped;

    /// <summary>The filters in the text, duration and flow networks see two rows to each side, times the dilation.</summary>
    private const int Kernel = 5;
    public const float Eps = 1e-6f;

    public float[] Values(string name, int count)
    {
        float[] values = _file.GetTensor("weights/" + name);
        return values.Length == count ? values : throw new InvalidDataException($"Supertonic: '{name}' has {values.Length} values instead of {count}.");
    }

    /// <summary>A linear layer, [out, in].</summary>
    public PackedLinearF32 Linear(string name, int outDim, int inDim, bool bias = true) => Pack(name + ".weight", bias ? Values(name + ".bias", outDim) : null, outDim, inDim, turned: false);

    /// <summary>A linear layer that the file has as [in, out].</summary>
    public PackedLinearF32 Turned(string name, int outDim, int inDim) => Pack(name + ".linear.weight", Values(name + ".linear.bias", outDim), outDim, inDim, turned: true);

    private PackedLinearF32 Pack(string name, float[]? bias, int outDim, int inDim, bool turned)
    {
        var place = _file.GetRawInfo("weights/" + name);
        if (place.ElementCount != (long)outDim * inDim) throw new InvalidDataException($"Supertonic: '{name}' has {place.ElementCount} values instead of {outDim} x {inDim}.");
        if (place.DType != DType.Float32) return PackedLinearF32.From(_file.GetTensor("weights/" + name), bias, outDim, inDim, turned);
        var layer = PackedLinearF32.From(MemoryMarshal.Cast<byte, float>(model.GetTensorData(place)), bias, outDim, inDim, turned);
        if ((_mapped += 4 * place.ElementCount) > KeepMapped)
        {
            model.ReleasePages();
            _mapped = 0;
        }
        return layer;
    }

    public (float[] Scale, float[] Bias) Norm(string name, int dim) => (Values(name + ".norm.weight", dim), Values(name + ".norm.bias", dim));

    /// <summary>ConvNeXt layers, one for each of <paramref name="dilations"/>. The ends of a text or a sound are repeated, as the makers do.</summary>
    public ConvNextBlock[] Blocks(string name, int dim, int[] dilations, int kernel = Kernel, string filter = ".dwconv", bool looksAhead = true) => [.. dilations.Select((dilation, i) =>
    {
        string block = $"{name}.convnext.{i}";
        var (scale, bias) = Norm(block + ".norm", dim);
        PackedLinearF32 up = Linear(block + ".pwconv1", 4 * dim, dim, bias: false), down = Linear(block + ".pwconv2", dim, 4 * dim, bias: false);
        return new ConvNextBlock(new(Values($"{block}{filter}.weight", dim * kernel), Values($"{block}{filter}.bias", dim), scale, bias, Values(block + ".pwconv1.bias", 4 * dim),
            Values(block + ".pwconv2.bias", dim), Values(block + ".gamma", dim)), (x, y, rows) => up.Forward(x, y, rows), (x, y, rows) => down.Forward(x, y, rows), dilation, looksAhead, repeatEdge: true);
    })];

    public static float[] Apply(PackedLinearF32 layer, float[] x, int rows)
    {
        var y = new float[rows * layer.OutDim];
        layer.Forward(x, y, rows);
        return y;
    }

    /// <summary>The memory that ConvNeXt layers write to in between, made once for a piece.</summary>
    internal sealed class Room(int rows, int dim)
    {
        public readonly float[] Filtered = new float[rows * dim], Wide = new float[rows * 4 * dim], Result = new float[rows * dim];
    }
}

/// <summary>A layer in which rows ask a fixed memory: of the voice, or of the text. Scores are divided by 16, whatever the size of a head.</summary>
internal sealed class SupertonicAttention(SupertonicWeights weights, string name, int dim, int memoryDim, int units, int heads)
{
    /// <summary>What a voice or a text has to say to this layer. It stays the same for all steps.</summary>
    internal sealed record Memory(float[] Keys, float[] Values, int Rows);

    private readonly PackedLinearF32 _query = weights.Turned(name + ".W_query", units, dim), _key = weights.Turned(name + ".W_key", units, memoryDim),
        _value = weights.Turned(name + ".W_value", units, memoryDim), _output = weights.Turned(name + ".out_fc", dim, units);

    public int HeadDim => units / heads;

    /// <summary>The memory of a voice: its keys are bent by tanh.</summary>
    public Memory OfVoice(float[] keys, float[] values, int rows)
    {
        float[] k = SupertonicWeights.Apply(_key, keys, rows);
        for (int i = 0; i < k.Length; i++) k[i] = MathF.Tanh(k[i]);
        return new(k, SupertonicWeights.Apply(_value, values, rows), rows);
    }

    /// <summary>The memory of a text: its keys are turned by their place.</summary>
    public Memory OfText(float[] text, int rows, in CodecTransformerKernels.Rope places)
    {
        float[] k = SupertonicWeights.Apply(_key, text, rows);
        places.Apply(k, rows, heads);
        return new(k, SupertonicWeights.Apply(_value, text, rows), rows);
    }

    /// <summary>The answer to a memory that says the same <paramref name="value"/> everywhere: whatever the weights, it is that value.</summary>
    public float[] AnswerOf(float[] value) => SupertonicWeights.Apply(_output, SupertonicWeights.Apply(_value, value, 1), 1);

    /// <summary>The questions of the first <paramref name="rows"/> rows.</summary>
    public void Question(float[] x, float[] questions, int rows) => _query.Forward(x, questions, rows);

    public void Turn(float[] questions, int rows, in CodecTransformerKernels.Rope places) => places.Apply(questions, rows, heads);

    /// <summary>Answers <paramref name="rows"/> questions from row <paramref name="first"/> on, before the output layer.</summary>
    public void Look(float[] questions, int first, int rows, Memory memory, float[] seen) =>
        PackedAttention.Run(questions.AsSpan(first * units, rows * units), memory.Keys, memory.Values, seen.AsSpan(first * units, rows * units), rows, memory.Rows, heads, HeadDim, scale: 1f / 16);

    public void Answer(float[] seen, float[] result, int rows) => _output.Forward(seen, result, rows);

    /// <summary>x + the answers to x, for one memory.</summary>
    public float[] Ask(float[] x, int rows, Memory memory, float[] addTo)
    {
        float[] questions = SupertonicWeights.Apply(_query, x, rows), seen = new float[questions.Length], result = new float[x.Length];
        Look(questions, 0, rows, memory, seen);
        Answer(seen, result, rows);
        TensorPrimitives.Add(result, addTo, result);
        return result;
    }
}
