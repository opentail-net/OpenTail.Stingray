namespace OpenTail.Stingray.Audio.Zonos;

/// <summary>
/// Codes to sound for ZONOS3 Mini, from <c>zac-keep2.gguf</c> (452 MB): ten codes a frame, 15 frames a second, become 44.1 kHz. Five transformer stages double the rate four times; then two
/// heads write the spectrum of the same sound, one with a short window and one with a long, and a filter of 127 taps makes one sound of both. After audio.cpp's
/// <c>zonos3/shared/codec_decoder.cpp</c>, for a whole piece at once.
/// </summary>
internal sealed class ZonosDecoder
{
    public const int SampleRate = 44100, SamplesPerFrame = 2940;
    private const int RowsPerFrame = 16, InnerRate = 44160, Hop = 184, Dim = 768, Latent = 1024, Wide = 2048, Taps = 7, MixerTaps = 127;
    private const float Eps = 1e-5f, ConvEps = 1e-6f, LoudestLog = 4.605170249938965f;
    private static readonly int[] Windows = [736, 2208];
    private static readonly (int In, int Out, int Width, int Heads, int Context, int Patch)[] Shapes =
        [(1024, 1280, 1280, 20, 150, 2), (640, 768, 768, 12, 300, 2), (384, 768, 768, 12, 480, 2), (384, 768, 768, 12, 480, 2), (384, 0, 768, 12, 480, 1)];

    private sealed record Stage(DenseMatrix In, CodecTransformerKernels.GeluLayerWeights[] Layers, DenseMatrix? Out);

    private readonly GgufModel _file;
    private readonly DenseMatrix _first;
    private readonly DenseMatrix[] _others;
    private readonly float[] _firstBias, _otherBias, _firstOutBias, _headNorm, _headNormBias, _mixer;
    private readonly ConvNextBlock[] _firstBlocks, _headBlocks;
    private readonly DenseMatrix _firstOut;
    private readonly Stage[] _stages;
    private readonly (DenseMatrix Weight, float[] Bias)[] _spectra;

    public ZonosDecoder(GgufModel file)
    {
        _file = file;
        if (file.GetMetadata("general.architecture", "") != "mossdual_istft") throw new InvalidDataException("Not ZONOS3 Mini's decoder: this needs zac-keep2.gguf.");
        _first = Matrix("sem.table", ZonosWeights.CodebookSize, Dim);
        _firstBias = Values("sem.bias", Dim);
        _others = [.. Enumerable.Range(0, ZonosWeights.Codebooks - 1).Select(c => Matrix($"res.{c}.table", ZonosWeights.CodebookSize, Latent))];
        _otherBias = Values("res.bias", Latent);
        _firstBlocks = [.. Enumerable.Range(0, 4).Select(i => ReadBlock($"sem_head.{i}."))];
        _firstOut = Matrix("sem_head.out.weight", Latent, Dim);
        _firstOutBias = Values("sem_head.out.bias", Latent);
        _stages = [.. Shapes.Select((shape, i) => new Stage(Matrix($"stage.{i}.in.weight", shape.Width, shape.In), [ReadLayer($"stage.{i}.l0.", shape.Width), ReadLayer($"stage.{i}.l1.", shape.Width)],
            shape.Out == 0 ? null : Matrix($"stage.{i}.out.weight", shape.Out, shape.Width)))];
        _headBlocks = [.. Enumerable.Range(0, 8).Select(i => ReadBlock($"head.{i}."))];
        _headNorm = Values("head.norm.weight", Dim);
        _headNormBias = Values("head.norm.bias", Dim);
        _spectra = [.. Windows.Select((n, i) => (Matrix($"head.out.{i}.weight", n + 2, Dim), Values($"head.out.{i}.bias", n + 2)))];
        _mixer = Values("head.mixer.weight", 2 * MixerTaps);
    }

    /// <summary>The sound of <paramref name="codes"/>, [frame, codebook].</summary>
    public float[] Decode(ReadOnlySpan<int> codes)
    {
        int frames = codes.Length / ZonosWeights.Codebooks;
        if (frames == 0) return [];
        var room = new CodecTransformerKernels.Room(frames * RowsPerFrame * Dim, frames * RowsPerFrame * 4 * Dim); // the last stage needs the most
        float[] first = new float[frames * Dim], others = new float[frames * Latent];
        for (int f = 0; f < frames; f++)
        {
            TensorPrimitives.Add(_first.Row(codes[f * ZonosWeights.Codebooks]), _firstBias, first.AsSpan(f * Dim, Dim));
            var row = others.AsSpan(f * Latent, Latent);
            _otherBias.CopyTo(row);
            for (int c = 1; c < ZonosWeights.Codebooks; c++) TensorPrimitives.Add(row, _others[c - 1].Row(codes[f * ZonosWeights.Codebooks + c]), row);
        }
        Apply(_firstBlocks, first, frames, room);
        float[] x = Linear(first, _firstOut, _firstOutBias, frames);
        TensorPrimitives.Add(x, others, x);

        int rows = frames;
        foreach (var (stage, shape) in _stages.Zip(Shapes))
        {
            x = CodecTransformerKernels.Linear(x, stage.In, rows);
            var rope = new CodecTransformerKernels.Rope(rows, shape.Width / shape.Heads, 10000f, interleaved: true);
            foreach (var layer in stage.Layers) CodecTransformerKernels.GeluLayer(x, rows, layer, shape.Heads, shape.Width / shape.Heads, shape.Context, Eps, rope, room);
            if (stage.Out is not null) x = CodecTransformerKernels.Linear(x, stage.Out, rows);
            if (shape.Patch > 1) x = MossTts.MossTtsAudioCodecDecoder.PatchUpsample(x, shape.Out, shape.Patch);
            rows *= shape.Patch;
        }
        Apply(_headBlocks, x, rows, room);
        var normed = new float[x.Length];
        RowKernels.LayerNormRows(x, normed, rows, Dim, _headNorm, _headNormBias, ConvEps);

        int samples = rows * Hop;
        var sound = new float[samples];
        for (int i = 0; i < Windows.Length; i++) Mix(Synthesise(Linear(normed, _spectra[i].Weight, _spectra[i].Bias, rows), rows, Windows[i]), _mixer.AsSpan(i * MixerTaps, MixerTaps), sound);
        return AudioResampler.Resample(sound, InnerRate, SampleRate, quality: ResampleQuality.Torchaudio);
    }

    /// <summary>Each row holds the logarithms of the strengths and then the angles of one column of the spectrum.</summary>
    private static float[] Synthesise(float[] spectrum, int rows, int window)
    {
        int bins = window / 2 + 1;
        float[] real = new float[rows * bins], imaginary = new float[rows * bins], sound = new float[rows * Hop];
        Parallel.For(0, rows, r =>
        {
            Span<float> strength = spectrum.AsSpan(r * 2 * bins, bins), angle = spectrum.AsSpan((r * 2 + 1) * bins, bins), re = real.AsSpan(r * bins, bins), im = imaginary.AsSpan(r * bins, bins);
            TensorPrimitives.Min(strength, LoudestLog, strength);
            TensorPrimitives.Exp(strength, strength);
            TensorPrimitives.SinCos(angle, im, re);
            TensorPrimitives.Multiply(re, strength, re);
            TensorPrimitives.Multiply(im, strength, im);
            im[0] = im[^1] = 0f;
        });
        SpectralKernels.InverseStft(real, imaginary, rows, window, Hop, skip: window / 2, sound);
        return sound;
    }

    /// <summary>output += input filtered by <paramref name="taps"/>, whose middle one meets the sample itself.</summary>
    private static void Mix(float[] input, ReadOnlySpan<float> taps, float[] output)
    {
        for (int tap = 0; tap < taps.Length; tap++)
        {
            int shift = tap - taps.Length / 2, from = Math.Max(0, -shift), count = input.Length - Math.Abs(shift);
            if (count > 0) TensorPrimitives.MultiplyAdd(input.AsSpan(from + shift, count), taps[tap], output.AsSpan(from, count), output.AsSpan(from, count));
        }
    }

    private static void Apply(ConvNextBlock[] blocks, float[] x, int rows, CodecTransformerKernels.Room room)
    {
        foreach (var block in blocks) block.Apply(x, rows, room.Normed, room.Wide, room.Result);
    }

    private static float[] Linear(float[] x, DenseMatrix weight, float[] bias, int rows)
    {
        float[] y = CodecTransformerKernels.Linear(x, weight, rows);
        SimdKernels.ParallelForCapped(0, rows, r => TensorPrimitives.Add(y.AsSpan(r * bias.Length, bias.Length), bias, y.AsSpan(r * bias.Length, bias.Length)));
        return y;
    }

    private ConvNextBlock ReadBlock(string name)
    {
        DenseMatrix up = Matrix(name + "pw1.weight", Wide, Dim), down = Matrix(name + "pw2.weight", Dim, Wide);
        return new(new(Values(name + "dw.weight", Dim * Taps), Values(name + "dw.bias", Dim), Values(name + "norm.weight", Dim), Values(name + "norm.bias", Dim), Values(name + "pw1.bias", Wide),
            Values(name + "pw2.bias", Dim), Scale: null), (x, y, rows) => up.ApplyRows(x, y, rows), (x, y, rows) => down.ApplyRows(x, y, rows));
    }

    private CodecTransformerKernels.GeluLayerWeights ReadLayer(string name, int width) => new(Values(name + "norm1.weight", width), Values(name + "norm1.bias", width),
        Matrix(name + "qkv.weight", 3 * width, width), Matrix(name + "wo.weight", width, width), Values(name + "attn_scale", width), Values(name + "norm2.weight", width), Values(name + "norm2.bias", width),
        Matrix(name + "ffn1.weight", 4 * width, width), Matrix(name + "ffn2.weight", width, 4 * width), Values(name + "ffn_scale", width));

    private DenseMatrix Matrix(string name, int outDim, int inDim) => DenseMatrix.FromFile(_file, name, outDim, inDim, DensePrecision.F16);

    private float[] Values(string name, int count) => ZonosWeights.ReadValues(_file, name, count);
}
