using OpenTail.Stingray.Audio.FunASR;

namespace OpenTail.Stingray.Audio.Zonos;

/// <summary>
/// 192 numbers that describe the voice of a clip, for ZONOS3 to copy, from <c>spk-encoder.gguf</c> (45 MB). Sixteen blocks, each a small picture network over the mel bands followed by one
/// transformer layer over time, then a weighted mean and spread over the whole clip. After audio.cpp's <c>zonos3/speaker_encoder.cpp</c> (MECT-B2).
/// </summary>
/// <remarks>All sound is [time, band, channel], so a row of 2560 values is one moment. Batch norms are folded into the weights before them.</remarks>
internal sealed class ZonosSpeakerEncoder
{
    private const int Features = 2560, Hidden = 64, Heads = 4, Experts = 4, Reach = 113, Embedding = ZonosWeights.SpeakerDim, Bands = FunAsrRealMelExtractor.NumMels, Seconds = 60;
    private const float NormEps = 1e-6f, LeastSpread = 1e-7f;

    /// <summary>Stage by stage: how many blocks, the channels they give, and how many picture layers each block has. From the second stage on the first block halves the bands, the others halve the time.</summary>
    private static readonly (int Blocks, int Channels, int Layers, int LastLayers)[] Shapes = [(2, 32, 3, 3), (4, 64, 3, 3), (5, 128, 3, 3), (3, 256, 3, 2)];

    /// <summary>A matrix with a bias; for the picture layers over the channels of one band.</summary>
    private sealed record Dense(DenseMatrix Weight, float[] Bias);

    /// <summary>A 3 x 3 filter in groups: output o takes in turn each of its group's inputs, and has nine weights for each. <see cref="Taps"/> is [input, band, time, output].</summary>
    private sealed record Grouped(int Outputs, int PerGroup, float[] Taps);

    private sealed record Picture(Grouped First, Dense FirstMix, Grouped Second, Dense SecondMix, Dense? Shortcut, int BandStep, int TimeStep);

    private sealed record Norm(float[] Weight, float[] Bias);

    private sealed record Block(Picture[] Pictures, Dense? Reduce, Dense In, Norm InNorm, float[] Position, float[] PositionBias, Dense PositionMix, Dense Query, Dense Key, Dense Value, Dense Output,
        Norm FirstNorm, DenseMatrix Gate, DenseMatrix Experts, Dense ExpertsOut, Norm SecondNorm, Dense Out, int TimeStep);

    private readonly GgufModel _file;
    private readonly DenseMatrix _head, _embedding;
    private readonly float[] _headBias, _share, _poolScale, _poolShift;
    private readonly Block[][] _stages;
    private readonly Dense _poolIn, _poolOut;

    public ZonosSpeakerEncoder(GgufModel file)
    {
        _file = file;
        if (file.GetMetadata("general.architecture", "") != "mect_spk" || file.GetMetadata("mect_spk.backbone", "") != "MECT_B2") throw new InvalidDataException("Not ZONOS3 Mini's speaker encoder: this needs spk-encoder.gguf.");
        var head = Folded("fe.head.conv", "fe.head.bn", 32, 9);
        (_head, _headBias) = (head.Weight, head.Bias);
        _stages = [.. Shapes.Select((shape, s) => Enumerable.Range(0, shape.Blocks).Select(b => ReadBlock($"fe.b{s + 1}.{b}.", shape.Channels, b > 0 ? shape.LastLayers : shape.Layers, b == 0 && s > 0 ? 2 : 1, b > 0 && s > 0 ? 2 : 1)).ToArray())];
        _share = Values("fe.dense_w");
        (_poolIn, _poolOut) = (Plain("pool.l1", 128), Plain("pool.l2", Features));
        (_poolScale, _poolShift) = (Values("bn.scale"), Values("bn.shift"));
        _embedding = Matrix("linear.weight", Embedding);
    }

    /// <summary>The voice of a clip of up to a minute; what comes after that is not heard.</summary>
    public float[] Embed(float[] samples, int sampleRate)
    {
        float[] heard = AudioResampler.Resample(samples, sampleRate, FunAsrRealMelExtractor.SampleRate, quality: ResampleQuality.Torchaudio);
        float[][] mel = new FunAsrRealMelExtractor().ExtractLogMel(heard.AsSpan(0, Math.Min(heard.Length, Seconds * FunAsrRealMelExtractor.SampleRate)));
        int rows = mel.Length;
        if (rows == 0) throw new ArgumentException("The reference clip is too short: ZONOS3 needs a few seconds of speech.");
        var mean = new float[Bands];
        foreach (float[] row in mel) TensorPrimitives.Add(mean, row, mean);
        TensorPrimitives.Divide(mean, rows, mean);

        // The nine neighbours of each band and moment, as rows for the first filter.
        var around = new float[rows * Bands * 9];
        for (int t = 0; t < rows; t++)
            for (int b = 0; b < Bands; b++)
                for (int db = 0; db < 3; db++)
                    for (int dt = 0; dt < 3; dt++)
                        if ((uint)(t + dt - 1) < (uint)rows && (uint)(b + db - 1) < Bands) around[(t * Bands + b) * 9 + db * 3 + dt] = mel[t + dt - 1][b + db - 1] - mean[b + db - 1];
        float[] x = Apply(new Dense(_head, _headBias), around), mixed = new float[x.Length];
        int bands = Bands;
        for (int s = 0; s < _stages.Length; s++)
        {
            foreach (var block in _stages[s]) (x, bands) = Run(block, x, rows, bands);
            ForRows(rows, r => TensorPrimitives.MultiplyAdd(x.AsSpan(r * Features, Features), _share.AsSpan(s * Features, Features), mixed.AsSpan(r * Features, Features), mixed.AsSpan(r * Features, Features)));
        }
        float[] pooled = Pool(mixed, rows);
        TensorPrimitives.MultiplyAdd(pooled, _poolScale, _poolShift, pooled);
        return _embedding.Apply(pooled);
    }

    /// <summary>For each of the features its mean and its spread over time, where the moments count as much as a small network says.</summary>
    private float[] Pool(float[] x, int rows)
    {
        float[] inner = Apply(_poolIn, x);
        TensorPrimitives.Tanh(inner, inner);
        float[] scores = Apply(_poolOut, inner), pooled = new float[2 * Features];
        Parallel.For(0, Features, f =>
        {
            var share = new float[rows];
            for (int r = 0; r < rows; r++) share[r] = scores[r * Features + f];
            RowKernels.SoftmaxInPlace(share);
            double mean = 0, squares = 0;
            for (int r = 0; r < rows; r++)
            {
                double value = x[r * Features + f];
                mean += share[r] * value;
                squares += share[r] * value * value;
            }
            (pooled[f], pooled[Features + f]) = ((float)mean, (float)Math.Sqrt(Math.Max(squares - mean * mean, LeastSpread)));
        });
        return pooled;
    }

    private static (float[] X, int Bands) Run(Block w, float[] x, int rows, int bands)
    {
        float[] y = x;
        int count = rows, height = bands;
        foreach (var picture in w.Pictures) (y, count, height) = Run(picture, y, count, height);
        if (w.Reduce is not null) y = Apply(w.Reduce, y);

        float[] h = Apply(w.In, y);
        Normalise(h, w.InNorm);
        var near = new float[h.Length];
        ForRows(count, r =>
        {
            var row = near.AsSpan(r * Hidden, Hidden);
            w.PositionBias.CopyTo(row);
            for (int at = Math.Max(0, r - Reach / 2); at <= Math.Min(count - 1, r + Reach / 2); at++)
                TensorPrimitives.MultiplyAdd(h.AsSpan(at * Hidden, Hidden), w.Position.AsSpan((at - r + Reach / 2) * Hidden, Hidden), row, row);
            ErfGelu.InPlace(row);
        });
        TensorPrimitives.Add(h, Apply(w.PositionMix, near), h);

        var seen = new float[h.Length];
        PackedAttention.Run(Apply(w.Query, h), Apply(w.Key, h), Apply(w.Value, h), seen, count, count, Heads, Hidden / Heads);
        TensorPrimitives.Add(h, Apply(w.Output, seen), h);
        Normalise(h, w.FirstNorm);

        float[] share = new float[count * Experts], thoughts = new float[count * Experts * Hidden], sum = new float[h.Length];
        w.Gate.ApplyRows(h, share, count);
        w.Experts.ApplyRows(h, thoughts, count);
        ForRows(count, r =>
        {
            Span<float> row = sum.AsSpan(r * Hidden, Hidden), parts = share.AsSpan(r * Experts, Experts), all = thoughts.AsSpan(r * Experts * Hidden, Experts * Hidden);
            RowKernels.SoftmaxInPlace(parts);
            SimdKernels.GeluInPlace(all);
            for (int e = 0; e < Experts; e++) TensorPrimitives.MultiplyAdd(all.Slice(e * Hidden, Hidden), parts[e], row, row);
            SimdKernels.GeluInPlace(row);
        });
        TensorPrimitives.Add(h, Apply(w.ExpertsOut, sum), h);
        Normalise(h, w.SecondNorm);

        float[] wide = Apply(w.Out, h), result = new float[x.Length];
        ForRows(rows, r =>
        {
            int from = r / w.TimeStep * Features;
            var row = result.AsSpan(r * Features, Features);
            TensorPrimitives.Add(wide.AsSpan(from, Features), y.AsSpan(from, Features), row);
            TensorPrimitives.Add(row, x.AsSpan(r * Features, Features), row);
        });
        return (result, height);
    }

    private static (float[] Y, int Rows, int Bands) Run(Picture w, float[] x, int rows, int bands)
    {
        var (y, outRows, outBands) = Filter(w.First, x, rows, bands, w.TimeStep, w.BandStep);
        y = Apply(w.FirstMix, y);
        TensorPrimitives.Max(y, 0f, y);
        y = Apply(w.SecondMix, Filter(w.Second, y, outRows, outBands, 1, 1).Y);
        TensorPrimitives.Max(y, 0f, y);
        if (w.Shortcut is null) TensorPrimitives.Add(y, x, y);
        else
        {
            int channels = w.Shortcut.Weight.InDim;
            float[] kept = x;
            if (outRows != rows || outBands != bands)
            {
                kept = new float[outRows * outBands * channels];
                for (int i = 0; i < outRows * outBands; i++) x.AsSpan((i / outBands * w.TimeStep * bands + i % outBands * w.BandStep) * channels, channels).CopyTo(kept.AsSpan(i * channels));
            }
            TensorPrimitives.Add(y, Apply(w.Shortcut, kept), y);
        }
        return (y, outRows, outBands);
    }

    private static (float[] Y, int Rows, int Bands) Filter(Grouped w, float[] x, int rows, int bands, int timeStep, int bandStep)
    {
        int outRows = (rows - 1) / timeStep + 1, outBands = (bands - 1) / bandStep + 1, inputs = x.Length / (rows * bands), perGroup = w.Outputs / (inputs / w.PerGroup);
        var y = new float[outRows * outBands * w.Outputs];
        bool direct = w.PerGroup == 1 && perGroup == 1;
        ForRows(outRows, r =>
        {
            Span<float> spread = stackalloc float[w.Outputs];
            for (int dt = 0; dt < 3; dt++)
            {
                int t = r * timeStep + dt - 1;
                if ((uint)t >= (uint)rows) continue;
                for (int b = 0; b < bands; b++)
                {
                    var from = x.AsSpan((t * bands + b) * inputs, inputs);
                    for (int input = 0; input < w.PerGroup; input++)
                    {
                        if (!direct) for (int o = 0; o < w.Outputs; o++) spread[o] = from[o / perGroup * w.PerGroup + input];
                        ReadOnlySpan<float> values = direct ? from : spread;
                        for (int db = 0; db < 3; db++)
                        {
                            int target = b + 1 - db; // the band whose filter's place db falls on band b
                            if (target < 0 || target % bandStep != 0 || target / bandStep >= outBands) continue;
                            var into = y.AsSpan((r * outBands + target / bandStep) * w.Outputs, w.Outputs);
                            TensorPrimitives.MultiplyAdd(values, w.Taps.AsSpan(((input * 3 + db) * 3 + dt) * w.Outputs, w.Outputs), into, into);
                        }
                    }
                }
            }
        });
        return (y, outRows, outBands);
    }

    private static float[] Apply(Dense w, float[] x)
    {
        int rows = x.Length / w.Weight.InDim, width = w.Weight.OutDim;
        var y = new float[rows * width];
        w.Weight.ApplyRows(x, y, rows);
        const int Piece = 256;
        SimdKernels.ParallelForCapped(0, (rows + Piece - 1) / Piece, p =>
        {
            for (int r = p * Piece; r < Math.Min(rows, (p + 1) * Piece); r++) TensorPrimitives.Add(y.AsSpan(r * width, width), w.Bias, y.AsSpan(r * width, width));
        });
        return y;
    }

    private static void Normalise(float[] x, Norm norm) => RowKernels.LayerNormRows(x, x, x.Length / Hidden, Hidden, norm.Weight, norm.Bias, NormEps);

    private static void ForRows(int rows, Action<int> row) => SimdKernels.ParallelForCapped(0, rows, row);

    private Block ReadBlock(string name, int channels, int layers, int bandStep, int timeStep)
    {
        var pictures = new Picture[layers];
        for (int i = 0; i < layers; i++)
        {
            string p = $"{name}cnn.{i}.";
            int width = Values(p + "pw1.bias").Length;
            pictures[i] = new(ReadFilter(p + "conv1", width), Folded(p + "pw1", p + "bn1", width, width), ReadFilter(p + "conv2", width), Folded(p + "pw2", p + "bn2", width, width),
                _file.FindTensor(p + "sc.weight") is { } shortcut ? Folded(p + "sc", p + "sc.bn", width, (int)(shortcut.ElementCount / width)) : null, i == 0 ? bandStep : 1, i == 0 ? timeStep : 1);
        }
        float[] scale = Values(name + "pos.bn.scale"), shift = Values(name + "pos.bn.shift"), taps = Values(name + "pos.dw.weight"), bias = Values(name + "pos.dw.bias"), position = new float[taps.Length];
        for (int i = 0; i < taps.Length; i++) position[i % Reach * Hidden + i / Reach] = taps[i] * scale[i / Reach];
        TensorPrimitives.MultiplyAdd(bias, scale, shift, bias);
        return new(pictures, _file.FindTensor(name + "reduce.weight") is { } reduce ? Folded(name + "reduce", name + "reduce.bn", channels, (int)(reduce.ElementCount / channels)) : null,
            Plain(name + "rproj", Hidden), ReadNorm(name + "rproj.ln"), position, bias, Plain(name + "pos.pw", Hidden), Plain(name + "attn.q", Hidden), Plain(name + "attn.k", Hidden), Plain(name + "attn.v", Hidden),
            Plain(name + "attn.o", Hidden), ReadNorm(name + "ln1"), Matrix(name + "moe.gate.weight", Experts), Matrix(name + "moe.experts.weight", Experts * Hidden), Plain(name + "ffn_out", Hidden), ReadNorm(name + "ln2"),
            Plain(name + "eproj", Features), timeStep);
    }

    private Grouped ReadFilter(string name, int outputs)
    {
        var parts = new List<float[]>();
        while (_file.FindTensor($"{name}.w{parts.Count}") is not null) parts.Add(Values($"{name}.w{parts.Count}"));
        var taps = new float[parts.Count * 9 * outputs];
        for (int input = 0; input < parts.Count; input++)
            for (int i = 0; i < 9 * outputs; i++) taps[(input * 9 + i % 9) * outputs + i / 9] = parts[input][i];
        return new(outputs, parts.Count, taps);
    }

    /// <summary>A layer and the batch norm after it as one layer.</summary>
    private Dense Folded(string name, string norm, int outDim, int inDim)
    {
        float[] weight = Values(name + ".weight"), scale = Values(norm + ".scale"), bias = Values(norm + ".shift");
        for (int o = 0; o < outDim; o++) TensorPrimitives.Multiply(weight.AsSpan(o * inDim, inDim), scale[o], weight.AsSpan(o * inDim, inDim));
        if (_file.FindTensor(name + ".bias") is not null) TensorPrimitives.MultiplyAdd(Values(name + ".bias"), scale, bias, bias);
        return new(DenseMatrix.Create(weight, outDim, inDim, DensePrecision.Float32), bias);
    }

    private Dense Plain(string name, int outDim) => new(Matrix(name + ".weight", outDim), Values(name + ".bias"));

    private Norm ReadNorm(string name) => new(Values(name + ".weight"), Values(name + ".bias"));

    private DenseMatrix Matrix(string name, int outDim)
    {
        float[] values = Values(name);
        return DenseMatrix.Create(values, outDim, values.Length / outDim, DensePrecision.Float32);
    }

    private float[] Values(string name) =>
        ZonosWeights.ReadValues(_file, name, (int)(_file.FindTensor(name) ?? throw new InvalidDataException($"The file has no tensor '{name}'.")).ElementCount);
}
