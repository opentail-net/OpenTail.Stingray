using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.AceMusicFlash;

/// <summary>The blocks of <see cref="AceMusicDecoder"/> on a graphics device, with their weights.</summary>
internal sealed class AceMusicDecoderOnDevice : IDisposable
{
    private readonly IImageOpsBackend _ops;
    private readonly VaeGpuBlocks _layers;
    private readonly IWeightLoader _weights;
    private readonly Dictionary<string, CoreTensor> _waves = [];

    private AceMusicDecoderOnDevice(IImageOpsBackend ops, IWeightLoader weights) => (_ops, _weights, _layers) = (ops, weights, new VaeGpuBlocks(new WideningAsPicture(weights), ops));

    /// <summary>The blocks, or null when the device lacks an operation or the memory for a stretch of so many frames.</summary>
    public static AceMusicDecoderOnDevice? On(IComputeBackend? device, IWeightLoader weights, int frames)
    {
        if (device is not IImageOpsBackend { HasSnake: true } ops) return null;
        long largest = 0, places = (long)frames * AceMusicDecoder.FirstBins;
        foreach (var block in AceMusicDecoder.Blocks) largest = Math.Max(largest, block.To * (places *= block.Time * block.Frequency));
        return VaeGpuBlocks.HasRoom(device, largest) ? new AceMusicDecoderOnDevice(ops, weights) : null;
    }

    /// <summary>Some of the blocks over [channels, columns, bins], one after the other.</summary>
    /// <param name="output">Whether the last layer, which makes the spectrum, follows them.</param>
    public float[] Run(int first, int count, float[] picture, int columns, int bins, bool output)
    {
        var x = _layers.Upload(picture);
        for (int b = first; b < first + count; b++)
        {
            x = Run(b, x, columns, bins);
            (columns, bins) = (columns * AceMusicDecoder.Blocks[b].Time, bins * AceMusicDecoder.Blocks[b].Frequency);
        }
        return _layers.Download(output ? _layers.Conv(AceMusicDecoder.Prefix + "output", x, AceMusicDecoder.Blocks[^1].To, 2, columns, bins, 7) : x);
    }

    private CoreTensor Run(int index, CoreTensor x, int columns, int bins)
    {
        var (from, to, time, frequency) = AceMusicDecoder.Blocks[index];
        string p = $"{AceMusicDecoder.Prefix}block.{index}.";
        CoreTensor alpha = Wave(p + "alpha"), beta = Wave(p + "inverse_beta");
        var shortcut = _layers.Conv(p + "shortcut", x, from, to, columns, bins, 1, keep: true);
        _ops.SnakeInPlace(x, alpha, beta, from, columns, bins);
        x = _layers.Conv(p + "conv1", x, from, to, columns, bins, 3);
        _ops.SnakeInPlace(x, alpha, beta, to, columns, bins);
        x = _layers.Conv(p + "upsample", x, to, to * time * frequency, columns, bins, 3);
        _ops.BeginBatch();
        var wider = _ops.Allocate(TensorShape.D1((long)to * columns * time * bins * frequency));
        _ops.Widen(wider, x, shortcut, to, columns, bins, time, frequency);
        _ops.Free(x);
        _ops.Free(shortcut);
        _ops.EndBatch();
        return wider;
    }

    private CoreTensor Wave(string name)
    {
        if (!_waves.TryGetValue(name, out var values))
        {
            var read = _weights.ReadF32(name);
            _waves[name] = values = _ops.Upload(read, TensorShape.D1(read.Length), exact: true);
        }
        return values;
    }

    public void Dispose()
    {
        foreach (var wave in _waves.Values) _ops.Free(wave);
        _layers.Dispose();
    }

    /// <summary>
    /// The widening layers as 3x3 convolutions that keep a picture's size: the neighbours that a place becomes are channels side by side, and a block's bias is
    /// theirs. In the file a side that is widened has two weights for each neighbour, of the place before and the place itself for the earlier half of the
    /// neighbours, of the place itself and the one after it for the later half, and the neighbours stand in another order.
    /// </summary>
    internal sealed class WideningAsPicture(IWeightLoader weights) : IWeightLoader
    {
        private static AceMusicDecoder.Block? Widening(string name, string end) =>
            name.StartsWith(AceMusicDecoder.Prefix + "block.", StringComparison.Ordinal) && name.EndsWith(".upsample." + end, StringComparison.Ordinal)
                ? AceMusicDecoder.Blocks[name[AceMusicDecoder.Prefix.Length + "block.".Length] - '0'] : null;

        public bool Contains(string name) => Widening(name, "bias") is not null || weights.Contains(name);

        public float[] ReadF32(string name)
        {
            if (Widening(name, "bias") is { } wide)
            {
                var bias = weights.ReadF32(name.Replace(".upsample.", ".", StringComparison.Ordinal));
                return [.. bias.SelectMany(value => Enumerable.Repeat(value, wide.Time * wide.Frequency))];
            }
            var stored = weights.ReadF32(name);
            return Widening(name, "weight") is { } block ? Arranged(stored, block) : stored;
        }

        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return Widening(name, "weight") is null && Widening(name, "bias") is null && weights.TryGetRaw(name, out dataPtr, out byteLen, out dtype, out rows, out cols);
        }

        /// <param name="stored">[To * Time * Frequency, To, 2 or 3, 2 or 3].</param>
        private static float[] Arranged(float[] stored, AceMusicDecoder.Block block)
        {
            var (_, to, time, frequency) = block;
            int high = time > 1 ? 2 : 3, wide = frequency > 1 ? 2 : 3, row = to * high * wide;
            var result = new float[to * time * frequency * to * 9];
            DiffusionParallel.For(0, to, c =>
            {
                for (int t = 0; t < time; t++)
                    for (int f = 0; f < frequency; f++)
                    {
                        // Where this neighbour stands in the file, and by how much its weights begin later.
                        int inTime = (t + time / 2) % time, inFrequency = (f + frequency / 2) % frequency, down = (t + time / 2) / time, across = (f + frequency / 2) / frequency;
                        var from = stored.AsSpan(((c * time + inTime) * frequency + inFrequency) * row, row);
                        var into = result.AsSpan(((c * time + t) * frequency + f) * to * 9, to * 9);
                        for (int i = 0; i < to; i++)
                            for (int a = 0; a < high; a++)
                                for (int b = 0; b < wide; b++) into[(i * 3 + a + down) * 3 + b + across] = from[(i * high + a) * wide + b];
                    }
            });
            return result;
        }

        public void Dispose() { }
    }
}
