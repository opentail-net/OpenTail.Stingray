using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.AceMusicFlash;

/// <summary>
/// Turns ACE-Music's frames into sound: each side of the stereo picture is made as a spectrum, four columns a frame, by blocks that widen it from 8 frequencies to 2048.
/// Reference: ComfyUI comfy/ldm/ace/music_flash_decoder.py; the packed file holds the widening layers as plain convolutions that make all neighbours of a
/// point at once, unpacked here as in audio.cpp src/models/ace_music/decoder.cpp.
/// </summary>
/// <param name="device">Runs the blocks there when it has the operations and the room.</param>
internal sealed class AceMusicDecoder(IWeightLoader weights, IComputeBackend? device = null) : IDisposable
{
    internal const string Prefix = "decoder/";

    /// <summary>Samples of one side in a frame.</summary>
    public const int SamplesPerFrame = 1920;

    internal const int FirstBins = 8;

    private const int Window = 4096, Hop = 480;

    /// <summary>Frames converted at a time, and how many of them two neighbouring stretches share.</summary>
    private const int Stretch = 128, Shared = 32;

    /// <summary>What a block makes: channels, and how many times wider in time and frequency.</summary>
    internal readonly record struct Block(int From, int To, int Time, int Frequency);

    internal static readonly Block[] Blocks =
        [new(1024, 2048, 1, 1), new(1024, 1024, 2, 2), new(1024, 512, 2, 2), new(512, 512, 1, 2), new(512, 512, 1, 2), new(512, 256, 1, 4), new(256, 256, 1, 2), new(256, 128, 1, 2)];

    private readonly AceMusicDecoderOnDevice? _onDevice = AceMusicDecoderOnDevice.On(device, weights, Stretch);

    public bool RunsOnDevice => _onDevice is not null;

    private float[] Weight(string name) => weights.ReadF32(Prefix + name);

    /// <param name="frames">[<see cref="AceMusicSoundModel.Channels"/>, frames]</param>
    /// <param name="progress">Stretches done, and how many there are.</param>
    /// <returns>The left side, then the right one.</returns>
    public float[] Decode(float[] frames, Action<int, int>? progress = null)
    {
        int count = frames.Length / AceMusicSoundModel.Channels, last = Math.Max(0, count - Stretch), samples = count * SamplesPerFrame;
        var sound = new float[2 * samples];
        int done = 0;   // frames
        int[] starts = [.. Enumerable.Range(0, (last + Stretch - Shared - 1) / (Stretch - Shared)).Select(i => i * (Stretch - Shared)), last];
        for (int s = 0; s < starts.Length; s++)
        {
            int start = starts[s], end = Math.Min(start + Stretch, count), use = start == last ? end : end - Shared / 2;
            var part = new float[AceMusicSoundModel.Channels * (end - start)];
            for (int c = 0; c < AceMusicSoundModel.Channels; c++) frames.AsSpan(c * count + start, end - start).CopyTo(part.AsSpan(c * (end - start)));
            var made = DecodeStretch(part, end - start);
            for (int side = 0; side < 2; side++)
                made.AsSpan(side * (end - start) * SamplesPerFrame + (done - start) * SamplesPerFrame, (use - done) * SamplesPerFrame).CopyTo(sound.AsSpan(side * samples + done * SamplesPerFrame));
            done = use;
            progress?.Invoke(s + 1, starts.Length);
        }
        return sound;
    }

    internal float[] DecodeStretch(float[] frames, int count)
    {
        var start = Start(frames, count);
        var x = _onDevice is null ? Run(0, start, count, FirstBins) : _onDevice.Run(0, 1, start, count, FirstBins, output: false);
        var sound = new float[2 * count * SamplesPerFrame];
        int half = x.Length / 2;
        for (int side = 0; side < 2; side++)
        {
            var y = x.AsSpan(side * half, half).ToArray();
            int columns = count, bins = FirstBins;
            if (_onDevice is not null) y = _onDevice.Run(1, Blocks.Length - 1, y, columns, bins, output: true);
            for (int b = 1; b < Blocks.Length; b++)
            {
                if (_onDevice is null) y = Run(b, y, columns, bins);
                (columns, bins) = (columns * Blocks[b].Time, bins * Blocks[b].Frequency);
            }
            if (_onDevice is null) y = DiffusionOps.Conv2D(y, Weight("output.weight"), Weight("output.bias"), 1, Blocks[^1].To, columns, bins, 2, 7, 7);
            Sound(y, columns, bins, sound.AsSpan(side * count * SamplesPerFrame, count * SamplesPerFrame));
        }
        return sound;
    }

    /// <summary>[1024, frames, 8] from [128, frames].</summary>
    private float[] Start(float[] frames, int count)
    {
        const int from = AceMusicSoundModel.Channels;
        int to = Blocks[0].From * FirstBins;
        var given = DiffusionOps.Transpose(frames, from, count);
        var x = (float[])given.Clone();
        float[] Product(float[] rows, string name, int width)
        {
            var made = new float[count * to];
            DiffusionOps.Linear(rows, Weight(name + ".weight"), Weight(name + ".bias"), made, count, width, to);
            return made;
        }
        Snake(x, Weight("bottleneck.act.alpha"), Weight("bottleneck.act.inverse_beta"));
        x = Product(x, "bottleneck.conv1", from);
        Snake(x, Weight("bottleneck.act2.alpha"), Weight("bottleneck.act2.inverse_beta"));
        x = Product(x, "bottleneck.conv2", to);
        TensorPrimitives.Add(x, Product(given, "bottleneck.shortcut", from), x);

        // A row holds eight frequencies for each channel.
        var result = new float[x.Length];
        for (int c = 0; c < Blocks[0].From; c++)
            for (int t = 0; t < count; t++) x.AsSpan(t * to + c * FirstBins, FirstBins).CopyTo(result.AsSpan((c * count + t) * FirstBins));
        return result;
    }

    /// <summary>One block over [channels, columns, bins].</summary>
    private float[] Run(int index, float[] x, int columns, int bins)
    {
        var (from, to, time, frequency) = Blocks[index];
        string p = $"block.{index}.";
        float[] alpha = Weight(p + "alpha"), beta = Weight(p + "inverse_beta"), bias = Weight(p + "bias");
        var shortcut = DiffusionOps.Conv2D(x, Weight(p + "shortcut.weight"), null, 1, from, columns, bins, to, 1, 1, padding: 0);
        x = (float[])x.Clone();
        Snake(x, alpha, beta);
        x = DiffusionOps.Conv2D(x, Weight(p + "conv1.weight"), Weight(p + "conv1.bias"), 1, from, columns, bins, to, 3, 3);
        Snake(x, alpha, beta);
        int high = time > 1 ? 2 : 3, wide = frequency > 1 ? 2 : 3;
        x = DiffusionOps.Conv2D(x, Weight(p + "upsample.weight"), null, 1, to, columns, bins, to * time * frequency, high, wide, padding: 1);
        return Unfolded(x, shortcut, bias, Blocks[index], columns, bins);
    }

    /// <param name="folded">What the widening layer makes, as the file has it.</param>
    internal static float[] Unfolded(float[] folded, float[] shortcut, float[] bias, Block block, int columns, int bins)
    {
        var (_, to, time, frequency) = block;
        int together = time * frequency;
        // Where a side is widened there is one point more than before, and each of its channels is one of the neighbours that a point becomes, half of them before it.
        int across = bins + (frequency > 1 ? 1 : 0), down = columns + (time > 1 ? 1 : 0), newColumns = columns * time, newBins = bins * frequency;
        var y = new float[to * newColumns * newBins];
        DiffusionParallel.For(0, to, c =>
        {
            for (int t = 0; t < newColumns; t++)
            {
                int row = t + time / 2, phase = c * together + row % time * frequency;
                for (int f = 0; f < newBins; f++)
                {
                    int bin = f + frequency / 2;
                    y[(c * newColumns + t) * newBins + f] = folded[((phase + bin % frequency) * down + row / time) * across + bin / frequency]
                        + shortcut[(c * columns + t / time) * bins + f / frequency] + bias[c];
                }
            }
        });
        return y;
    }

    /// <summary>x + sin(alpha x)² / beta, with an alpha and a beta for each place in a row.</summary>
    private static void Snake(float[] x, float[] alpha, float[] inverseBeta) => DiffusionParallel.For(0, x.Length / alpha.Length, r =>
    {
        var row = x.AsSpan(r * alpha.Length, alpha.Length);
        Span<float> wave = alpha.Length <= 1024 ? stackalloc float[alpha.Length] : new float[alpha.Length];
        TensorPrimitives.Multiply(row, alpha, wave);
        TensorPrimitives.Sin(wave, wave);
        TensorPrimitives.Multiply(wave, wave, wave);
        TensorPrimitives.MultiplyAdd(wave, inverseBeta, row, row);
    });

    public void Dispose() => _onDevice?.Dispose();

    /// <summary>One side's samples from its spectrum [real and imaginary, columns, bins], which lacks the highest frequency.</summary>
    private static void Sound(float[] spectrum, int columns, int bins, Span<float> samples)
    {
        float[] real = new float[columns * (bins + 1)], imaginary = new float[real.Length];
        for (int t = 0; t < columns; t++)
        {
            spectrum.AsSpan(t * bins, bins).CopyTo(real.AsSpan(t * (bins + 1)));
            spectrum.AsSpan((columns + t) * bins, bins).CopyTo(imaginary.AsSpan(t * (bins + 1)));
        }
        SpectralKernels.InverseStft(real, imaginary, columns, Window, Hop, skip: Window / 2, samples);
    }
}
