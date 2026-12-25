using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.SeedVr2;

/// <summary>
/// SeedVR2's transformer: makes the details an enlarged picture lacks, in one step from noise. It is steered by the picture and by a prompt that the file brings along.
/// References: stable-diffusion.cpp src/model/diffusion/seedvr2.hpp and ComfyUI ldm/seedvr/model.py.
/// </summary>
public sealed class SeedVr2Model : IDisposable
{
    /// <summary>Planes of a picture in the converter's form.</summary>
    public const int Channels = 16;

    /// <summary>A token is a square of 2x2 places. It holds the noisy planes, the given picture's, and a one for "this place is given".</summary>
    private const int Patch = 2, PlaneCount = 2 * Channels + 1, TimeWaves = 256, TextDim = 5120;

    private readonly IWeightLoader _weights;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private readonly SeedVr2Shape _shape;
    private readonly IComputeBackend? _device;
    private ISeedVr2Blocks? _blocks;

    public bool RunsOnDevice => _device is not null;

    /// <param name="device">Runs the blocks there when their weights fit.</param>
    public SeedVr2Model(IWeightLoader weights, IComputeBackend? device = null)
    {
        _weights = weights;
        _reader = new CachedWeightReader(weights, "");
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
        _shape = SeedVr2Shape.Of(weights);
        _device = SeedVr2BlocksOnDevice.FitsOn(device, weights, _shape) ? device : null;
    }

    /// <summary>One evaluation: the velocity from the sharp picture to noise.</summary>
    /// <param name="noisy">[16, height, width], both sides even.</param>
    /// <param name="given">The enlarged picture in the same form.</param>
    /// <param name="sigma">Noise level, from 1 (noise) to 0.</param>
    public float[] Forward(float[] noisy, float[] given, int height, int width, float sigma)
    {
        if (height % Patch != 0 || width % Patch != 0 || height * width == 0) throw new ArgumentException($"The picture's sides ({width}x{height} places) must be even.");
        if (noisy.Length != Channels * height * width || given.Length != noisy.Length)
            throw new ArgumentException($"The picture has {noisy.Length} and {given.Length} values, expected {Channels} x {height} x {width}.");
        int d = _shape.Hidden, down = height / Patch, across = width / Patch, tokens = down * across;

        var picture = Product("vid_in.proj", Tokens(noisy, given, height, width), PlaneCount * Patch * Patch, d);
        var text = Product("txt_in", _reader.Get("positive_conditioning"), TextDim, d);
        var time = Time(sigma);

        SeedVr2Windows[] windows = [new(down, across, shifted: false), new(down, across, shifted: true)];
        int words = text.Length / d;
        var layout = new SeedVr2Layout(Array.ConvertAll(windows, cut => cut.Tokens), Array.ConvertAll(windows, cut => Rope(tokens, token => (words, cut.Places[token].Row, cut.Places[token].Column))), Rope(words, word => (word, word, word)));

        _blocks ??= _device is null ? new SeedVr2BlocksOnProcessor(_weights, _shape) : new SeedVr2BlocksOnDevice(_device, _weights, _shape);
        _blocks.Run(picture, text, layout, (block, kind) => Modulation(block, kind, time));

        DiffusionOps.RmsNorm(picture, _reader.Get("vid_out_norm.weight"), d, SeedVr2Shape.Eps);
        var (shift, scale) = (Steered("vid_out_ada.out_shift", time, 0), Steered("vid_out_ada.out_scale", time, 1));
        for (int i = 0; i < d; i++) scale[i] -= 1f;
        DiffusionOps.ModulateRows(picture, picture, tokens, d, shift, scale);
        return Planes(Product("vid_out.proj", picture, d, Channels * Patch * Patch), height, width);
    }

    /// <summary>[tokens, 132]: a token's four places row by row, each with all its planes.</summary>
    internal static float[] Tokens(float[] noisy, float[] given, int height, int width)
    {
        int places = height * width, across = width / Patch, size = PlaneCount * Patch * Patch;
        var tokens = new float[places / (Patch * Patch) * size];
        DiffusionParallel.For(0, height, y =>
        {
            for (int x = 0; x < width; x++)
            {
                var to = tokens.AsSpan((y / Patch * across + x / Patch) * size + (y % Patch * Patch + x % Patch) * PlaneCount, PlaneCount);
                for (int c = 0; c < Channels; c++) (to[c], to[Channels + c]) = (noisy[c * places + y * width + x], given[c * places + y * width + x]);
                to[2 * Channels] = 1f;
            }
        });
        return tokens;
    }

    /// <summary>The way back for what the transformer gives: [tokens, 64] to [16, height, width].</summary>
    internal static float[] Planes(float[] tokens, int height, int width)
    {
        int places = height * width, across = width / Patch, size = Channels * Patch * Patch;
        var planes = new float[Channels * places];
        DiffusionParallel.For(0, height, y =>
        {
            for (int x = 0; x < width; x++)
            {
                var from = tokens.AsSpan((y / Patch * across + x / Patch) * size + (y % Patch * Patch + x % Patch) * Channels, Channels);
                for (int c = 0; c < Channels; c++) planes[c * places + y * width + x] = from[c];
            }
        });
        return planes;
    }

    /// <summary>Six values for each of the hidden ones: the shift, scale and weight of the attention, then of the feed-forward layer.</summary>
    private float[] Time(float sigma)
    {
        const int half = TimeWaves / 2;
        var waves = new float[TimeWaves];
        for (int i = 0; i < half; i++)
        {
            var (sin, cos) = Math.SinCos(1000.0 * sigma * Math.Pow(10000.0, -(double)i / half));
            (waves[i], waves[half + i]) = ((float)sin, (float)cos);
        }
        int d = _shape.Hidden;
        var x = Product("emb_in.proj_in", waves, TimeWaves, d);
        DiffusionOps.SiluInPlace(x);
        x = Product("emb_in.proj_hid", x, d, d);
        DiffusionOps.SiluInPlace(x);
        return Product("emb_in.proj_out", x, d, 6 * d);
    }

    /// <summary>One of the time's six values for every hidden one, plus what a layer has learned of its own.</summary>
    private float[] Steered(string own, float[] time, int value)
    {
        var result = (float[])_reader.Get(own).Clone();
        for (int i = 0; i < result.Length; i++) result[i] += time[6 * i + value];
        return result;
    }

    private static readonly string[] Steps = ["attn_shift", "attn_scale", "attn_gate", "mlp_shift", "mlp_scale", "mlp_gate"];

    private float[] Modulation(int block, int kind, float[] time)
    {
        int d = _shape.Hidden;
        var result = new float[6 * d];
        if (kind == 1 && block == _shape.Blocks - 1) return result;   // the last block takes the prompt as it is
        for (int value = 0; value < Steps.Length; value++) Steered(_shape.Name(block, "ada", kind, "." + Steps[value]), time, value).CopyTo(result, value * d);
        foreach (int scale in new[] { 1, 4 })
            for (int i = scale * d; i < (scale + 1) * d; i++) result[i] -= 1f;   // the file has the whole factor
        return result;
    }

    /// <summary>Cosines and sines [rows, 64]: a third of a head's pairs each for time, row and column. The last pair is not turned.</summary>
    private (float[] Cos, float[] Sin) Rope(int rows, Func<int, (int Time, int Row, int Column)> place)
    {
        const int pairs = SeedVr2Shape.HeadDim / 2;
        var speeds = _reader.Get("blocks.0.attn.rope.rope.freqs");
        float[] cos = new float[rows * pairs], sin = new float[rows * pairs];
        cos.AsSpan().Fill(1f);
        for (int r = 0; r < rows; r++)
        {
            var (time, row, column) = place(r);
            for (int i = 0; i < speeds.Length; i++)
            {
                int at = r * pairs + i;
                (sin[at], cos[at]) = MathF.SinCos(time * speeds[i]);
                (sin[at + speeds.Length], cos[at + speeds.Length]) = MathF.SinCos(row * speeds[i]);
                (sin[at + 2 * speeds.Length], cos[at + 2 * speeds.Length]) = MathF.SinCos(column * speeds[i]);
            }
        }
        return (cos, sin);
    }

    private float[] Product(string layer, float[] x, int inDim, int outDim) =>
        _linear.Linear(layer + ".weight", x, _reader.Get(layer + ".bias"), x.Length / inDim, inDim, outDim, allowQ8: false);

    public void Dispose()
    {
        _blocks?.Dispose();
        _linear.Dispose();
        _reader.Clear();
    }
}
