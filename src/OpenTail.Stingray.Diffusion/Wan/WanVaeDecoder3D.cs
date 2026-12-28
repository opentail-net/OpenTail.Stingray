using System.Numerics.Tensors;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>
/// The converter from Wan's compressed frames to pictures: Wan 2.1 (16 channels, a picture 8 times as large as its latent; Krea-2 and Qwen-Image use it for single pictures) and
/// Wan 2.2 5B (48 channels, 16 times). The file says which. The first compressed frame is one picture, each later one four, so T of them are 4 (T - 1) + 1 pictures.
/// Until 2026-12-27 every compressed frame was decoded as a separate still, so clips came out wrong.
/// </summary>
public sealed class WanVaeDecoder3D : IDisposable
{
    /// <summary>Pictures per compressed frame, after the first.</summary>
    public const int TemporalScale = 4;

    // Channels of the first layer and of each up stage's output, and the scaling of the latent, as published with each model.
    private static readonly int[] Dims21 = [384, 384, 384, 192, 96], Dims22 = [1024, 1024, 1024, 512, 256];

    private static readonly float[] Mean21 =
    [
        -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f, 0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f,
    ];
    private static readonly float[] Std21 =
    [
        2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f, 3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f,
    ];
    private static readonly float[] Mean22 =
    [
        -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f, 0.1838f, 0.1557f, -0.1382f, 0.0542f, 0.2813f, 0.0891f, 0.1570f, -0.0098f, 0.0375f, -0.1825f,
        -0.2246f, -0.1207f, -0.0698f, 0.5109f, 0.2665f, -0.2108f, -0.2158f, 0.2502f, -0.2055f, -0.0322f, 0.1109f, 0.1567f, -0.0729f, 0.0899f, -0.2799f, -0.1230f,
        -0.0313f, -0.1649f, 0.0117f, 0.0723f, -0.2839f, -0.2083f, -0.0520f, 0.3748f, 0.0152f, 0.1957f, 0.1433f, -0.2944f, 0.3573f, -0.0548f, -0.1681f, -0.0667f,
    ];
    private static readonly float[] Std22 =
    [
        0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f, 0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
        0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f, 0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
        0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f, 0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f,
    ];

    private readonly IWeightLoader? _weights;
    private readonly IComputeBackend? _backend;
    private readonly bool _is22;

    /// <param name="backend">A graphics device decodes if the pictures fit on it; else, or without one, the processor does.</param>
    public WanVaeDecoder3D(IWeightLoader? weights = null, IComputeBackend? backend = null)
    {
        (_weights, _backend) = (weights, backend);
        _is22 = weights is not null && weights.Contains("conv2.bias") && weights.ReadF32("conv2.bias").Length == Mean22.Length;
    }

    /// <summary>Channels of a compressed frame: 16, or 48 for Wan 2.2 5B.</summary>
    public int LatentChannels => _is22 ? 48 : 16;

    /// <summary>How many times higher and wider a picture is than its compressed frame.</summary>
    public int SpatialScale => _is22 ? 16 : 8;

    /// <summary>How many pictures so many compressed frames hold.</summary>
    public static int PicturesOf(int compressedFrames) => (compressedFrames - 1) * TemporalScale + 1;

    /// <summary>All pictures of a clip, each [3, height, width] in 0..1.</summary>
    public List<float[]> Decode(float[] latent, int t, int latH, int latW)
    {
        var pictures = new List<float[]>(PicturesOf(t));
        Decode(latent, t, latH, latW, pictures.Add);
        return pictures;
    }

    /// <summary>Hands on the pictures of a clip one by one, each [3, height, width] in 0..1.</summary>
    /// <param name="latent">The transformer's result [channels, t, latH, latW].</param>
    public void Decode(float[] latent, int t, int latH, int latW, Action<float[]> picture)
    {
        int c = LatentChannels, spatial = latH * latW;
        if (latent.Length != c * t * spatial)
            throw new ArgumentException($"Latent size mismatch: expected {c * t * spatial}, got {latent.Length}");

        float[] Frame(int at)
        {
            var z = new float[c * spatial];
            for (int ch = 0; ch < c; ch++)
            {
                var from = latent.AsSpan((ch * t + at) * spatial, spatial);
                var to = z.AsSpan(ch * spatial, spatial);
                TensorPrimitives.Multiply(from, (_is22 ? Std22 : Std21)[ch], to);
                TensorPrimitives.Add(to, (_is22 ? Mean22 : Mean21)[ch], to);
            }
            return z;
        }

        int[] dims = _is22 ? Dims22 : Dims21;
        int outChannels = _is22 ? 12 : 3;
        var stages = _is22 ? Stages22() : Stages21();
        void Finish(float[] planes) => picture(ToUnitRange(_is22 ? FromSquares(planes, 16 * latH, 16 * latW) : planes));

        // A single picture has no use for the weights of the other times, which are two thirds of them.
        if (t == 1 && WanConverterOnDevice.RunsOn(_backend, stages, latH, latW))
        {
            Finish(WanConverterOnDevice.Decode(_backend!, (name, length) => WanClipWeights.ReadForOnePicture(_weights, name, length), Frame(0), c, dims[0], stages, outChannels, latH, latW));
            return;
        }
        if (t > 1 && WanConverterOnDevice.RunsOn(_backend, stages, latH, latW, times: WanClipWeights.Times))
            Run(new WanClipLayersOnDevice(_weights, (IImageOpsBackend)_backend!));
        else
            Run(new WanClipLayersOnProcessor(_weights, keepWeights: t > 1));

        void Run<T>(IWanClipLayers<T> layers) where T : class
        {
            using var decoder = new WanClipDecoder<T>(layers, c, dims[0], stages, outChannels);
            for (int at = 0; at < t; at++) decoder.Next(Frame(at), latH, latW, Finish);
        }
    }

    private static float[] ToUnitRange(float[] x)
    {
        TensorPrimitives.Add(x, 1f, x);
        TensorPrimitives.Multiply(x, 0.5f, x);
        TensorPrimitives.Clamp(x, 0f, 1f, x);
        return x;
    }

    /// <summary>The scaling's way back for Wan 2.2, for <see cref="WanPictureEncoder"/>'s result.</summary>
    internal static float[] Normalize22(float[] z)
    {
        int spatial = z.Length / Mean22.Length;
        var latent = new float[z.Length];
        for (int i = 0; i < z.Length; i++) latent[i] = (z[i] - Mean22[i / spatial]) / Std22[i / spatial];
        return latent;
    }

    /// <summary>Wan 2.1's per-channel latent mean/std normalisation, matching its encoder scale.</summary>
    internal static float[] Normalize21(float[] z)
    {
        int spatial = z.Length / Mean21.Length;
        if (z.Length != Mean21.Length * spatial) throw new ArgumentException("Wan 2.1 latent must have 16 channels.", nameof(z));
        var latent = new float[z.Length];
        for (int i = 0; i < z.Length; i++) latent[i] = (z[i] - Mean21[i / spatial]) / Std21[i / spatial];
        return latent;
    }

    /// <summary>The way back of <see cref="FromSquares"/>: a picture [3, height, width] to [12, height / 2, width / 2].</summary>
    internal static float[] ToSquares(float[] picture, int height, int width)
    {
        int h = height / 2, w = width / 2;
        var planes = new float[picture.Length];
        for (int channel = 0; channel < 12; channel++)
        {
            int colour = channel / 4, across = channel / 2 % 2, down = channel % 2;
            for (int y = 0; y < h; y++)
            {
                var from = picture.AsSpan((colour * height + 2 * y + down) * width, width);
                var to = planes.AsSpan((channel * h + y) * w, w);
                for (int x = 0; x < to.Length; x++) to[x] = from[2 * x + across];
            }
        }
        return planes;
    }

    /// <summary>Wan 2.2's last layer gives 2x2 squares of a picture as channels: for each colour first down, then across.</summary>
    internal static float[] FromSquares(float[] planes, int height, int width)
    {
        int h = height / 2, w = width / 2;
        var picture = new float[3 * height * width];
        for (int channel = 0; channel < 12; channel++)
        {
            int colour = channel / 4, across = channel / 2 % 2, down = channel % 2;
            for (int y = 0; y < h; y++)
            {
                var from = planes.AsSpan((channel * h + y) * w, w);
                var to = picture.AsSpan((colour * height + 2 * y + down) * width, width);
                for (int x = 0; x < from.Length; x++) to[2 * x + across] = from[x];
            }
        }
        return picture;
    }

    /// <summary>Wan 2.1: a flat list of blocks; every doubling of the size halves the channels.</summary>
    private static WanConverterOnDevice.Stage[] Stages21()
    {
        var stages = new WanConverterOnDevice.Stage[Dims21.Length - 1];
        for (int i = 0; i < stages.Length; i++)
        {
            int first = 4 * i, outCh = Dims21[i + 1];
            string[] blocks = [$"decoder.upsamples.{first}", $"decoder.upsamples.{first + 1}", $"decoder.upsamples.{first + 2}"];
            stages[i] = new(blocks, i > 0 ? Dims21[i] / 2 : Dims21[i], outCh, i == stages.Length - 1 ? null : $"decoder.upsamples.{first + 3}.resample.1", outCh / 2,
                ShortcutFrames: 0, TimeConv: i < 2 ? $"decoder.upsamples.{first + 3}.time_conv" : null);
        }
        return stages;
    }

    /// <summary>Wan 2.2: nested blocks with a shortcut around each doubling. Where the pictures double too, a channel's eight copies fill one output channel, so both pictures get the same.</summary>
    private static WanConverterOnDevice.Stage[] Stages22()
    {
        var stages = new WanConverterOnDevice.Stage[Dims22.Length - 1];
        for (int i = 0; i < stages.Length; i++)
        {
            string stage = $"decoder.upsamples.{i}.upsamples";
            bool last = i == stages.Length - 1;
            stages[i] = new([$"{stage}.0", $"{stage}.1", $"{stage}.2"], Dims22[i], Dims22[i + 1], last ? null : $"{stage}.3.resample.1", Dims22[i + 1],
                ShortcutFrames: last ? 0 : i < 2 ? 2 : 1, TimeConv: i < 2 ? $"{stage}.3.time_conv" : null);
        }
        return stages;
    }

    /// <summary>One-head attention over the positions of one frame: queries, keys and values as planes [3 * ch, positions] in, planes [ch, positions] out.
    /// The Qwen-Image 2.1 decoder uses it too.</summary>
    internal static float[] AttendPositions(float[] qkv, int ch, int positions)
    {
        var rows = new float[3][];
        for (int part = 0; part < 3; part++)
        {
            var to = rows[part] = new float[positions * ch];
            for (int c = 0; c < ch; c++)
            {
                var plane = qkv.AsSpan((part * ch + c) * positions, positions);
                for (int s = 0; s < plane.Length; s++) to[s * ch + c] = plane[s];
            }
        }
        var attended = new float[positions * ch];
        PackedAttention.Run(rows[0], rows[1], rows[2], attended, positions, positions, 1, ch, parallel: DiffusionParallel.Options());
        var planes = new float[ch * positions];
        for (int c = 0; c < ch; c++)
        {
            var plane = planes.AsSpan(c * positions, positions);
            for (int s = 0; s < plane.Length; s++) plane[s] = attended[s * ch + c];
        }
        return planes;
    }

    /// <summary>`WanRMS_norm`: the channels of a place divided by their root mean square, times gamma, over [c, t, h, w]. The Qwen-Image 2.1 decoder uses it too.</summary>
    internal static float[] ChannelRmsNorm(float[] x, float[] gamma, int c, int t, int h, int w, float eps)
    {
        const int Block = 4096;
        var output = new float[x.Length];
        int spatial = h * w, blocks = (spatial + Block - 1) / Block;

        // A block of neighbouring positions at a time, channel by channel: walking the channels of one position jumps over a whole plane at every step.
        DiffusionParallel.For(0, t * blocks, job =>
        {
            int ti = job / blocks, start = job % blocks * Block, count = Math.Min(Block, spatial - start);
            Span<float> scale = stackalloc float[Block];
            scale = scale[..count];
            scale.Clear();
            for (int ch = 0; ch < c; ch++)
            {
                var from = x.AsSpan((ch * t + ti) * spatial + start, count);
                TensorPrimitives.MultiplyAdd(from, from, scale, scale);
            }
            for (int s = 0; s < scale.Length; s++) scale[s] = 1f / MathF.Sqrt(scale[s] / c + eps);
            for (int ch = 0; ch < c; ch++)
            {
                int offset = (ch * t + ti) * spatial + start;
                var to = output.AsSpan(offset, count);
                TensorPrimitives.Multiply(x.AsSpan(offset, count), scale, to);
                TensorPrimitives.Multiply(to, gamma[ch], to);
            }
        });

        return output;
    }

    public void Dispose() { }
}
