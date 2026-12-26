using System.Buffers;
using OpenTail.Stingray.Cpu;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.Chroma;

/// <summary>
/// The end of Chroma Radiance, which draws pixels without a picture decoder. Every patch has four small networks of its own, whose weights are made from the patch's row, and each of its
/// 256 pixels passes through them; a 3x3 convolution over the whole picture joins the patches.
/// Reference: ComfyUI's <c>comfy/ldm/chroma/layers_radiance.py</c> and stable-diffusion.cpp's <c>Nerf*</c> blocks.
/// Making the networks' weights is nine tenths of the work, and the only part that a graphics device does.
/// </summary>
/// <param name="weights">For the device, and only needed with one.</param>
internal sealed class RadiancePixelHead(CachedWeightReader reader, QuantizedWeightCache linear, FluxParams p, IWeightLoader? weights = null, IVisionOpsBackend? device = null) : IDisposable
{
    private const int Side = 16, Pixels = Side * Side, Channels = 3, Width = 64, Waves = 8, Networks = 4, Inner = 4 * Width;
    /// <summary>A network's weights: gate and value [Width, Inner] each, and the output [Inner, Width].</summary>
    private const int Generated = 3 * Width * Inner;
    /// <summary>Patches at a time: 200 MB of generated weights. A device makes 1024 patches' in the time of two times 256.</summary>
    private const int Together = 1024;

    private readonly CoreTensor?[] _onDevice = new CoreTensor?[Networks];

    /// <summary>The large matrices, to see whether they fit on a device.</summary>
    internal static IEnumerable<(string Name, int Rows, int Columns)> Matrices(FluxParams p) => Enumerable.Range(0, Networks).Select(i => (Generator(i) + ".weight", Generated, p.HiddenSize));

    private static string Generator(int network) => $"nerf_blocks.{network}.param_generator";

    /// <param name="picture">The noisy picture [3, height, width].</param>
    /// <param name="rows">The transformer's rows [patches, hidden].</param>
    /// <returns>[3, height, width].</returns>
    public float[] Draw(float[] picture, float[] rows, int height, int width)
    {
        int d = p.HiddenSize, across = width / Side, patches = rows.Length / d;
        var features = new float[height * width * Width];   // the features of a pixel side by side
        var places = Places();
        var made = new float[Math.Min(Together, patches) * Generated];
        for (int first = 0; first < patches; first += Together)
        {
            int count = Math.Min(Together, patches - first);
            var x = Embedded(picture, places, first, count, height, width);
            for (int network = 0; network < Networks; network++)
            {
                Make(network, rows.AsSpan(first * d, count * d), made, count);
                Apply(network, x, made, count);
            }
            for (int patch = 0; patch < count; patch++)
                for (int line = 0; line < Side; line++)
                {
                    var (down, right) = Math.DivRem(first + patch, across);
                    x.AsSpan((patch * Pixels + line * Side) * Width, Side * Width).CopyTo(features.AsSpan(((down * Side + line) * width + right * Side) * Width));
                }
        }
        return Joined(features, height, width);
    }

    /// <summary>A network's weights for some patches, from their rows.</summary>
    private void Make(int network, ReadOnlySpan<float> rows, float[] made, int count)
    {
        string name = Generator(network);
        var bias = reader.Get(name + ".bias");
        if (device is null)
        {
            linear.Linear(name + ".weight", rows, bias, made.AsSpan(0, count * Generated), count, p.HiddenSize, Generated);
            return;
        }
        var weight = _onDevice[network] ??= QuantizedGpuUpload.UploadMatrix(device, weights!, name + ".weight", TensorShape.D2(Generated, p.HiddenSize));
        using var input = device.Upload(rows, TensorShape.D2(count, p.HiddenSize), exact: true);
        using var output = device.Allocate(TensorShape.D2(count, Generated));
        device.Sgemm(output, input, weight, count, p.HiddenSize, Generated);
        device.Download(output, made.AsSpan(0, count * Generated));
        DiffusionParallel.For(0, count, patch => TensorPrimitives.Add(made.AsSpan(patch * Generated, Generated), bias, made.AsSpan(patch * Generated, Generated)));
    }

    public void Dispose()
    {
        foreach (var weight in _onDevice)
            if (weight is not null) device!.Free(weight);
        Array.Clear(_onDevice);
    }

    /// <summary>The place of each pixel in its patch [256, 64], as products of cosines down and across; quick waves count less.</summary>
    internal static float[] Places()
    {
        var places = new float[Pixels * Waves * Waves];
        for (int pixel = 0; pixel < Pixels; pixel++)
            for (int i = 0; i < Waves; i++)
                for (int j = 0; j < Waves; j++)
                    places[(pixel * Waves + i) * Waves + j] = MathF.Cos(pixel % Side / (Side - 1f) * i * MathF.PI) * MathF.Cos(pixel / Side / (Side - 1f) * j * MathF.PI) / (1 + i * j);
        return places;
    }

    /// <summary>The pixels of some patches [patches, 256, 64], from their three values and their place.</summary>
    private float[] Embedded(float[] picture, float[] places, int first, int count, int height, int width)
    {
        const int inputs = Channels + Waves * Waves;
        var input = new float[count * Pixels * inputs];
        for (int patch = 0; patch < count; patch++)
        {
            var (down, right) = Math.DivRem(first + patch, width / Side);
            for (int pixel = 0; pixel < Pixels; pixel++)
            {
                var row = input.AsSpan((patch * Pixels + pixel) * inputs, inputs);
                int at = (down * Side + pixel / Side) * width + right * Side + pixel % Side;
                for (int c = 0; c < Channels; c++) row[c] = picture[c * height * width + at];
                places.AsSpan(pixel * Waves * Waves, Waves * Waves).CopyTo(row[Channels..]);
            }
        }
        return DiffusionOps.Linear(input, reader.Get("nerf_image_embedder.embedder.0.weight"), reader.Get("nerf_image_embedder.embedder.0.bias"), count * Pixels, inputs, Width);
    }

    /// <summary>x += ((silu(n gate) * (n value)) output, where n is x normalised. Each patch has its own matrices, <paramref name="made"/>.</summary>
    private unsafe void Apply(int network, float[] x, float[] made, int patches)
    {
        var scale = reader.Get($"nerf_blocks.{network}.norm.scale");
        fixed (float* allPixels = x, allWeights = made)
        {
            float* pixels = allPixels, weights = allWeights;
            DiffusionParallel.For(0, patches, patch =>
            {
                float* mine = pixels + patch * Pixels * Width, gate = weights + (long)patch * Generated, value = gate + Width * Inner, output = value + Width * Inner;
                NormaliseColumns(new Span<float>(gate, Width * Inner), Inner);
                NormaliseColumns(new Span<float>(value, Width * Inner), Inner);
                NormaliseColumns(new Span<float>(output, Inner * Width), Width);

                var pool = ArrayPool<float>.Shared;
                float[] normed = pool.Rent(Pixels * Width), gated = pool.Rent(Pixels * Inner), kept = pool.Rent(Pixels * Inner);
                for (int pixel = 0; pixel < Pixels; pixel++) DiffusionOps.RmsNorm(x, (patch * Pixels + pixel) * Width, Width, scale, 1e-6f, normed, pixel * Width);
                fixed (float* n = normed, g = gated, v = kept)
                {
                    CpuSgemm.Gemm(Pixels, Inner, Width, 1f, n, Width, 1, gate, Inner, 1, 0f, g, Inner, allowParallel: false);
                    CpuSgemm.Gemm(Pixels, Inner, Width, 1f, n, Width, 1, value, Inner, 1, 0f, v, Inner, allowParallel: false);
                    var gates = gated.AsSpan(0, Pixels * Inner);
                    DiffusionOps.SiluInPlace(gates);
                    TensorPrimitives.Multiply(gates, kept.AsSpan(0, gates.Length), gates);
                    CpuSgemm.Gemm(Pixels, Width, Inner, 1f, g, Inner, 1, output, Width, 1, 1f, mine, Width, allowParallel: false);
                }
                foreach (var buffer in new[] { normed, gated, kept }) pool.Return(buffer);
            });
        }
    }

    /// <summary>Gives each column of a matrix, stored row by row, a length of one.</summary>
    internal static void NormaliseColumns(Span<float> matrix, int columns)
    {
        Span<float> lengths = stackalloc float[columns];
        lengths.Clear();
        for (int at = 0; at < matrix.Length; at += columns) TensorPrimitives.MultiplyAdd(matrix.Slice(at, columns), matrix.Slice(at, columns), lengths, lengths);
        TensorPrimitives.Sqrt(lengths, lengths);
        TensorPrimitives.Max(lengths, 1e-12f, lengths);
        for (int at = 0; at < matrix.Length; at += columns) TensorPrimitives.Divide(matrix.Slice(at, columns), lengths, matrix.Slice(at, columns));
    }

    /// <summary>The last layer: a normalisation of each pixel's features [height, width, 64], then the 3x3 convolution to three colours.</summary>
    private float[] Joined(float[] features, int height, int width)
    {
        var scale = reader.Get("nerf_final_layer_conv.norm.scale");
        DiffusionOps.RmsNorm(features, scale, Width, eps: 1e-6f);
        return DiffusionOps.Conv2D(DiffusionOps.Transpose(features, height * width, Width), reader.Get("nerf_final_layer_conv.conv.weight"), reader.Get("nerf_final_layer_conv.conv.bias"),
            1, Width, height, width, Channels, 3, 3);
    }
}
