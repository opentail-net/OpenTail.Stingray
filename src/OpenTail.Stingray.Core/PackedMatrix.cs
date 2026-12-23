using System.Numerics.Tensors;

namespace OpenTail.Stingray.Core;

/// <summary>
/// A weight that ComfyUI's tools packed inside a safetensors file. The tensor "module.comfy_quant" beside "module.weight" names the method in JSON,
/// or the file's header does for all of them (<see cref="FromHeader"/>), and further tensors beside it hold the scales. Reading gives the weights as they were before packing, so that a model needs to know nothing of it.
/// Layouts after comfy-kitchen (Apache-2.0) and stable-diffusion.cpp (MIT).
/// </summary>
/// <param name="Shape">The shape of the weight itself: two 4-bit numbers share a byte of the file.</param>
/// <param name="RotationGroup">Columns that were rotated together before packing, or 1. The rotation spreads single large weights over its group.</param>
internal sealed record PackedMatrix(string Format, int[] Shape, int RotationGroup)
{
    public const string Int8 = "int8_tensorwise", W4A8 = "asym_w4a8_int8", Nvfp4 = "nvfp4", Marker = ".comfy_quant";
    private const string Float8 = "float8_";
    private const int Block = 16; // weights under one scale, in both 4-bit methods

    /// <summary>Endings of the tensors that only serve to unpack the weight beside them.</summary>
    public static readonly string[] Companions =
        [Marker, ".weight_scale", ".weight_scale_2", ".weight_codebook", ".weight_s_channel", ".weight_s_rel", ".input_scale"];

    private int Rows => Shape[0];
    private int Cols => Shape.Skip(1).Aggregate(1, (a, b) => checked(a * b));

    /// <summary>The settings that a file keeps in its header instead of beside each weight: by module, as the same JSON.</summary>
    public static IEnumerable<(string Module, byte[] Settings)> FromHeader(JsonElement header)
    {
        if (!header.TryGetProperty("__metadata__", out var metadata) || metadata.ValueKind != JsonValueKind.Object
            || !metadata.TryGetProperty("_quantization_metadata", out var text)) return [];
        try
        {
            using var json = JsonDocument.Parse(text.GetString() ?? "");
            return [.. json.RootElement.GetProperty("layers").EnumerateObject().Select(layer => (layer.Name, Encoding.UTF8.GetBytes(layer.Value.GetRawText())))];
        }
        catch (Exception ex) when (ex is JsonException or KeyNotFoundException or InvalidOperationException)
        {
            throw new InvalidDataException("The packing settings in the safetensors header cannot be read.", ex);
        }
    }

    /// <summary>Reads the settings of a weight that is stored as <paramref name="type"/> with the shape <paramref name="stored"/>.</summary>
    public static PackedMatrix Parse(string name, byte[] settings, string type, int[] stored)
    {
        string format;
        int group, block;
        try
        {
            using var json = JsonDocument.Parse(settings);
            var root = json.RootElement;
            format = root.GetProperty("format").GetString() ?? "";
            bool rotated = format == W4A8 || root.TryGetProperty("convrot", out var flag) && flag.GetBoolean();
            group = !rotated ? 1 : root.TryGetProperty("convrot_groupsize", out var size) ? size.GetInt32() : 256;
            block = root.TryGetProperty("group_size", out var width) ? width.GetInt32() : Block;
        }
        catch (Exception ex) when (ex is JsonException or KeyNotFoundException or InvalidOperationException or FormatException)
        {
            throw new InvalidDataException($"The packing settings of safetensors tensor '{name}' cannot be read.", ex);
        }

        bool halfBytes = format is W4A8 or Nvfp4;
        bool typeFits = format switch { Int8 or W4A8 => type == "I8", Nvfp4 => type == "U8", _ => true };
        if (!typeFits || stored.Length == 0 || halfBytes && stored.Length != 2)
            throw new InvalidDataException($"Safetensors tensor '{name}' is not stored the way '{format}' says ({type}, {stored.Length} dimensions).");

        var packed = new PackedMatrix(format, halfBytes ? [stored[0], checked(2 * stored[1])] : (int[])stored.Clone(), group);
        if (group is not (1 or 4 or 16 or 64 or 256) || packed.Cols % group != 0)
            throw new InvalidDataException($"Safetensors tensor '{name}' has {packed.Cols} columns and a rotation of {group}.");
        if (halfBytes && (block != Block || packed.Cols % Block != 0))
            throw new NotSupportedException($"Safetensors tensor '{name}' has {packed.Cols} columns with a scale for each {block}; supported is {Block}.");
        return packed;
    }

    /// <summary>Whether the file holds the weight as whole numbers of 4 or 8 bits.</summary>
    public bool IsInteger => Format is Int8 or W4A8 or Nvfp4;

    /// <summary>The weights as 32-bit numbers, as they were before packing.</summary>
    /// <param name="bytes">Reads the weight tensor as it is stored.</param>
    /// <param name="floats">Reads the tensor whose name is the weight's plus this ending, such as "_scale"; the weight itself for "".</param>
    public float[] Unpack(string name, Func<byte[]> bytes, Func<string, float[]> floats)
    {
        float[] Read(string ending, long least)
        {
            float[] values = floats(ending);
            return values.Length >= least ? values : throw new InvalidDataException($"'{name}{ending}' has {values.Length} values; '{Format}' needs {least}.");
        }

        int cols = Cols, blocks = cols / Block;
        switch (Format)
        {
            case Int8:
            {
                float[] scales = Read("_scale", 1);
                if (scales.Length != 1) scales = Read("_scale", Rows);
                byte[] stored = bytes();
                return EachRow((r, row) =>
                {
                    TensorPrimitives.ConvertSaturating(MemoryMarshal.Cast<byte, sbyte>(stored.AsSpan(r * cols, cols)), row);
                    TensorPrimitives.Multiply(row, scales[scales.Length == 1 ? 0 : r], row);
                });
            }
            case W4A8:
            {
                // Each half byte, low half first, picks a level. ComfyUI multiplies with level times block scale rounded to 8 bits; so do we.
                float[] levels = Read("_codebook", 16), rowScales = Read("_s_channel", Rows), blockScales = Read("_s_rel", (long)Rows * blocks);
                byte[] stored = bytes();
                return EachRow((r, row) =>
                {
                    var codes = stored.AsSpan(r * (cols / 2), cols / 2);
                    for (int i = 0; i < row.Length; i++)
                    {
                        float level = levels[(codes[i / 2] >> (4 * (i % 2))) & 15] * blockScales[r * blocks + i / Block];
                        row[i] = Math.Clamp(MathF.Round(level), -127, 127) * rowScales[r];
                    }
                });
            }
            case Nvfp4:
            {
                // High half first. The block scales lie in the order in which NVIDIA's matrix product reads them.
                float whole = Read("_scale_2", 1)[0];
                float[] blockScales = Read("_scale", (Rows + 127L) / 128 * ((blocks + 3) / 4) * 512);
                byte[] stored = bytes();
                return EachRow((r, row) =>
                {
                    var codes = stored.AsSpan(r * (cols / 2), cols / 2);
                    for (int i = 0; i < row.Length; i++)
                        row[i] = Float4[(codes[i / 2] >> (4 * (1 - i % 2))) & 15] * (blockScales[Nvfp4ScaleIndex(r, i / Block, blocks)] * whole);
                });
            }
            case var _ when Format.StartsWith(Float8, StringComparison.Ordinal):
            {
                float[] weights = floats("");
                TensorPrimitives.Multiply(weights, Read("_scale", 1)[0], weights);
                return weights;
            }
            default:
                throw new NotSupportedException($"Safetensors tensor '{name}' is packed as '{Format}'; supported are {Int8}, {W4A8}, {Nvfp4} and {Float8}*.");
        }
    }

    private delegate void RowReader(int row, Span<float> weights);

    private float[] EachRow(RowReader read)
    {
        int cols = Cols;
        var result = new float[checked(Rows * cols)];
        Parallel.For(0, Rows, r =>
        {
            var row = result.AsSpan(r * cols, cols);
            read(r, row);
            Rotate(row, RotationGroup);
        });
        return result;
    }

    /// <summary>
    /// Multiplies each run of <paramref name="group"/> numbers (a power of four) by the Hadamard matrix that is built up from
    /// [1 1 1 -1; 1 1 -1 1; 1 -1 1 1; -1 1 1 1] / 2. It is its own inverse: the same step packs and unpacks.
    /// </summary>
    internal static void Rotate(Span<float> row, int group)
    {
        if (group == 1) return;
        TensorPrimitives.Multiply(row, 1 / MathF.Sqrt(group), row);
        for (int stride = 1; stride < group; stride *= 4)
            for (int at = 0; at < row.Length; at += 4 * stride)
            {
                Span<float> a = row.Slice(at, stride), b = row.Slice(at + stride, stride), c = row.Slice(at + 2 * stride, stride), d = row.Slice(at + 3 * stride, stride);
                int i = 0;
                for (; i <= stride - Vector<float>.Count; i += Vector<float>.Count)
                {
                    Vector<float> va = new(a[i..]), vb = new(b[i..]), vc = new(c[i..]), vd = new(d[i..]);
                    Vector<float> sum = va + vb, less = va - vb, sum2 = vc + vd, less2 = vc - vd;
                    (sum + less2).CopyTo(a[i..]);
                    (sum - less2).CopyTo(b[i..]);
                    (sum2 + less).CopyTo(c[i..]);
                    (sum2 - less).CopyTo(d[i..]);
                }
                for (; i < stride; i++)
                {
                    float sum = a[i] + b[i], less = a[i] - b[i], sum2 = c[i] + d[i], less2 = c[i] - d[i];
                    (a[i], b[i], c[i], d[i]) = (sum + less2, sum - less2, sum2 + less, sum2 - less);
                }
            }
    }

    /// <summary>Where the scale of a block lies: the table goes by tiles of 128 rows and 4 blocks, and in a tile by row modulo 32, then row / 32, then block.</summary>
    private static int Nvfp4ScaleIndex(int row, int block, int blocksPerRow) =>
        ((row / 128 * ((blocksPerRow + 3) / 4) + block / 4) * 32 + row % 32) * 16 + row % 128 / 32 * 4 + block % 4;

    /// <summary>The sixteen 4-bit floating-point numbers: a sign, two bits of exponent and one of fraction.</summary>
    private static readonly float[] Float4 = [0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0f, -0.5f, -1, -1.5f, -2, -3, -4, -6];
}
