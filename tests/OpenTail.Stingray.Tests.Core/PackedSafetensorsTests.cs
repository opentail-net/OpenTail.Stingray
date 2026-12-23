using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>Weights packed by ComfyUI's tools. Each test packs a matrix by the written description of the format, apart from the code that unpacks it.</summary>
public sealed class PackedSafetensorsTests
{
    private const string Rotated = """{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}""";

    [Fact]
    public void Rotation_IsTheHadamardMatrixAndItsOwnInverse()
    {
        float[] original = Weights(1, 512), row = (float[])original.Clone();
        PackedMatrix.Rotate(row, 256);
        AssertClose(TimesHadamard(original, 512), row, 1e-5f);
        PackedMatrix.Rotate(row, 256);
        AssertClose(original, row, 1e-5f);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Int8_GivesTheWeightsBack(bool rotated)
    {
        const int rows = 3, cols = 512;
        float[] weights = Weights(rows, cols), stored = rotated ? TimesHadamard(weights, cols) : weights, scales = new float[rows];
        var codes = new byte[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            scales[r] = stored.Skip(r * cols).Take(cols).Max(MathF.Abs) / 127;
            for (int i = 0; i < cols; i++) codes[r * cols + i] = (byte)(sbyte)MathF.Round(stored[r * cols + i] / scales[r]);
        }

        using var file = new PackedFile(rotated ? Rotated : """{"format": "int8_tensorwise"}""",
            ("m.weight", "I8", [rows, cols], codes), ("m.weight_scale", "F32", [rows, 1], Bytes(scales)));

        Assert.Equal([rows, cols], file.Loader.GetShape("m.weight"));
        AssertClose(weights, file.Loader.ReadF32("m.weight"), rotated ? 0.03f : scales.Max() * 0.501f); // without a rotation at most half a step
    }

    [Fact]
    public void W4A8_GivesTheWeightsBack()
    {
        // Two rotated weights in a byte, the first in the low half; the code picks a level, times a scale for 16 weights and one for the row.
        const int rows = 2, cols = 256;
        float[] levels = [.. Enumerable.Range(0, 16).Select(i => (i - 7.5f) / 7.5f)], rowScales = [0.01f, 0.02f];
        var codes = new byte[rows * cols / 2];
        var blockScales = new byte[rows * cols / 16];
        var rotated = new float[rows * cols];
        var random = new Random(4);
        for (int i = 0; i < blockScales.Length; i++) blockScales[i] = (byte)(0x60 + random.Next(16)); // 32 to 120 as 8-bit floating point
        for (int i = 0; i < rotated.Length; i++)
        {
            int code = random.Next(16);
            codes[i / 2] |= (byte)(i % 2 == 0 ? code : code << 4);
            int bits = blockScales[i / 16];
            float scale = (1 + (bits & 7) / 8f) * MathF.Pow(2, (bits >> 3) - 7);
            rotated[i] = MathF.Round(levels[code] * scale) * rowScales[i / cols];
        }

        using var file = new PackedFile("""{"format": "asym_w4a8_int8"}""",
            ("m.weight", "I8", [rows, cols / 2], codes), ("m.weight_codebook", "F32", [16], Bytes(levels)),
            ("m.weight_s_channel", "F32", [rows], Bytes(rowScales)), ("m.weight_s_rel", "F8_E4M3", [rows, cols / 16], blockScales));

        Assert.Equal([rows, cols], file.Loader.GetShape("m.weight"));
        AssertClose(TimesHadamard(rotated, cols), file.Loader.ReadF32("m.weight"), 1e-4f);
    }

    [Fact]
    public void Nvfp4_GivesTheWeightsBack_FromScalesInNvidiasOrder()
    {
        // More than 128 rows and more than 4 blocks: the table of scales then has several tiles.
        const int rows = 130, cols = 96, blocks = cols / 16;
        float[] values = [0, 0.5f, 1, 1.5f, 2, 3, 4, 6];
        const float whole = 0.001f;
        var random = new Random(5);
        var codes = new byte[rows * cols / 2];
        var expected = new float[rows * cols];
        var scaleBits = new byte[rows, blocks];
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < blocks; b++) scaleBits[r, b] = (byte)(0x38 + random.Next(40));
        for (int i = 0; i < expected.Length; i++)
        {
            int code = random.Next(16), bits = scaleBits[i / cols, i % cols / 16];
            codes[i / 2] |= (byte)(i % 2 == 0 ? code << 4 : code);
            expected[i] = (code >= 8 ? -1 : 1) * values[code & 7] * (1 + (bits & 7) / 8f) * MathF.Pow(2, (bits >> 3) - 7) * whole;
        }

        var table = new List<byte>();
        for (int tileRow = 0; tileRow < 256; tileRow += 128)
            for (int tileBlock = 0; tileBlock < 8; tileBlock += 4)
                for (int r = 0; r < 32; r++)
                    for (int quarter = 0; quarter < 4; quarter++)
                        for (int b = 0; b < 4; b++)
                        {
                            int row = tileRow + 32 * quarter + r, block = tileBlock + b;
                            table.Add(row < rows && block < blocks ? scaleBits[row, block] : (byte)0);
                        }

        using var file = new PackedFile("""{"format":"nvfp4","full_precision_matrix_mult":false}  """,
            ("m.weight", "U8", [rows, cols / 2], codes), ("m.weight_scale", "F8_E4M3", [256, 8], [.. table]),
            ("m.weight_scale_2", "F32", [], Bytes([whole])), ("m.input_scale", "F32", [], Bytes([1])));

        Assert.Equal([rows, cols], file.Loader.GetShape("m.weight"));
        AssertClose(expected, file.Loader.ReadF32("m.weight"), 1e-6f);
    }

    [Fact]
    public void ScaledFloat8_IsMultipliedByItsScale()
    {
        using var file = new PackedFile("""{"format": "float8_e4m3fn"}""",
            ("m.weight", "F8_E4M3", [1, 2], [0x38, 0xC0]), ("m.weight_scale", "F32", [], Bytes([0.25f]))); // 1 and -2

        Assert.Equal([0.25f, -0.5f], file.Loader.ReadF32("m.weight"));
        Assert.False(file.Loader.IsPacked("m.weight"));
    }

    [Fact]
    public void APackedWeight_IsOneTensorNamedByItsPacking()
    {
        using var file = new PackedFile(Rotated, ("m.weight", "I8", [1, 256], new byte[256]), ("m.weight_scale", "F32", [1, 1], Bytes([1])),
            ("m.bias", "F32", [1], Bytes([3])), ("other.weight_scale", "F32", [1], Bytes([2])));

        Assert.Equal(["m.bias", "m.weight", "other.weight_scale"], file.Loader.TensorNames.Order(StringComparer.Ordinal));
        Assert.Equal("int8_tensorwise", file.Loader.GetDtype("m.weight"));
        Assert.True(file.Loader.IsPacked("m.weight"));
        Assert.False(file.Loader.IsPacked("m.bias"));
        Assert.Equal([3f], file.Loader.ReadF32("m.bias"));
    }

    [Fact]
    public void SettingsInTheHeader_CountLikeThoseBesideTheWeight()
    {
        (string, string, int[], byte[])[] tensors = [("m.weight", "I8", [1, 256], [.. Enumerable.Range(0, 256).Select(i => (byte)i)]), ("m.weight_scale", "F32", [1, 1], Bytes([0.5f])),
            ("m.input_scale", "F32", [], Bytes([7])), ("other.weight", "F32", [1], Bytes([2])), ("other.weight_scale", "F32", [1], Bytes([2]))];
        using var beside = new PackedFile(Rotated, tensors);
        using var header = new PackedFile("""{"format_version": "1.0", "layers": {"m": """ + Rotated + """, "absent": {"format": "nvfp4"}}}""", inHeader: true, tensors);

        Assert.Equal(["m.weight", "other.weight", "other.weight_scale"], header.Loader.TensorNames.Order(StringComparer.Ordinal));
        Assert.True(header.Loader.IsPacked("m.weight"));
        Assert.False(header.Loader.IsPacked("other.weight"));
        Assert.Equal(beside.Loader.ReadF32("m.weight"), header.Loader.ReadF32("m.weight"));
    }

    [Theory]
    [InlineData("not json")]
    [InlineData("{}")]
    [InlineData("""{"layers": 3}""")]
    public void BrokenSettingsInTheHeader_AreRefused(string settings) =>
        Assert.Throws<InvalidDataException>(() => new PackedFile(settings, inHeader: true, ("m.weight", "F32", [1], Bytes([1]))));

    [Fact]
    public void AnUnknownPacking_IsNamedAndNotRead()
    {
        using var file = new PackedFile("""{"format": "future_w2"}""", ("m.weight", "U8", [1, 4], new byte[4]));

        Assert.Equal("future_w2", file.Loader.GetDtype("m.weight"));
        Assert.Contains("future_w2", Assert.Throws<NotSupportedException>(() => file.Loader.ReadF32("m.weight")).Message);
    }

    [Theory]
    [InlineData("not json", 256)]
    [InlineData("""{"convrot": true}""", 256)]
    [InlineData("""{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 32}""", 256)]
    [InlineData(Rotated, 128)]
    public void BrokenSettings_AreRefused(string settings, int cols)
    {
        using var file = new PackedFile(settings, ("m.weight", "I8", [1, cols], new byte[cols]), ("m.weight_scale", "F32", [1], Bytes([1])));

        Assert.Throws<InvalidDataException>(() => file.Loader.ReadF32("m.weight"));
    }

    [Fact]
    public void TooFewScales_AreRefused()
    {
        using var file = new PackedFile("""{"format": "int8_tensorwise"}""", ("m.weight", "I8", [3, 4], new byte[12]), ("m.weight_scale", "F32", [2], Bytes([1, 1])));

        Assert.Throws<InvalidDataException>(() => file.Loader.ReadF32("m.weight"));
    }

    private static float[] Weights(int rows, int cols)
    {
        var random = new Random(3);
        var weights = new float[rows * cols];
        for (int i = 0; i < weights.Length; i++) weights[i] = random.NextSingle() - 0.5f;
        weights[7] = 4; // the single large weight that the rotation is for
        return weights;
    }

    /// <summary>Each run of 256 numbers times the matrix whose entry is the product, over the four base-4 digits, of -1/2 where the digits add up to 3 and 1/2 elsewhere.</summary>
    private static float[] TimesHadamard(float[] weights, int cols)
    {
        var result = new float[weights.Length];
        for (int i = 0; i < weights.Length; i++)
            for (int j = 0; j < 256; j++)
            {
                float entry = 1;
                for (int digit = 0; digit < 8; digit += 2) entry *= ((i % cols % 256 >> digit) & 3) + ((j >> digit) & 3) == 3 ? -0.5f : 0.5f;
                result[i] += entry * weights[i / 256 * 256 + j];
            }
        return result;
    }

    private static byte[] Bytes(float[] values) => MemoryMarshal.AsBytes<float>(values).ToArray();

    private static void AssertClose(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        Assert.Contains(actual, v => v != 0);
        for (int i = 0; i < expected.Length; i++) Assert.True(MathF.Abs(expected[i] - actual[i]) <= tolerance, $"[{i}] {expected[i]} but {actual[i]}");
    }

    private sealed class PackedFile : IDisposable
    {
        private readonly string _path = Path.Combine(Path.GetTempPath(), $"stingray-packed-{Guid.NewGuid():N}.safetensors");

        public SafetensorsLoader Loader { get; }

        public PackedFile(string settings, params (string Name, string Type, int[] Shape, byte[] Data)[] tensors) : this(settings, inHeader: false, tensors) { }

        public PackedFile(string settings, bool inHeader, params (string Name, string Type, int[] Shape, byte[] Data)[] tensors)
        {
            byte[] config = Encoding.UTF8.GetBytes(settings);
            var entries = new List<string>();
            var data = new List<byte>();
            if (inHeader) entries.Add($"\"__metadata__\":{{\"_quantization_metadata\":\"{System.Text.Json.JsonEncodedText.Encode(settings)}\"}}");
            else tensors = [.. tensors, ("m.comfy_quant", "U8", [config.Length], config)];
            foreach (var (name, type, shape, bytes) in tensors)
            {
                entries.Add($"\"{name}\":{{\"dtype\":\"{type}\",\"shape\":[{string.Join(',', shape)}],\"data_offsets\":[{data.Count},{data.Count + bytes.Length}]}}");
                data.AddRange(bytes);
            }
            byte[] header = Encoding.UTF8.GetBytes($"{{{string.Join(',', entries)}}}");
            File.WriteAllBytes(_path, [.. BitConverter.GetBytes((long)header.Length), .. header, .. data]);
            try { Loader = SafetensorsLoader.Open(_path); }
            catch
            {
                File.Delete(_path);
                throw;
            }
        }

        public void Dispose()
        {
            Loader.Dispose();
            File.Delete(_path);
        }
    }
}
