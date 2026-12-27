using System.Buffers.Binary;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using OpenTail.Stingray.Diffusion;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class Mp4WriterTests(ITestOutputHelper output)
{
    private const int Width = 70, Height = 50, Pictures = 5; // neither divides by 16, so the squares reach over the edge

    /// <summary>Noise, black and white points, a slope, three colours and small fields: together they reach every kind of prediction and nearly every code.</summary>
    private static float[] Picture(int number)
    {
        var random = new Random(number);
        var rgb = new float[3 * Width * Height];
        for (int i = 0; i < rgb.Length; i++)
        {
            int colour = i / (Width * Height), y = i / Width % Height, x = i % Width;
            rgb[i] = number switch
            {
                0 => random.NextSingle(),
                1 => random.Next(2),
                2 => (x + y) / 118f,
                3 => (colour == 0 ? x : colour == 1 ? y : 60 - y) / 70f,
                _ => (x / 5 + y / 3) % 2,
            };
        }
        return rgb;
    }

    private static byte[] Clip(int quantizer)
    {
        var writer = new Mp4Writer(Width, Height, 24, quantizer);
        for (int i = 0; i < Pictures; i++) writer.Add(Picture(i));
        using var file = new MemoryStream();
        writer.Save(file);
        return file.ToArray();
    }

    /// <summary>An independent decoder must give exactly the points that the encoder predicts from, or errors would add up across a picture.</summary>
    [Theory]
    [InlineData(12)]
    [InlineData(18)]
    [InlineData(31)]
    [InlineData(38)]
    [InlineData(40)]
    public void Ffmpeg_DecodesWhatTheEncoderExpects(int quantizer)
    {
        string path = Path.Combine(Path.GetTempPath(), $"stingray-clip-{Guid.NewGuid():N}.mp4");
        try
        {
            File.WriteAllBytes(path, Clip(quantizer));
            var start = new ProcessStartInfo("ffmpeg") { RedirectStandardOutput = true, UseShellExecute = false };
            foreach (string argument in (string[])["-v", "error", "-xerror", "-skip_loop_filter", "all", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]) start.ArgumentList.Add(argument);
            Process? ffmpeg = null;
            try { ffmpeg = Process.Start(start); } catch (System.ComponentModel.Win32Exception) { }
            Assert.SkipWhen(ffmpeg is null, "ffmpeg is not installed");
            using var decoded = new MemoryStream();
            ffmpeg!.StandardOutput.BaseStream.CopyTo(decoded);
            ffmpeg.WaitForExit();
            Assert.Equal(0, ffmpeg.ExitCode);

            var encoder = new H264PictureEncoder(Width, Height, 24, quantizer);
            using var expected = new MemoryStream();
            for (int i = 0; i < Pictures; i++)
            {
                encoder.Encode(Picture(i), Width, i);
                var (brightness, blue, red) = encoder.Decoded;
                for (int y = 0; y < Height; y++) expected.Write(brightness, y * 80, Width);
                for (int y = 0; y < Height / 2; y++) expected.Write(blue, y * 40, Width / 2);
                for (int y = 0; y < Height / 2; y++) expected.Write(red, y * 40, Width / 2);
            }
            Assert.Equal(expected.ToArray(), decoded.ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>For PCs without ffmpeg: the very files that it decoded exactly on 2026-12-27.</summary>
    [Theory]
    [InlineData(12, "51FA988C67C9AE5D49F8E780EF6FA61835A6B7E95BD2A04A11AA9DE4053EBC36")]
    [InlineData(40, "3B228064C7278640C4E14B73DA6E68650FEE1580560E09FDC79D21F30C979BB7")]
    public void Clip_IsTheOneThatWasChecked(int quantizer, string hash)
    {
        string got = Convert.ToHexString(SHA256.HashData(Clip(quantizer)));
        output.WriteLine($"{quantizer}: {got}");
        Assert.Equal(hash, got);
    }

    [Fact]
    public void Boxes_AddUpAndPointAtThePictures()
    {
        byte[] file = Clip(18);
        var found = new Dictionary<string, (int At, int Length)>();
        void Walk(int at, int end)
        {
            while (at < end)
            {
                int length = BinaryPrimitives.ReadInt32BigEndian(file.AsSpan(at));
                string type = Encoding.ASCII.GetString(file, at + 4, 4);
                Assert.InRange(length, 8, end - at);
                found[type] = (at + 8, length - 8);
                if (type is "moov" or "trak" or "mdia" or "minf" or "stbl") Walk(at + 8, at + length);
                at += length;
            }
            Assert.Equal(end, at);
        }
        Walk(0, file.Length);
        int Number(string box, int at) => BinaryPrimitives.ReadInt32BigEndian(file.AsSpan(found[box].At + at));

        Assert.Equal(found["mdat"].At, Number("stco", 8));
        Assert.Equal(Pictures, Number("stsz", 8));
        int first = Number("stco", 8), total = 0;
        for (int i = 0; i < Pictures; i++)
        {
            Assert.Equal(Number("stsz", 12 + 4 * i) - 4, BinaryPrimitives.ReadInt32BigEndian(file.AsSpan(first + total)));
            total += Number("stsz", 12 + 4 * i);
        }
        Assert.Equal(found["mdat"].Length, total);
        Assert.Equal(Pictures * 1000 / 24, Number("mvhd", 16)); // milliseconds
    }

    /// <summary>No code of a table begins with another one's bits, or a decoder could not tell them apart. A mistyped entry would very likely break this.</summary>
    [Fact]
    public void Codes_CanBeToldApart()
    {
        void Check(ReadOnlySpan<byte> codes, ReadOnlySpan<byte> lengths, string table)
        {
            for (int a = 0; a < codes.Length; a++)
            {
                if (lengths[a] == 0) continue;
                Assert.True(codes[a] < 1 << lengths[a], table);
                for (int b = 0; b < codes.Length; b++)
                    Assert.False(a != b && lengths[b] >= lengths[a] && codes[b] >> (lengths[b] - lengths[a]) == codes[a], $"{table}: {a} and {b}");
            }
        }
        for (int i = 0; i < 3; i++) Check(H264Bits.CountCodes.Slice(i * 68, 68), H264Bits.CountLengths.Slice(i * 68, 68), $"count {i}");
        Check(H264Bits.ColourCountCodes, H264Bits.ColourCountLengths, "colour count");
        for (int i = 0; i < 15; i++) Check(H264Bits.ZerosCodes[i], H264Bits.ZerosLengths[i], $"zeros {i}");
        for (int i = 0; i < 3; i++) Check(H264Bits.ColourZerosCodes[i], H264Bits.ColourZerosLengths[i], $"colour zeros {i}");
        for (int i = 0; i < 7; i++) Check(H264Bits.RunCodes[i], H264Bits.RunLengths[i], $"runs {i}");
    }

    [Fact]
    public void WrongUse_IsRefused()
    {
        Assert.Throws<ArgumentException>(() => new Mp4Writer(16, 16, 24).Add(new float[3]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Mp4Writer(16, 16, 24, quantizer: 5));
        Assert.Throws<InvalidOperationException>(() => new Mp4Writer(16, 16, 24).Save(Stream.Null));
    }
}
