using System.Security.Cryptography;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

/// <summary>
/// The JPEG reader against libjpeg-turbo 3.1.4.1 (through Pillow 12.3.0, 2026-12-24): the pixels must be the same, byte for byte. The files are one small made-up
/// picture in each variant; <c>baseline-440</c> is a 4:2:2 file whose header has the factors turned round, <c>turned-1</c> to <c>-8</c> carry the EXIF orientations.
/// </summary>
public class JpegDecoderTests
{
    private static byte[] File(string name) => System.IO.File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "TestData", "Jpeg", name + ".jpg"));

    [Theory]
    [InlineData("baseline-420", 75, 53, "cf5d8dcee3e6f51746809671007b31f3c6fea1c8d00b5087a574f1b1e7d0af4e")]
    [InlineData("baseline-422", 75, 53, "79437b5f4220acfe98d5ecd97750551fa507c59a62dd983f5f312adf97f0014c")]
    [InlineData("baseline-440", 64, 64, "d8a2ff7cff82ecca69f6c65d210c7fd5bd7879fd56070212a58848efc4b7f712")]
    [InlineData("baseline-444", 75, 53, "3590f1c79dec71f29dcb6a011f4d6a0fc3f87a720b6bec15189624b49e613e41")]
    [InlineData("grey-progressive", 75, 53, "9d6724863934cfcda0472b8bd7e46ee99cd1fd714079bf26e4b35b5865ee01ce")]
    [InlineData("grey", 75, 53, "9d6724863934cfcda0472b8bd7e46ee99cd1fd714079bf26e4b35b5865ee01ce")]
    [InlineData("low-quality", 75, 53, "0b9c52f7bfdbdba668c2f717c5ba19a07ad65c40cb98d2c86463c11f9e498f11")]
    [InlineData("narrow", 3, 20, "c401b9e0a6dc8cd1be1c25ab0759e8f5a1d762fce555297a2e07115f87e6f5e0")]
    [InlineData("one-pixel", 1, 1, "ec49627cf3dc90fc919d1dd3fbc47bd346b3f7a615017e9019a1ef13180254ad")]
    [InlineData("progressive-420", 75, 53, "cf5d8dcee3e6f51746809671007b31f3c6fea1c8d00b5087a574f1b1e7d0af4e")]
    [InlineData("progressive-444", 75, 53, "b1e763e570ae20f418213482d16867958584cef22fe3c09fbf51250bb37f669e")]
    [InlineData("restart-progressive", 75, 53, "cf5d8dcee3e6f51746809671007b31f3c6fea1c8d00b5087a574f1b1e7d0af4e")]
    [InlineData("restart", 75, 53, "cf5d8dcee3e6f51746809671007b31f3c6fea1c8d00b5087a574f1b1e7d0af4e")]
    [InlineData("rgb", 75, 53, "6392330b2e06de4c3ab2e9c1c4787b02c02e492f85c927ec0344508797bd62eb")]
    [InlineData("turned-1", 40, 24, "4e0f90b5a1755d04a50292f37ae842536baad226b04d2761e6619fad56f4a6a5")]
    [InlineData("turned-2", 40, 24, "883ad59b6ee7479ac2810aa9a8d10ebea2bd2916327a4b9dff8094624cc139c9")]
    [InlineData("turned-3", 40, 24, "33a01d7cb65e8daa2c19c4233b5675eceb3a0c20b6ce8376d270e005541dd82c")]
    [InlineData("turned-4", 40, 24, "028c1116a7a009615280dde4b3a78e58730a561a4cfc28e384668bbe264dcda2")]
    [InlineData("turned-5", 24, 40, "864e56702b9ae2ab4dc3e244666cd6cdbf6b5e68ba9295b2d07ef668d376b815")]
    [InlineData("turned-6", 24, 40, "d29d4d9d84038e6195ff9e1cd8667aa220d5cd1ab524236ff8b38411f90b654d")]
    [InlineData("turned-7", 24, 40, "8873b53d7675c60ba76e98cf155a467ca88de896ed1bbb571b8d6e472eee2aee")]
    [InlineData("turned-8", 24, 40, "4576e708e947f59e4c6433cad51378bf64f190201b8996cfa3992503518a14a8")]
    public void PixelsAreLibjpegTurbos(string name, int width, int height, string sha256)
    {
        byte[] rgb = ImageIO.LoadRgb(new MemoryStream(File(name)), out int w, out int h);
        Assert.Equal((width, height), (w, h));
        Assert.Equal(sha256, Convert.ToHexStringLower(SHA256.HashData(rgb)));
    }

    [Theory]
    [InlineData("baseline-420")]
    [InlineData("progressive-420")]
    [InlineData("restart")]
    public void AFileThatIsCutShortIsRefused(string name)
    {
        byte[] whole = File(name);
        for (int length = 3; length < whole.Length - 2; length += 7)
            Assert.Throws<InvalidDataException>(() => ImageIO.LoadRgb(new MemoryStream(whole, 0, length), out _, out _));
    }

    /// <summary>The server decodes what strangers send: whatever the bytes, the answer is a picture or one of the two exceptions that mean "refused".</summary>
    [Theory]
    [InlineData("baseline-420")]
    [InlineData("progressive-420")]
    [InlineData("restart-progressive")]
    [InlineData("grey-progressive")]
    [InlineData("turned-6")]
    public void DamagedFilesAreReadOrRefusedAndNeverCrash(string name)
    {
        byte[] whole = File(name);
        // Without the size, which would only make some rounds slow.
        int frame = whole.AsSpan().IndexOf([(byte)0xFF, name.Contains("progressive") ? (byte)0xC2 : (byte)0xC0]);
        var random = new Random(7);
        int read = 0, refused = 0;
        for (int round = 0; round < 1500; round++)
        {
            var damaged = (byte[])whole.Clone();
            for (int n = random.Next(1, 5); n > 0; n--)
                if (random.Next(3, damaged.Length) is var at && (at < frame + 5 || at > frame + 8))
                    damaged[at] = (byte)random.Next(256);
            try { ImageIO.LoadRgb(new MemoryStream(damaged), out _, out _); read++; }
            catch (Exception ex) when (ex is InvalidDataException or NotSupportedException) { refused++; }
        }
        Assert.True(read > 0 && refused > 0, $"{read} read, {refused} refused");
    }

    [Fact]
    public void KindsThatAreNotSupportedAreNamed()
    {
        Assert.Contains("CMYK", Refusal(d => d[Frame(d) + 9] = 4).Message);
        Assert.Contains("8-bit", Refusal(d => d[Frame(d) + 4] = 12).Message);
        Assert.Contains("arithmetic", Refusal(d => d[Frame(d) + 1] = 0xC9).Message);
        // 65535 x 65535 in a file of 3 KB is refused before the memory for it is asked for.
        Assert.Contains("65535x65535", Refusal(d => d.AsSpan(Frame(d) + 5, 4).Fill(0xFF)).Message);

        static int Frame(byte[] data) => data.AsSpan().IndexOf([(byte)0xFF, (byte)0xC0]);
        static Exception Refusal(Action<byte[]> change)
        {
            byte[] data = File("baseline-420");
            change(data);
            return Assert.ThrowsAny<Exception>(() => ImageIO.LoadRgb(new MemoryStream(data), out _, out _));
        }
    }
}
