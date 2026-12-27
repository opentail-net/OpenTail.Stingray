using System.Buffers.Binary;
using System.Text;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// A clip as an MP4 file that ordinary players and browsers open, without another program: H.264 from <see cref="H264PictureEncoder"/> in the boxes of ISO/IEC 14496-12, the index before
/// the pictures. Pictures are coded as they come and only the result is kept, so a long clip needs little memory.
/// </summary>
public sealed class Mp4Writer
{
    /// <summary>Hardly to be told from the original; a picture of 640x352 took 35 KB, a clip of five seconds about 4 MB.</summary>
    public const int DefaultQuantizer = 18;

    private const int TicksPerPicture = 512;

    private readonly int _width, _height, _picturesPerSecond;
    private readonly H264PictureEncoder _encoder;
    private readonly List<byte[]> _pictures = [];

    public Mp4Writer(int width, int height, int picturesPerSecond, int quantizer = DefaultQuantizer)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(picturesPerSecond, 1);
        (_width, _height, _picturesPerSecond) = (width, height, picturesPerSecond);
        _encoder = new H264PictureEncoder(width, height, picturesPerSecond, quantizer);
    }

    /// <summary>The next picture, [3, height, width] in 0..1.</summary>
    public void Add(ReadOnlySpan<float> rgb)
    {
        if (rgb.Length != 3 * _width * _height) throw new ArgumentException($"Picture has {rgb.Length} values, expected 3 x {_height} x {_width}.", nameof(rgb));
        _pictures.Add(_encoder.Encode(rgb, _width, _pictures.Count));
    }

    public void Save(string path)
    {
        if (Path.GetDirectoryName(Path.GetFullPath(path)) is { Length: > 0 } folder) Directory.CreateDirectory(folder);
        using var file = File.Create(path);
        Save(file);
    }

    public void Save(Stream to)
    {
        if (_pictures.Count == 0) throw new InvalidOperationException("A clip needs at least one picture.");
        long size = _pictures.Sum(picture => picture.Length + 4L);
        if (size > uint.MaxValue - (1 << 24)) throw new InvalidOperationException("The clip is larger than 4 GB.");
        byte[] type = Box("ftyp", Text("isom"), Number(512), Text("isomiso2avc1mp41"));
        int indexLength = Index(0).Length;
        to.Write(type);
        to.Write(Index(type.Length + indexLength + 8));
        to.Write(Number((uint)(size + 8)));
        to.Write("mdat"u8);
        foreach (var picture in _pictures)
        {
            to.Write(Number((uint)picture.Length));
            to.Write(picture);
        }
    }

    /// <summary>Everything about the clip but its pictures, which start at <paramref name="firstPicture"/> in the file.</summary>
    private byte[] Index(int firstPicture)
    {
        uint count = (uint)_pictures.Count, scale = (uint)(_picturesPerSecond * TicksPerPicture), length = count * TicksPerPicture, milliseconds = (uint)(count * 1000L / _picturesPerSecond);
        int width = _width & ~1, height = _height & ~1;
        byte[] none = Number(0), one = Number(1), upright = Numbers(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000);
        byte[] sequence = _encoder.SequenceParameters, picture = _encoder.PictureParameters;

        byte[] decoder = Box("avcC", [1, sequence[1], sequence[2], sequence[3], 0xFF, 0xE1], Short(sequence.Length), sequence, [1], Short(picture.Length), picture);
        byte[] colours = Box("colr", Text("nclx"), Short(1), Short(1), Short(1), [0]);
        byte[] entry = Box("avc1", new byte[6], Short(1), new byte[16], Short(width), Short(height), Numbers(0x480000, 0x480000, 0), Short(1), new byte[32], Short(24), [0xFF, 0xFF], decoder, colours);
        byte[] sizes = Numbers([.. _pictures.Select(p => (uint)p.Length + 4)]);
        byte[] table = Box("stbl",
            Box("stsd", none, one, entry),
            Box("stts", none, one, Numbers(count, TicksPerPicture)),
            Box("stsc", none, one, Numbers(1, count, 1)),
            Box("stsz", none, none, Number(count), sizes),
            Box("stco", none, one, Number((uint)firstPicture)));
        byte[] media = Box("mdia",
            Box("mdhd", none, none, none, Numbers(scale, length), Short(0x55C4), Short(0)), // no language
            Box("hdlr", none, none, Text("vide"), new byte[12], Text("Video\0")),
            Box("minf", Box("vmhd", one, new byte[8]), Box("dinf", Box("dref", none, one, Box("url ", one))), table));
        byte[] track = Box("trak",
            Box("tkhd", Number(3), none, none, one, none, Number(milliseconds), new byte[8], new byte[8], upright, Numbers((uint)width << 16, (uint)height << 16)),
            media);
        return Box("moov", Box("mvhd", none, none, none, Numbers(1000, milliseconds, 0x10000), Short(0x100), new byte[10], upright, new byte[24], Number(2)), track);
    }

    private static byte[] Box(string type, params ReadOnlySpan<byte[]> parts)
    {
        int length = 8;
        foreach (var part in parts) length += part.Length;
        var box = new byte[length];
        BinaryPrimitives.WriteInt32BigEndian(box, length);
        Encoding.ASCII.GetBytes(type, box.AsSpan(4));
        int at = 8;
        foreach (var part in parts)
        {
            part.CopyTo(box, at);
            at += part.Length;
        }
        return box;
    }

    private static byte[] Text(string text) => Encoding.ASCII.GetBytes(text);

    private static byte[] Number(uint value) => Numbers(value);

    private static byte[] Numbers(params ReadOnlySpan<uint> values)
    {
        var bytes = new byte[4 * values.Length];
        for (int i = 0; i < values.Length; i++) BinaryPrimitives.WriteUInt32BigEndian(bytes.AsSpan(4 * i), values[i]);
        return bytes;
    }

    private static byte[] Short(int value) => [(byte)(value >> 8), (byte)value];
}
