using System.Buffers.Binary;

namespace OpenTail.Stingray.Audio.Dia;

/// <summary>
/// Speech for Dia to go on from: the words, tagged, and the codes of their sound. The model has no voices of its own and draws new speakers for every request; a line of a few words alone gives
/// it so little to go by that it often makes noise instead (2026-12-26). After a conversation that went well, the same two speakers say the new text.
/// </summary>
/// <param name="Text">What is said, for example <c>[S1] Good morning. [S2] Hello.</c></param>
/// <param name="Codes">[frame][codebook], values from 0 to 1023.</param>
internal sealed record DiaVoice(string Text, int[][] Codes)
{
    private static readonly Lazy<DiaVoice> s_standard = new(() =>
    {
        using Stream file = typeof(DiaVoice).Assembly.GetManifestResourceStream("OpenTail.Stingray.Audio.Dia.voice.bin") ?? throw new InvalidOperationException("Dia's voice is missing from this build.");
        return Read(file);
    });

    /// <summary>
    /// The two speakers of a request that brings none: 7 s, made with Kokoro-82M (Apache-2.0; its voices af_heart and am_michael) and turned into codes with the encoder of Dia's codec. The model
    /// takes over the quality of what it goes on from: after a conversation of its own, as before 2026-12-27, everything it said was rougher. One line is an excited one on purpose. Without it
    /// calm speech was as good as now, and excited speech came out shrill.
    /// </summary>
    public static DiaVoice Standard => s_standard.Value;

    /// <summary>The length of the text in bytes, the text, then nine 16-bit codes for every frame, all little-endian.</summary>
    public static DiaVoice Read(Stream file)
    {
        using var all = new MemoryStream();
        file.CopyTo(all);
        ReadOnlySpan<byte> bytes = all.ToArray();
        int text = BinaryPrimitives.ReadInt32LittleEndian(bytes);
        ReadOnlySpan<byte> codes = bytes[(4 + text)..];
        var frames = new int[codes.Length / (2 * DiaArchitecture.Channels)][];
        for (int t = 0, at = 0; t < frames.Length; t++)
        {
            frames[t] = new int[DiaArchitecture.Channels];
            for (int c = 0; c < DiaArchitecture.Channels; c++, at += 2) frames[t][c] = BinaryPrimitives.ReadUInt16LittleEndian(codes[at..]);
        }
        return new DiaVoice(Encoding.UTF8.GetString(bytes.Slice(4, text)), frames);
    }

    /// <summary>Writes what <see cref="Read"/> reads.</summary>
    public void Write(Stream file)
    {
        using var writer = new BinaryWriter(file, Encoding.UTF8, leaveOpen: true);
        byte[] text = Encoding.UTF8.GetBytes(Text);
        writer.Write(text.Length);
        writer.Write(text);
        foreach (int[] frame in Codes)
            foreach (int code in frame) writer.Write((ushort)code);
    }
}
