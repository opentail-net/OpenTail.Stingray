using System.Buffers.Binary;

namespace OpenTail.Stingray.Audio.VibeVoice;

/// <summary>
/// A voice for a speaker who brings no clip: what the acoustic encoder makes of a few seconds of clean speech. The makers' own demo gives every speaker a clip. Without one the model makes a
/// speaker up, and too often one with music or noise around the voice (2026-12-27: 2.8 and 3.6 of 5 for naturalness, against 4.2 and 4.3 with a clip). The encoder is the same in the 1.5B
/// and the 7B, bit for bit, so these serve both. The clips, 11 to 13 s each, were made here with Kokoro-82M (Apache-2.0) and its voices af_heart, am_michael, af_bella, bm_george, bf_emma and
/// am_puck.
/// </summary>
/// <param name="Latents">[latent][frame], as <see cref="VibeVoiceTokenizerEncoder"/> gives them.</param>
internal sealed record VibeVoiceSpeaker(string Name, float[][] Latents)
{
    private const int LatentSize = 64;

    private static readonly Lazy<VibeVoiceSpeaker[]> s_all = new(() =>
    {
        using Stream file = typeof(VibeVoiceSpeaker).Assembly.GetManifestResourceStream("OpenTail.Stingray.Audio.VibeVoice.voices.bin")
            ?? throw new InvalidOperationException("VibeVoice's speakers are missing from this build.");
        return [.. Read(file)];
    });

    /// <summary>The built-in speakers, in the order in which a conversation uses them.</summary>
    public static IReadOnlyList<VibeVoiceSpeaker> All => s_all.Value;

    /// <summary>
    /// The voices of a conversation of <paramref name="speakers"/> people of whom the first <paramref name="clips"/> bring their own: null for those, and for the others the built-in ones in
    /// their order, <paramref name="voice"/> first. Nothing, or the request's default <c>af_heart</c> (a Kokoro name), is the usual order; <c>random</c> is null for everybody: the model
    /// makes its speakers up.
    /// </summary>
    public static VibeVoiceSpeaker?[] Choose(string? voice, int speakers, int clips)
    {
        var chosen = new VibeVoiceSpeaker?[speakers];
        if (voice is "random") return chosen;
        VibeVoiceSpeaker? first = null;
        if (!string.IsNullOrWhiteSpace(voice) && voice is not "af_heart")
            first = All.FirstOrDefault(one => one.Name.Equals(voice.Trim(), StringComparison.OrdinalIgnoreCase))
                ?? throw new ArgumentException($"VibeVoice has no speaker '{voice}'. It has {string.Join(", ", All.Select(one => one.Name))}; or 'random' for a voice that the model makes up.");
        VibeVoiceSpeaker[] order = first is null ? [.. All] : [first, .. All.Where(one => one != first)];
        for (int speaker = clips; speaker < speakers; speaker++) chosen[speaker] = order[(speaker - clips) % order.Length];
        return chosen;
    }

    /// <summary>For each speaker the length of the name, the name in ASCII, the frames, and 64 half-precision numbers for every frame; all little-endian.</summary>
    public static IEnumerable<VibeVoiceSpeaker> Read(Stream file)
    {
        using var reader = new BinaryReader(file, Encoding.ASCII, leaveOpen: true);
        var row = new byte[2 * LatentSize];
        while (file.Position < file.Length)
        {
            string name = Encoding.ASCII.GetString(reader.ReadBytes(reader.ReadByte()));
            int frames = reader.ReadUInt16();
            float[][] latents = [.. Enumerable.Range(0, LatentSize).Select(_ => new float[frames])];
            for (int t = 0; t < frames; t++)
            {
                file.ReadExactly(row);
                for (int c = 0; c < LatentSize; c++) latents[c][t] = (float)BinaryPrimitives.ReadHalfLittleEndian(row.AsSpan(2 * c));
            }
            yield return new VibeVoiceSpeaker(name, latents);
        }
    }

    /// <summary>Writes what <see cref="Read"/> reads.</summary>
    public void Write(Stream file)
    {
        using var writer = new BinaryWriter(file, Encoding.ASCII, leaveOpen: true);
        writer.Write((byte)Name.Length);
        writer.Write(Encoding.ASCII.GetBytes(Name));
        writer.Write((ushort)Latents[0].Length);
        for (int t = 0; t < Latents[0].Length; t++)
            foreach (float[] row in Latents) writer.Write((Half)row[t]);
    }
}
