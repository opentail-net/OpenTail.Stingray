using System.Buffers.Binary;
using System.Text.Json;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>OpenAI chat input_audio parts containing bounded 16 kHz mono PCM16 WAV.</summary>
internal static class AudioContent
{
    internal const string Placeholder = "<|vision_start|><|audio|><|vision_end|>";
    private const int MaxClips = 4, MaxSamples = 16000 * 30, MaxBytes = 1_100_000;

    internal static float[] FromPart(JsonElement part, IReadOnlyList<float[]> previous)
    {
        if (previous.Count >= MaxClips) throw new ImageContentException("Too many audio clips in one request.");
        if (!part.TryGetProperty("input_audio", out var audio) || audio.ValueKind != JsonValueKind.Object ||
            !audio.TryGetProperty("format", out var format) || format.ValueKind != JsonValueKind.String ||
            !string.Equals(format.GetString(), "wav", StringComparison.OrdinalIgnoreCase) ||
            !audio.TryGetProperty("data", out var data) || data.ValueKind != JsonValueKind.String)
            throw new ImageContentException("input_audio requires base64 data and format 'wav'.");
        string encoded = data.GetString() ?? "";
        if (encoded.Length > ((MaxBytes + 2) / 3) * 4)
            throw new ImageContentException("Audio payload exceeds the size limit.");
        byte[] bytes;
        try { bytes = Convert.FromBase64String(encoded); }
        catch (FormatException) { throw new ImageContentException("Audio data is not valid base64."); }
        float[] samples = DecodeWav(bytes);
        if (previous.Sum(x => (long)x.Length) + samples.Length > MaxSamples)
            throw new ImageContentException("Audio clips may total at most 30 seconds per request.");
        return samples;
    }

    private static float[] DecodeWav(ReadOnlySpan<byte> wav)
    {
        static ImageContentException Invalid() => new("Audio must be a valid 16 kHz mono PCM16 WAV.");
        if (wav.Length < 44 || !wav[..4].SequenceEqual("RIFF"u8) || !wav.Slice(8, 4).SequenceEqual("WAVE"u8) ||
            BinaryPrimitives.ReadUInt32LittleEndian(wav.Slice(4, 4)) != wav.Length - 8)
            throw Invalid();
        bool format = false;
        ReadOnlySpan<byte> pcm = default;
        int at = 12;
        while (at < wav.Length)
        {
            if (wav.Length - at < 8) throw Invalid();
            var id = wav.Slice(at, 4);
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(wav.Slice(at + 4, 4));
            at += 8;
            if (size > wav.Length - at) throw Invalid();
            var chunk = wav.Slice(at, (int)size);
            if (id.SequenceEqual("fmt "u8))
            {
                if (format || size < 16 || BinaryPrimitives.ReadUInt16LittleEndian(chunk) != 1 ||
                    BinaryPrimitives.ReadUInt16LittleEndian(chunk[2..]) != 1 ||
                    BinaryPrimitives.ReadUInt32LittleEndian(chunk[4..]) != 16000 ||
                    BinaryPrimitives.ReadUInt32LittleEndian(chunk[8..]) != 32000 ||
                    BinaryPrimitives.ReadUInt16LittleEndian(chunk[12..]) != 2 ||
                    BinaryPrimitives.ReadUInt16LittleEndian(chunk[14..]) != 16) throw Invalid();
                format = true;
            }
            else if (id.SequenceEqual("data"u8))
            {
                if (!pcm.IsEmpty || size == 0 || (size & 1) != 0 || size / 2 > MaxSamples) throw Invalid();
                pcm = chunk;
            }
            long next = (long)at + size + (size & 1);
            if (next > wav.Length) throw Invalid();
            at = (int)next;
        }
        if (!format || pcm.IsEmpty) throw Invalid();
        var samples = new float[pcm.Length / 2];
        for (int i = 0; i < samples.Length; i++)
            samples[i] = BinaryPrimitives.ReadInt16LittleEndian(pcm.Slice(i * 2, 2)) / 32768f;
        return samples;
    }
}
