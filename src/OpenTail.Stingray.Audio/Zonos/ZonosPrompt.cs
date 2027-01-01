using static OpenTail.Stingray.Audio.Zonos.ZonosWeights;

namespace OpenTail.Stingray.Audio.Zonos;

/// <summary>
/// The rows that ZONOS3 reads before it speaks: who speaks (one row for an embedding, or the codes of a clip), three conditions, the text, and three frames of silence. Codebook c runs c rows
/// behind the first. After audio.cpp's <c>zonos3/prompt.cpp</c>.
/// </summary>
internal sealed record ZonosPrompt(int[] Ids, IReadOnlyDictionary<int, float[]> Replaced)
{
    public const int SilentFrames = 3;
    private const int Width = Codebooks + 1, TextStart = 2, TextEnd = 3, TextOffset = 4;

    public int Rows => Ids.Length / Width;

    /// <param name="speaker">192 numbers that describe a voice, or null.</param>
    /// <param name="voice">Codes of speech to go on from in the same voice, [frame, codebook], or null.</param>
    public static ZonosPrompt Build(ZonosWeights weights, IReadOnlyList<int> text, float[]? speaker = null, int[]? voice = null)
    {
        bool copies = voice is { Length: >= Codebooks };
        var (ids, voiceRows) = Layout(text, speaker is not null, voice ?? [], weights.SilenceFrame);
        var replaced = new Dictionary<int, float[]>();
        if (!copies && speaker is not null) replaced[0] = ZonosBackbone.SpeakerRow(weights, speaker);
        for (int i = 0; i < Conditions; i++) replaced[voiceRows + i] = weights.ConditionEmbeddings[i].Row(weights.UnknownBuckets[i]);
        return new(ids, replaced);
    }

    /// <summary>The codes of all rows, and how many of them are about the voice. Rows that stand for the speaker or a condition hold padding.</summary>
    internal static (int[] Ids, int VoiceRows) Layout(IReadOnlyList<int> text, bool speaker, ReadOnlySpan<int> voice, ReadOnlySpan<int> silenceFrame)
    {
        int voiceFrames = voice.Length / Codebooks, voiceRows = voiceFrames > 0 ? voiceFrames + Codebooks - 1 : speaker ? 1 : 0;
        int textRow = voiceRows + Conditions, silence = textRow + text.Count + 2;
        var ids = new int[(silence + SilentFrames) * Width];
        Array.Fill(ids, AudioPad);
        for (int r = 0; r < silence + SilentFrames; r++) ids[r * Width + Codebooks] = TextPad;
        for (int f = 0; f < voiceFrames; f++)
            for (int c = 0; c < Codebooks; c++) ids[(f + c) * Width + c] = voice[f * Codebooks + c];
        ids[textRow * Width + Codebooks] = TextStart;
        for (int i = 0; i < text.Count; i++) ids[(textRow + 1 + i) * Width + Codebooks] = text[i] + TextOffset;
        ids[(silence - 1) * Width + Codebooks] = TextEnd;
        for (int f = 0; f < SilentFrames; f++)
            for (int c = 0; c <= f; c++) ids[(silence + f) * Width + c] = silenceFrame[c];
        return (ids, voiceRows);
    }
}
