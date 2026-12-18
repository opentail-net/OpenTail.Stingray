namespace OpenTail.Stingray.Audio.Dia;

/// <summary>
/// Dia's text front end: UTF-8 bytes, with the speaker tags <c>[S1]</c> and <c>[S2]</c> replaced by the byte values 1 and 2,
/// truncated to 1024 tokens. This is <c>_encode_text</c> in <c>nari-labs/dia</c> <c>dia/model.py</c>. One deliberate
/// difference: zero bytes are dropped, because the reference uses token 0 as encoder padding and a zero byte in speech text
/// would be read as padding. A NUL byte does not occur in normal text.
/// </summary>
public static class DiaTokenizer
{
    private static readonly byte[] S1 = "[S1]"u8.ToArray();
    private static readonly byte[] S2 = "[S2]"u8.ToArray();

    public static int[] Encode(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        var ids = new List<int>(Math.Min(bytes.Length, DiaArchitecture.MaxTextLength));
        for (int i = 0; i < bytes.Length && ids.Count < DiaArchitecture.MaxTextLength;)
        {
            if (StartsWith(bytes, i, S1)) { ids.Add(1); i += S1.Length; continue; }
            if (StartsWith(bytes, i, S2)) { ids.Add(2); i += S2.Length; continue; }
            if (bytes[i] != 0) ids.Add(bytes[i]);
            i++;
        }
        return ids.ToArray();
    }

    private static bool StartsWith(byte[] bytes, int at, byte[] pattern)
    {
        if (at + pattern.Length > bytes.Length) return false;
        for (int j = 0; j < pattern.Length; j++)
            if (bytes[at + j] != pattern[j]) return false;
        return true;
    }
}
