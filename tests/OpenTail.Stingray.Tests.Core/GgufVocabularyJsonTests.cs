using System.Buffers;
using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// The hand-written vocabulary JSON (GgufTokenizer.VocabularyJsonUtf8) must parse to exactly what Utf8JsonWriter produces for the same
/// tokens, because the BPE constructors read it. Utf8JsonWriter is the oracle.
/// </summary>
public sealed class GgufVocabularyJsonTests
{
    private static byte[] WriterJson(IReadOnlyList<string> tokens)
    {
        var buffer = new ArrayBufferWriter<byte>();
        using (var writer = new Utf8JsonWriter(buffer))
        {
            writer.WriteStartObject();
            for (int i = 0; i < tokens.Count; i++)
                writer.WriteNumber(tokens[i], i);
            writer.WriteEndObject();
        }
        return buffer.WrittenSpan.ToArray();
    }

    private static List<(string Name, int Value)> Pairs(byte[] json)
    {
        var pairs = new List<(string, int)>();
        using var doc = JsonDocument.Parse(json);
        foreach (var property in doc.RootElement.EnumerateObject())
            pairs.Add((property.Name, property.Value.GetInt32()));
        return pairs;
    }

    [Fact]
    public void VocabularyJson_ParsesToTheSameTokensAndIds_AsTheWriter_ForTrickyStrings()
    {
        string[] tokens =
        [
            "plain", "", "quote\"inside", "back\\slash", "new\nline", "tab\there", "cr\rhere", "bell\u0007", "back\bspace", "form\ffeed",
            "low\u001fcontrol", "café", "emoji\U0001F600", "html<>&'+", "space here", "trailing\\", "\"", "\\", "plain",
        ];
        Assert.Equal(Pairs(WriterJson(tokens)), Pairs(GgufTokenizer.VocabularyJsonUtf8(tokens)));
    }

    [Fact]
    public void VocabularyJson_ParsesToTheSameTokensAndIds_AsTheWriter_AtQwenVocabularySize()
    {
        var tokens = new string[151_936];
        for (int i = 0; i < tokens.Length; i++)
            tokens[i] = "tok" + i.ToString(System.Globalization.CultureInfo.InvariantCulture) + (i % 7 == 0 ? "\"" : "");
        var expected = Pairs(WriterJson(tokens));
        var actual = Pairs(GgufTokenizer.VocabularyJsonUtf8(tokens));
        Assert.Equal(tokens.Length, actual.Count);
        Assert.Equal(expected, actual);
    }
}
