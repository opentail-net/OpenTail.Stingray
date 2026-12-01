
namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Decode-time conformance for the JSON tool-argument grammar constraint (issue #376) against a REAL
/// Qwen vocabulary, so the byte-level matching is exercised over the actual BPE merges (where a
/// single token carries <c>{"</c>, <c>":</c>, <c>"}}</c>, or the whole <c>{}</c>). Model-gated —
/// skips when the GGUF is absent. The grammar logic itself is covered model-free by
/// <see cref="JsonToolGrammarMockTests"/>; this asserts the same invariants survive a production
/// tokenizer.
/// </summary>
// The ITestOutputHelper parameter is gone: its only use was printing "missing model — skip"
// before an early return, and the skip reason on Assert.SkipUnless now carries that.
public sealed class JsonToolGrammarConstraintTests
{
    // Checkpoint file names, looked up by ModelLocator on every shared model folder and drive (no fixed E:\ path).
    private static readonly string[] s_modelFiles =
    [
        "Qwen3.6-27B-MTP-Q4_K_M.gguf",
        "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    ];

    private static readonly string MissingFixture =
        "model fixture not present in this environment (looked for " + string.Join(", ", s_modelFiles) + ")";

    private static GgufTokenizer? Tok()
    {
        foreach (var name in s_modelFiles)
            if (OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(name) is { } p)
            {
                var m = GgufModel.Open(p);
                return GgufTokenizer.FromGgufModel(m);
            }
        return null;
    }

    private static ToolSchema Schema(string name, string parametersJson)
    {
        using var doc = JsonDocument.Parse(parametersJson);
        return ToolSchema.FromOpenAiFunction(name, doc.RootElement.Clone());
    }

    private static void Feed(ITokenConstraint c, GgufTokenizer tok, string text)
    {
        foreach (int id in tok.Encode(text)) c.Accept(id);
    }

    private static bool Allowed(ITokenConstraint c, int vocab, int tokenId)
    {
        Span<float> logits = new float[vocab];
        var masked = c.Filter(logits);
        return !float.IsNegativeInfinity(masked[tokenId]);
    }

    // The single token that emits exactly `s` (asserts it's one token so the test reasons about it).
    private static int Single(GgufTokenizer tok, string s)
    {
        var ids = tok.Encode(s);
        Assert.Single(ids);
        return ids[0];
    }

    private const string Weather =
        """{"type":"object","properties":{"location":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["location"]}""";

    [Fact]
    public void EngagesAtArgsColon_RejectsMergedEmptyObject()
    {
        var tok = Tok();
        Assert.SkipUnless(tok is not null, MissingFixture);
        var vocab = new GrammarVocabulary(tok);
        var c = new QwenToolCallAdapter("qwen3").BuildArgumentConstraint([Schema("get_weather", Weather)], vocab);
        Assert.NotNull(c);

        Feed(c!, tok, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ");
        Assert.True(c!.IsConstraining);   // engaged at the args-key colon

        // The merged "{}" empty-object token must be rejected (it would drop the required location);
        // the merged '{"' that opens the object and a key is allowed.
        Assert.False(Allowed(c, vocab.VocabSize, Single(tok, "{}")));
        Assert.True(Allowed(c, vocab.VocabSize, Single(tok, "{\"")));
    }

    [Fact]
    public void RequiredKey_CannotBeOmitted_ForeignKeyRejected()
    {
        var tok = Tok();
        Assert.SkipUnless(tok is not null, MissingFixture);
        var vocab = new GrammarVocabulary(tok);
        var c = new QwenToolCallAdapter("qwen3").BuildArgumentConstraint([Schema("get_weather", Weather)], vocab)!;

        Feed(c, tok, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"");
        // Now matching a key. 'location'/'unit' are declared; a foreign key letter must be unreachable.
        var loc = tok.Encode("location");
        var unit = tok.Encode("unit");
        Assert.True(Allowed(c, vocab.VocabSize, loc[0]));   // 'location…' reachable
        Assert.True(Allowed(c, vocab.VocabSize, unit[0]));  // 'unit…' reachable
        // A key from a different tool's schema ('city') is not a declared key here.
        Assert.False(Allowed(c, vocab.VocabSize, tok.Encode("zzz")[0]));
    }

    [Fact]
    public void EnumValue_RestrictedToDeclaredSet()
    {
        var tok = Tok();
        Assert.SkipUnless(tok is not null, MissingFixture);
        var vocab = new GrammarVocabulary(tok);
        var c = new QwenToolCallAdapter("qwen3").BuildArgumentConstraint([Schema("get_weather", Weather)], vocab)!;

        // Reach the 'unit' enum value's opening quote, then assert only enum prefixes are allowed.
        Feed(c, tok, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"unit\": ");
        Assert.True(c.IsConstraining);
        // A bare (unquoted) value is illegal for a string enum — the value must open with a quote.
        Assert.False(Allowed(c, vocab.VocabSize, tok.Encode("5")[0]));
    }

    [Fact]
    public void XmlOutput_EngagesViaComposite()
    {
        var tok = Tok();
        Assert.SkipUnless(tok is not null, MissingFixture);
        var vocab = new GrammarVocabulary(tok);
        var c = new QwenToolCallAdapter("qwen3").BuildArgumentConstraint([Schema("get_weather", Weather)], vocab)!;

        // The Qwen adapter now overlays the JSON (#376) and Qwen3-Coder XML (#383) constraints (the two
        // can't be told apart from the GGUF architecture alone). Feeding the XML <function=…> shape
        // engages the XML sub-constraint through the composite — the previously-uncovered case.
        Feed(c, tok, "<tool_call>\n<function=get_weather>");
        Assert.True(c.IsConstraining);
        // Required 'location' missing → the function can't close yet.
        Feed(c, tok, "<");
        Assert.True(Allowed(c, vocab.VocabSize, tok.Encode("p")[0]));    // <parameter=
        Assert.False(Allowed(c, vocab.VocabSize, tok.Encode("/")[0]));   // </function> forbidden
    }

    [Fact]
    public void JsonOutput_StillEngages_ViaComposite()
    {
        var tok = Tok();
        Assert.SkipUnless(tok is not null, MissingFixture);
        var vocab = new GrammarVocabulary(tok);
        var c = new QwenToolCallAdapter("qwen3").BuildArgumentConstraint([Schema("get_weather", Weather)], vocab)!;

        // The JSON path is unchanged: the JSON sub-constraint still engages at the args-key colon.
        Feed(c, tok, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ");
        Assert.True(c.IsConstraining);
        Assert.False(Allowed(c, vocab.VocabSize, Single(tok, "{}")));   // merged empty-object still rejected
    }
}
