
namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Model-free unit tests for <see cref="GgufTokenizer.ResolveReasoningTokens"/> — the open/close
/// boundary-token resolution an engine uses to split the reasoning channel out of the text stream.
/// Centralizing it on the tokenizer (exposed as <see cref="ITokenizer.ReasoningTokens"/>) is the
/// fix for issue #304: an in-process consumer using the convenience engine constructor now gets the
/// same Gemma 4 <c>&lt;|channel&gt;</c>/<c>&lt;channel|&gt;</c> split the server and CLI configure.
/// </summary>
public sealed class ReasoningTokensTests
{
    private static Dictionary<string, int> Vocab(params (string tok, int id)[] entries)
    {
        var d = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var (tok, id) in entries) d[tok] = id;
        return d;
    }

    [Fact]
    public void NoMarkers_ReturnsDisabled()
    {
        Assert.Equal((-1, -1), GgufTokenizer.ResolveReasoningTokens(Vocab()));
    }

    [Fact]
    public void ChatMlThinkTokens_Resolved()
    {
        var vocab = Vocab(("<think>", 50), ("</think>", 51));
        Assert.Equal((50, 51), GgufTokenizer.ResolveReasoningTokens(vocab));
    }

    [Fact]
    public void Gemma4ChannelTokens_Resolved()
    {
        // Real Gemma 4 12B QAT ids: <|channel> = 100, <channel|> = 101 (both USER_DEFINED).
        var vocab = Vocab(("<|channel>", 100), ("<channel|>", 101));
        Assert.Equal((100, 101), GgufTokenizer.ResolveReasoningTokens(vocab));
    }

    [Fact]
    public void Inkling2Messages_ResolveToTheThought_AndTheirFramesAreSilent()
    {
        var vocab = Vocab(("<|message_model|>", 11), ("<|content_thinking|>", 12), ("<|content_text|>", 13), ("<|end_message|>", 14), ("<|content_xml|>", 15));
        Assert.Equal((12, 14), GgufTokenizer.ResolveReasoningTokens(vocab));
        Assert.Equal([11, 13, 14], GgufTokenizer.ResolveSilentTokens(vocab).Order());
        // Another family keeps the text of its markers, also of one with the same name.
        Assert.Empty(GgufTokenizer.ResolveSilentTokens(Vocab(("<think>", 50), ("<|end_message|>", 14))));
    }

    [Fact]
    public void AddressedMessages_Resolved_ButNotGptOss()
    {
        Assert.Equal((21, 22), GgufTokenizer.ResolveReasoningTokens(Vocab(("<|start|>", 20), ("<|message|>", 21), ("<|eom|>", 22))));
        Assert.Equal((-1, -1), GgufTokenizer.ResolveReasoningTokens(Vocab(("<|start|>", 20), ("<|message|>", 21), ("<|end|>", 22), ("<|channel|>", 23))));
    }

    [Fact]
    public void ThinkTokens_TakePrecedenceOverChannel()
    {
        var vocab = Vocab(("<think>", 50), ("</think>", 51), ("<|channel>", 100), ("<channel|>", 101));
        Assert.Equal((50, 51), GgufTokenizer.ResolveReasoningTokens(vocab));
    }

    [Fact]
    public void ZeroIds_Rejected()
    {
        // id 0 is usually <pad>/<unk> and would mis-trigger the split — both ids must be positive.
        Assert.Equal((-1, -1), GgufTokenizer.ResolveReasoningTokens(Vocab(("<think>", 0), ("</think>", 51))));
        Assert.Equal((-1, -1), GgufTokenizer.ResolveReasoningTokens(Vocab(("<|channel>", 100), ("<channel|>", 0))));
    }

    [Fact]
    public void PartialPair_Rejected()
    {
        // Only one half present → no split (an unmatched boundary would corrupt the stream).
        Assert.Equal((-1, -1), GgufTokenizer.ResolveReasoningTokens(Vocab(("<think>", 50))));
        Assert.Equal((-1, -1), GgufTokenizer.ResolveReasoningTokens(Vocab(("<|channel>", 100))));
    }
}
