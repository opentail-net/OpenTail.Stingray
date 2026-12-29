using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class DocumentLookupDraftTests
{
    [Fact]
    public void MatchesTailAndReturnsFollowingDocumentTokens()
    {
        var lookup = new DocumentLookupDraft([new[] { 9, 1, 2, 3, 4, 5, 6, 7 }], 4, 8);
        Assert.Equal(new[] { 5, 6, 7 }, lookup.Propose(new[] { 20, 1, 2, 3, 4 }, 8));
        Assert.Equal(new[] { 5, 6 }, lookup.Propose(new[] { 1, 2, 3, 4 }, 2));
        Assert.Empty(lookup.Propose(new[] { 1, 2, 3 }, 8));
    }

    [Fact]
    public void DoesNotMatchAcrossDocumentsOrPastBudget()
    {
        var lookup = new DocumentLookupDraft([new[] { 1, 2, 3 }, new[] { 4, 5, 6, 7, 8, 9 }], 4, 8, 5);
        Assert.Empty(lookup.Propose(new[] { 1, 2, 3, 4 }, 8));
        Assert.Equal(new[] { 8 }, lookup.Propose(new[] { 4, 5, 6, 7 }, 8));
    }

    [Fact]
    public void PrefersLongerMatchingSuffix()
    {
        var lookup = new DocumentLookupDraft([new[] { 0, 1, 2, 3, 4, 90 }, new[] { 7, 0, 1, 2, 3, 4, 91 }], 4, 8);
        Assert.Equal(new[] { 91 }, lookup.Propose(new[] { 7, 0, 1, 2, 3, 4 }, 8));
    }
}

