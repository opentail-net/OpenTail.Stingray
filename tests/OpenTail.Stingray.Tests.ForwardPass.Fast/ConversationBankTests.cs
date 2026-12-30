using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>The rules of <see cref="ConversationBank"/>: which position a prompt resumes from, and what is dropped when.</summary>
public sealed class ConversationBankTests
{
    private sealed class State(int length, long bytes = 10) : ISavedConversation
    {
        public int Length => length;
        public long Bytes => bytes;
        public bool Disposed;
        public void Dispose() => Disposed = true;
    }

    private static int[] Range(int from, int count) => [.. Enumerable.Range(from, count)];

    [Fact]
    public void TakeLongest_ReturnsTheLongestStrictPrefix()
    {
        using var bank = new ConversationBank(1000);
        State a = new(3), b = new(5), other = new(4), whole = new(8);
        bank.Add(Range(0, 3), a, shared: false);
        bank.Add(Range(0, 5), b, shared: false);
        bank.Add([0, 1, 2, 99], other, shared: false);
        bank.Add(Range(0, 8), whole, shared: false);
        Assert.Same(b, bank.TakeLongest(Range(0, 8)));       // the whole prompt is held too, but one token must be left to read
        Assert.Same(whole, bank.TakeLongest(Range(0, 9)));
        Assert.Null(bank.TakeLongest([7, 8, 9]));
        Assert.Equal(5, bank.LongestCommonStart([0, 1, 2, 3, 4, 50]));
    }

    [Fact]
    public void TakeLongest_SkipsIneligibleStates_AndKeepsThemAvailable()
    {
        using var bank = new ConversationBank(1000);
        State shortPrefix = new(2), usable = new(4), incomplete = new(6);
        bank.Add(Range(0, 2), shortPrefix, shared: true);
        bank.Add(Range(0, 4), usable, shared: true);
        bank.Add(Range(0, 6), incomplete, shared: true);

        Assert.Same(usable, bank.TakeLongest(Range(0, 7), state => !ReferenceEquals(state, incomplete)));
        Assert.Null(bank.TakeLongest(Range(0, 7), _ => false));
        Assert.Same(incomplete, bank.TakeLongest(Range(0, 7)));
        Assert.False(shortPrefix.Disposed || usable.Disposed || incomplete.Disposed);
        Assert.Equal(3, bank.Count);
    }

    [Fact]
    public void Add_PastTheBudget_DropsTheLeastRecentlyUsed_AndDisposesIt()
    {
        using var bank = new ConversationBank(25);
        State a = new(1), b = new(1), c = new(1);
        bank.Add([1], a, shared: false);
        bank.Add([2], b, shared: false);
        Assert.Same(a, bank.TakeLongest([1, 5]));
        bank.Add([3], c, shared: false);
        Assert.True(b.Disposed);
        Assert.False(a.Disposed || c.Disposed);
        Assert.Equal(20, bank.UsedBytes);

        State tooBig = new(1, bytes: 26);
        bank.Add([4], tooBig, shared: false);
        Assert.True(tooBig.Disposed);
        Assert.Equal(2, bank.Count);
    }

    [Fact]
    public void Add_Superseding_DropsEarlierPositionsOfTheConversation_ButNotASharedStart_OrAnotherConversation()
    {
        using var bank = new ConversationBank(1000);
        State system = new(2), turn1 = new(4), elsewhere = new(4), turn2 = new(6);
        bank.Add(Range(0, 2), system, shared: true);
        bank.Add(Range(0, 4), turn1, shared: false);
        bank.Add([0, 1, 80, 81], elsewhere, shared: false);
        bank.Add(Range(0, 6), turn2, shared: false, supersede: true);
        Assert.True(turn1.Disposed);
        Assert.False(system.Disposed || elsewhere.Disposed || turn2.Disposed);
        Assert.Equal(30, bank.UsedBytes);
    }

    [Fact]
    public void Add_TheSameTokensAgain_ReplacesTheEntry_AndKeepsItShared()
    {
        using var bank = new ConversationBank(1000);
        State first = new(2), again = new(2);
        bank.Add([1, 2], first, shared: true);
        bank.Add([1, 2], again, shared: false);
        bank.Add([1, 2, 3], new State(3), shared: false, supersede: true);
        Assert.True(first.Disposed);
        Assert.False(again.Disposed);
        Assert.Equal(2, bank.Count);
        Assert.Throws<ArgumentException>(() => bank.Add([1, 2, 3, 4], new State(3), shared: false));
    }

    [Fact]
    public void SystemPartEnd_IsTheFirstMessageWithAnotherRole()
    {
        const int Open = 7, SystemRole = 8, UserRole = 9;
        int[] one = [Open, SystemRole, .. Range(1000, 200), Open, UserRole, 5, Open, 10];
        Assert.Equal(202, ConversationBank.SystemPartEnd(one));
        int[] two = [Open, SystemRole, 50, Open, SystemRole, .. Range(1000, 200), Open, UserRole, 5];   // Qwen4: the effort line first
        Assert.Equal(205, ConversationBank.SystemPartEnd(two));
        Assert.Equal(0, ConversationBank.SystemPartEnd([Open, SystemRole, .. Range(1000, 50), Open, UserRole, .. Range(2000, 200)]));   // too short
        Assert.Equal(0, ConversationBank.SystemPartEnd(Range(0, 300)));
        Assert.Equal(0, ConversationBank.SystemPartEnd([]));
    }
}
