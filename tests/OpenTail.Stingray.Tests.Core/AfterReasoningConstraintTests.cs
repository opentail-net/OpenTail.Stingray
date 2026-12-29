using OpenTail.Stingray.Core.Grammar;

namespace OpenTail.Stingray.Tests.Core;

public sealed class AfterReasoningConstraintTests
{
    private sealed class Output : ITokenConstraint
    {
        public bool IsConstraining => true;
        public List<int> Tokens { get; } = [];
        public ReadOnlySpan<float> Filter(ReadOnlySpan<float> logits) => logits;
        public void Accept(int token) => Tokens.Add(token);
        public void Reset() => Tokens.Clear();
    }

    [Fact]
    public void OutputStartsAfterCloseAndResetRestoresTheGate()
    {
        var output = new Output();
        var constraint = new AfterReasoningConstraint(output, 42);
        constraint.Reset();
        Assert.False(constraint.IsConstraining);
        constraint.Accept(1);
        constraint.Accept(42);
        Assert.True(constraint.IsConstraining);
        Assert.Empty(output.Tokens);
        constraint.Accept(7);
        Assert.Equal(new[] { 7 }, output.Tokens);
        constraint.Reset();
        Assert.False(constraint.IsConstraining);
        Assert.Empty(output.Tokens);
    }
}
