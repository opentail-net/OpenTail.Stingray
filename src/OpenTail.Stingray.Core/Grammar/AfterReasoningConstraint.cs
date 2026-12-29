namespace OpenTail.Stingray.Core.Grammar;

/// <summary>Applies an output constraint after a prompt-primed reasoning block closes.</summary>
public sealed class AfterReasoningConstraint(ITokenConstraint output, int closeToken) : ITokenConstraint
{
    private bool _closed;

    public bool IsConstraining => _closed && output.IsConstraining;

    public ReadOnlySpan<float> Filter(ReadOnlySpan<float> logits) => output.Filter(logits);

    public void Accept(int token)
    {
        if (!_closed)
        {
            if (token == closeToken) _closed = true;
            return;
        }
        output.Accept(token);
    }

    public void Reset()
    {
        _closed = false;
        output.Reset();
    }
}
