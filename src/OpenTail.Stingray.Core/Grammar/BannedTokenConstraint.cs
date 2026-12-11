namespace OpenTail.Stingray.Core.Grammar;

/// <summary>
/// Forbids one token for the whole generation. Used for OpenAI <c>tool_choice:"none"</c>: the tools
/// stay in the prompt (as OpenAI keeps them visible), but the model's single-token tool-call open
/// marker can never be sampled, so the turn cannot start a call. Without it the model calls tools
/// anyway, because the prompt still lists them.
/// </summary>
public sealed class BannedTokenConstraint : ITokenConstraint
{
    private readonly int _bannedId;
    private readonly int _vocabSize;
    private float[]? _mask;

    public BannedTokenConstraint(GrammarVocabulary vocab, int bannedId)
    {
        ArgumentNullException.ThrowIfNull(vocab);
        if (bannedId <= 0 || bannedId >= vocab.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(bannedId),
                $"token id {bannedId} is outside the vocabulary (size {vocab.VocabSize}).");
        _vocabSize = vocab.VocabSize;
        _bannedId = bannedId;
    }

    /// <summary>The forbidden token id.</summary>
    public int BannedId => _bannedId;

    public bool IsConstraining => true;

    public ReadOnlySpan<float> Filter(ReadOnlySpan<float> logits)
    {
        if (_bannedId >= logits.Length) return logits;
        // Allocated on the first step, then reused: the per-token path must not allocate after warm-up.
        _mask ??= new float[_vocabSize];
        int n = Math.Min(logits.Length, _mask.Length);
        logits[..n].CopyTo(_mask);
        _mask[_bannedId] = float.NegativeInfinity;
        return _mask.AsSpan(0, n);
    }

    public void Accept(int token) { }

    public void Reset() { }
}
