using System.Text;

namespace OpenTail.Stingray.Core;

/// <summary>
/// Follows a reply that is written as addressed messages (Muse Glimmer):
/// <c>&lt;|start|&gt;assistant to=self&lt;|message|&gt;a thought&lt;|eom|&gt;&lt;|start|&gt;assistant to=user&lt;|message|&gt;the answer&lt;|eot|&gt;</c>.
/// The generation prompt ends with <c>&lt;|start|&gt;assistant</c>, so the reply itself begins in an address.
/// </summary>
/// <remarks>
/// For such a vocabulary <see cref="ITokenizer.ReasoningTokens"/> is (<c>&lt;|message|&gt;</c>, <c>&lt;|eom|&gt;</c>), but only around a message to <c>self</c>.
/// A decode loop asks <see cref="Hides"/> first: what is left of the two markers after that opens and closes a thought, as in every other family.
/// </remarks>
public sealed class AddressedReply
{
    private readonly ITokenizer _tokenizer;
    private readonly int _start, _message, _end;
    private readonly StringBuilder _address = new();
    private bool _inAddress;

    private AddressedReply(ITokenizer tokenizer, (int Start, int Message, int End) markers)
    {
        _tokenizer = tokenizer;
        (_start, _message, _end) = markers;
    }

    /// <summary>The reader at the end of <paramref name="prompt"/>; null for a vocabulary without addressed messages.</summary>
    public static AddressedReply? For(ITokenizer tokenizer, IEnumerable<int> prompt)
    {
        if (Markers(tokenizer.SpecialTokens) is not { } markers) return null;
        var reply = new AddressedReply(tokenizer, markers);
        foreach (int token in prompt) reply.Hides(token);
        return reply;
    }

    /// <summary>The three markers, or null. gpt-oss has a start and a message marker too, but closes its messages with <c>&lt;|end|&gt;</c>.</summary>
    internal static (int Start, int Message, int End)? Markers(IReadOnlyDictionary<string, int> specialTokens) =>
        specialTokens.TryGetValue("<|start|>", out int start) && specialTokens.TryGetValue("<|message|>", out int message)
        && specialTokens.TryGetValue("<|eom|>", out int end) && start > 0 && message > 0 && end > 0
            ? (start, message, end)
            : null;

    /// <summary>True inside a message to <c>self</c>.</summary>
    public bool InThought { get; private set; }

    /// <summary>Takes the next token. True when it belongs to the frame of a message and must not be shown.</summary>
    public bool Hides(int token)
    {
        if (token == _start)
        {
            _inAddress = true;
            InThought = false;
            _address.Clear();
            return true;
        }
        if (token == _message)
        {
            InThought = _inAddress && _address.ToString().Split(' ').Contains("to=self");
            _inAddress = false;
            return !InThought;
        }
        if (token == _end)
        {
            bool thought = InThought;
            InThought = false;
            return !thought;
        }
        if (_inAddress) _address.Append(_tokenizer.Decode([token]));
        return _inAddress;
    }
}
