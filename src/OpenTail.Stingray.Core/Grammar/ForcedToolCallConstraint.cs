namespace OpenTail.Stingray.Core.Grammar;

/// <summary>
/// Forces generation to BEGIN a tool call, for OpenAI <c>tool_choice:"required"</c>.
///
/// <para>This is the mirror image of the argument constraints. Those <i>arm on</i> the model's
/// open marker and shape what follows it; none of them can compel the model to emit one, so a
/// request that asked for a guaranteed call could previously come back as prose. This constraint
/// masks the vocabulary down to the single open-marker token until that token has been emitted,
/// then goes permanently inert and hands over to the argument grammar composed alongside it.</para>
///
/// <para><b>It deliberately forces the marker as the FIRST generated token</b>, which means no
/// preamble and no reasoning block before the call. That is the strict reading of "required": the
/// response must be a tool call, not prose that happens to contain one. On a thinking model this
/// suppresses the think block for that turn, which is a real behavioural cost and the reason the
/// caller must opt in per request rather than it being a server default.</para>
///
/// <para>Constructed only via <see cref="IToolCallAdapter.BuildForcedCallConstraint"/>, which
/// returns null when the family's open marker is not a single vocabulary token. A null result means
/// "this model cannot be forced" and the caller must refuse the request rather than silently
/// degrade to unforced generation — the whole point of the feature is that the client can rely on
/// getting a call.</para>
///
/// <para><b>Options.</b> With a <i>gate</i> token (the reasoning close, e.g. <c>&lt;/think&gt;</c>)
/// the constraint waits, unconstrained, until the gate has been emitted and forces the marker right
/// after it. The server sets this when the prompt leaves the model inside a reasoning block, so the
/// model can finish thinking and the call lands in the answer rather than in the reasoning, where it
/// would never be parsed as a call. With <i>continuations</i> (for a named <c>tool_choice</c>), the
/// tokens after the marker are limited to those that spell one of the given byte strings (for
/// example <c>\n&lt;function=get_time&gt;</c>), which pins the function name in wire formats whose
/// argument grammar does not constrain names.</para>
/// </summary>
public sealed class ForcedToolCallConstraint : ITokenConstraint
{
    private const int StateGated = 0, StateForcing = 1, StatePrefix = 2, StateDone = 3;

    private readonly GrammarVocabulary _vocab;
    private readonly int _openMarkerId;
    private readonly int _gateTokenId;
    private readonly byte[][] _continuations;
    private readonly int _vocabSize;
    private float[]? _mask;
    private int _state;
    private int _offset;            // bytes of the continuation matched so far (StatePrefix)
    private ulong _alive;           // continuations still consistent with the emitted bytes

    /// <param name="vocab">Vocabulary the mask is sized from.</param>
    /// <param name="openMarkerId">
    /// Token id of the family's tool-call open marker. Must be a valid id; callers obtain it from
    /// <see cref="GrammarVocabulary.TryGetSpecialToken"/> and skip constructing this type when the
    /// lookup fails.
    /// </param>
    /// <param name="gateTokenId">When positive, the marker is forced only after this token is emitted.</param>
    /// <param name="continuations">When given, the bytes after the marker must spell one of these (at most 64).</param>
    public ForcedToolCallConstraint(GrammarVocabulary vocab, int openMarkerId, int gateTokenId = -1,
        IReadOnlyList<string>? continuations = null)
    {
        ArgumentNullException.ThrowIfNull(vocab);
        if (openMarkerId <= 0 || openMarkerId >= vocab.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(openMarkerId),
                $"open-marker token id {openMarkerId} is outside the vocabulary (size {vocab.VocabSize}).");
        if (continuations is { Count: > 64 })
            throw new ArgumentOutOfRangeException(nameof(continuations), "at most 64 continuations are supported.");
        _vocab = vocab;
        _vocabSize = vocab.VocabSize;
        _openMarkerId = openMarkerId;
        _gateTokenId = gateTokenId > 0 && gateTokenId < vocab.VocabSize ? gateTokenId : -1;
        _continuations = continuations is null
            ? []
            : continuations.Where(c => c.Length > 0).Select(System.Text.Encoding.UTF8.GetBytes).ToArray();
        Reset();
    }

    /// <summary>Token id of the open marker this constraint forces.</summary>
    public int OpenMarkerId => _openMarkerId;

    /// <summary>True while forcing the marker or its continuation; false while gated and once done.</summary>
    public bool IsConstraining => _state is StateForcing or StatePrefix;

    public ReadOnlySpan<float> Filter(ReadOnlySpan<float> logits)
    {
        if (!IsConstraining) return logits;

        // Allocated on first constrained step, then reused — the interface requires the per-token
        // path to be allocation-free after warm-up.
        _mask ??= new float[_vocabSize];
        int n = Math.Min(logits.Length, _mask.Length);
        _mask.AsSpan(0, n).Fill(float.NegativeInfinity);
        if (_state == StateForcing)
        {
            if (_openMarkerId < n) _mask[_openMarkerId] = logits[_openMarkerId];
            return _mask.AsSpan(0, n);
        }

        bool any = false;
        for (int t = 0; t < n; t++)
        {
            if (Advance(_vocab.TokenBytes(t)) != 0) { _mask[t] = logits[t]; any = true; }
        }
        // A dead state never wedges generation (ITokenConstraint contract): hand back the logits.
        return any ? _mask.AsSpan(0, n) : logits;
    }

    public void Accept(int token)
    {
        switch (_state)
        {
            case StateGated:
                // Qwen4 sometimes opens its call straight from the reasoning, with no reasoning close
                // first. That call satisfies the request, so it is not forced a second time; a named
                // choice still pins the function name that follows.
                if (token == _openMarkerId) _state = _continuations.Length > 0 ? StatePrefix : StateDone;
                else if (token == _gateTokenId) _state = StateForcing;
                break;
            case StateForcing:
                if (token == _openMarkerId) _state = _continuations.Length > 0 ? StatePrefix : StateDone;
                break;
            case StatePrefix:
            {
                var bytes = _vocab.TokenBytes(token);
                ulong next = Advance(bytes);
                if (next == 0) { _state = StateDone; break; }   // off-script (dead-state punt): stop constraining
                _alive = next;
                _offset += bytes.Length;
                for (int i = 0; i < _continuations.Length; i++)
                    if ((next & (1UL << i)) != 0 && _offset >= _continuations[i].Length) { _state = StateDone; break; }
                break;
            }
        }
    }

    /// <summary>The continuations still consistent after appending <paramref name="bytes"/>: each must
    /// match the token up to its own end (a token may run past the end of a continuation).</summary>
    private ulong Advance(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length == 0) return 0;
        ulong result = 0;
        for (int i = 0; i < _continuations.Length; i++)
        {
            if ((_alive & (1UL << i)) == 0) continue;
            var rest = _continuations[i].AsSpan(_offset);
            int m = Math.Min(rest.Length, bytes.Length);
            if (bytes[..m].SequenceEqual(rest[..m])) result |= 1UL << i;
        }
        return result;
    }

    public void Reset()
    {
        _state = _gateTokenId > 0 ? StateGated : StateForcing;
        _offset = 0;
        _alive = _continuations.Length >= 64 ? ulong.MaxValue : (1UL << _continuations.Length) - 1;
    }
}
