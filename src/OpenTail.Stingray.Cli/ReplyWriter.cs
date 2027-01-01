using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Cli;

/// <summary>
/// Writes a reply token by token: the reasoning dim (or not at all), the answer plain, and the markers between them never.
/// A prompt that ends inside the reasoning starts it there (<see cref="OpenThinking"/>).
/// </summary>
internal sealed class ReplyWriter
{
    private readonly ITokenizer _tokenizer;
    private readonly bool _hideThinking;
    private readonly Action<string>? _sink;
    private readonly AddressedReply? _addressed;
    private readonly (int Open, int Close) _markers;
    private readonly Utf8StreamDecoder _bytes = new();

    /// <param name="tokenizer">Turns tokens into text, and knows the two markers.</param>
    /// <param name="prompt">The tokens that the reply follows.</param>
    /// <param name="hideThinking">Leaves the reasoning out.</param>
    /// <param name="sink">Receives plain text in place of the console, which gets the reasoning dimmed (the interactive screen has styles of its own).</param>
    public ReplyWriter(ITokenizer tokenizer, IReadOnlyList<int> prompt, bool hideThinking, Action<string>? sink = null)
    {
        _tokenizer = tokenizer;
        _hideThinking = hideThinking;
        _sink = sink;
        _markers = tokenizer.ReasoningTokens;
        _addressed = AddressedReply.For(tokenizer, prompt);
        if (_addressed?.InThought ?? OpenThinking.AtEndOf(prompt, _markers.Open, _markers.Close)) StartThinking();
    }

    public bool InThinking { get; private set; }

    /// <summary>Tokens taken so far.</summary>
    public int Total { get; private set; }

    /// <summary>Tokens of the answer: neither reasoning nor markers.</summary>
    public int Visible { get; private set; }

    /// <summary>Takes the next token of the reply.</summary>
    public void Write(int token)
    {
        Total++;
        if (_addressed?.Hides(token) == true) return;
        // A marker is never shown, and one that changes nothing is swallowed: after a tool call Gemma 4's prompt opens the reasoning,
        // and the model answers with a lone close (issue #304).
        if (token == _markers.Open)
        {
            if (!InThinking) StartThinking();
            return;
        }
        if (token == _markers.Close)
        {
            if (!InThinking) return;
            InThinking = false;
            Style("[0m");
            Text("\n");
            return;
        }
        // Hidden reasoning goes through the decoder too, so that a character split across the two parts stays whole.
        Show(_bytes.Append(_tokenizer.DecodeBytes(token)));
        if (!InThinking) Visible++;
    }

    /// <summary>Writes what the decoder still holds and ends the dim style.</summary>
    public void End()
    {
        Show(_bytes.Flush());
        if (InThinking) Style("[0m");
    }

    private void StartThinking()
    {
        InThinking = true;
        Style("[2m");
        Text("[Thinking...] "); // no line break: the model often begins with one of its own
    }

    private void Show(string text)
    {
        if (!(_hideThinking && InThinking)) Text(text);
    }

    private void Text(string text)
    {
        if (_sink is null) Console.Write(text);
        else if (text.Length > 0) _sink(text);
    }

    private void Style(string code)
    {
        if (_sink is null) Console.Write(AnsiCodes.Esc + code);
    }
}
