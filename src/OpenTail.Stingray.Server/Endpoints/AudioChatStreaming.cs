using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading.Channels;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// Captures a streamed chat answer (the SSE frames <c>ExecuteChatAsync</c> writes) and splits its text into sentences as they
/// complete (features plan 3.3). Each sentence is written to the channel the moment its end is seen, so the voice route can speak it
/// while the model writes the rest. Write-only: nothing is kept but the text and the sentences.
/// </summary>
internal sealed class SentenceTap(ChannelWriter<string> sentences) : Stream
{
    private readonly Decoder _decoder = Encoding.UTF8.GetDecoder();
    private readonly StringBuilder _line = new();
    private readonly StringBuilder _sentence = new();
    private readonly StringBuilder _reply = new();
    private bool _completed, _begun;

    /// <summary>The fewest words of a first piece that ends inside a sentence; fewer would be over before the next piece is spoken.</summary>
    private const int FirstPieceWords = 5;

    /// <summary>The whole reply text so far.</summary>
    public string Reply => _reply.ToString();

    public override bool CanRead => false;
    public override bool CanSeek => false;
    public override bool CanWrite => true;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
    public override void Flush() { }
    public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();

    public override void Write(byte[] buffer, int offset, int count) => Write(buffer.AsSpan(offset, count));

    public override void Write(ReadOnlySpan<byte> buffer)
    {
        Span<char> chars = new char[_decoder.GetCharCount(buffer, flush: false)];
        int written = _decoder.GetChars(buffer, chars, flush: false);
        for (int i = 0; i < written; i++)
        {
            char c = chars[i];
            if (c == '\n')
            {
                ProcessLine(_line.ToString());
                _line.Clear();
            }
            else
            {
                _line.Append(c);
            }
        }
    }

    /// <summary>Ends the capture: the text left over is the last sentence, and the channel is closed.</summary>
    public void Complete()
    {
        if (_completed) return;
        _completed = true;
        if (_line.Length > 0)
        {
            ProcessLine(_line.ToString());
            _line.Clear();
        }
        EmitSentence();
        sentences.TryComplete();
    }

    private void ProcessLine(string line)
    {
        const string prefix = "data:";
        if (!line.StartsWith(prefix, StringComparison.Ordinal)) return;
        string payload = line[prefix.Length..].Trim();
        if (payload.Length == 0 || payload == "[DONE]") return;

        using var doc = JsonDocument.Parse(payload);
        if (doc.RootElement.TryGetProperty("choices", out var choices) && choices.ValueKind == JsonValueKind.Array && choices.GetArrayLength() > 0
            && choices[0].TryGetProperty("delta", out var delta) && delta.TryGetProperty("content", out var content)
            && content.ValueKind == JsonValueKind.String)
        {
            AddText(content.GetString() ?? string.Empty);
        }
    }

    private void AddText(string text)
    {
        foreach (char c in text)
        {
            _reply.Append(c);
            _sentence.Append(c);
            // A sentence ends at ., ! or ? followed by whitespace; closing quotes and brackets may sit between the mark and the space
            // ("country."" ends a sentence). The whitespace confirms the end, so "3.5" does not split. A blank line ends a paragraph.
            if (c == '\n' && _sentence.Length >= 2 && _sentence[^2] == '\n')
                EmitSentence();
            else if (char.IsWhiteSpace(c) && EndsWithTerminator(_sentence))
                EmitSentence();
            // The listener waits for the first piece only, so that one may end at a pause inside its sentence.
            else if (!_begun && char.IsWhiteSpace(c) && EndsWithPause(_sentence))
                EmitSentence();
        }
    }

    /// <summary>True when the text before its final whitespace ends with a terminator, past any closing quotes or brackets.</summary>
    private static bool EndsWithTerminator(StringBuilder text)
    {
        int i = text.Length - 2;
        while (i >= 0 && IsClosing(text[i])) i--;
        return i >= 0 && IsTerminator(text[i]);
    }

    /// <summary>True when the text before its final whitespace ends with a comma, semicolon or colon and is long enough to be spoken alone.</summary>
    private static bool EndsWithPause(StringBuilder text) =>
        text.Length > 1 && text[^2] is (',' or ';' or ':')
        && text.ToString().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length >= FirstPieceWords;

    private static bool IsClosing(char c) => c is '"' or '\'' or '*' or ')' or ']' or '”' or '’';

    private void EmitSentence()
    {
        string sentence = _sentence.ToString().Trim();
        _sentence.Clear();
        if (sentence.Length == 0) return;
        _begun = true;
        sentences.TryWrite(sentence);
    }

    private static bool IsTerminator(char c) => c is '.' or '!' or '?';

    public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default)
    {
        Write(buffer.Span);
        return ValueTask.CompletedTask;
    }
}

/// <summary>One spoken sentence of a streamed voice answer.</summary>
public sealed record VoiceSentenceEvent(
    [property: JsonPropertyName("index")] int Index,
    [property: JsonPropertyName("text")] string Text,
    [property: JsonPropertyName("audio_base64")] string AudioBase64,
    [property: JsonPropertyName("audio_seconds")] double AudioSeconds);

/// <summary>The transcript of a streamed voice turn, sent before the first sentence.</summary>
public sealed record VoiceTranscriptEvent([property: JsonPropertyName("transcript")] string Transcript);

/// <summary>The end of a streamed voice turn: the full reply and how many sentences were spoken.</summary>
public sealed record VoiceDoneEvent(
    [property: JsonPropertyName("reply")] string Reply,
    [property: JsonPropertyName("sentences")] int Sentences);

/// <summary>An error in the middle of a streamed voice turn (after the stream has started, so it cannot be a status code).</summary>
public sealed record VoiceErrorEvent([property: JsonPropertyName("error")] string Error);
