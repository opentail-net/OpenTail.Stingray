using System.Text;

namespace OpenTail.Stingray.Core.Grammar;

/// <summary>
/// Turns a Qwen XML tool call (<c>&lt;function=NAME&gt;&lt;parameter=K&gt;V&lt;/parameter&gt;…&lt;/function&gt;</c>)
/// into its JSON <c>arguments</c> text while the model is still writing it, so a streaming client
/// sees a long argument (a file body, say) arrive as it is generated instead of all at once at the end.
///
/// <para>
/// Feed <see cref="Update"/> the whole call text received so far, each time it grows; it returns the
/// JSON text that has become certain since the last call. Only text that the final parse is sure to
/// produce is ever returned:
/// </para>
/// <list type="bullet">
/// <item>A string-typed (or untyped) value streams as it arrives, minus a held-back tail that could
/// still turn out to be the framing newline or the start of <c>&lt;/parameter&gt;</c>.</item>
/// <item>A value whose schema type is not string (number, boolean, array, object) is held until its
/// <c>&lt;/parameter&gt;</c>, then written with the same coercion the final parse applies
/// (<see cref="ToolCallArgumentCoercion"/>).</item>
/// <item>A <c>&lt;/parameter&gt;</c> ends a value only when what follows it is another parameter or
/// the end of the function, as in <see cref="ToolCallParseHelpers.TryParseQwenXmlFunctionBlock"/>; until
/// that is known the text from it onwards is held back.</item>
/// </list>
/// <para>
/// When the whole call has arrived, <see cref="Finish"/> compares what was streamed with the JSON of
/// the parsed call and returns the rest, or null when the two disagree (a repeated parameter name,
/// say). Anything the streamer does not recognise stops it (<see cref="Stopped"/>) without returning
/// more text, so the caller can still fall back to emitting the parsed call whole if nothing was
/// streamed yet.
/// </para>
/// </summary>
public sealed class XmlToolCallArgumentStreamer
{
    private const string FuncTag = "<function=";
    private const string FuncClose = "</function>";
    private const string ParamTag = "<parameter=";
    private const string ParamClose = "</parameter>";

    private readonly Func<string, ToolSchema?> _schemaFor;
    private readonly StringBuilder _streamed = new();
    private readonly HashSet<string> _keys = new(StringComparer.Ordinal);
    private ToolSchema? _schema;

    // Scan state over the call text. _pos is where the next unread structure starts.
    private int _pos;
    private bool _inValue;
    private string _key = "";
    private bool _valueStreams;      // string/untyped value: written as it arrives
    private int _valueStart = -1;    // index after the framing newline; -1 until that is known
    private int _valueEmitted;       // index up to which the value has been written
    private int _closeSearchFrom;    // where to look for the next </parameter> candidate

    /// <param name="schemaFor">The declared schema for a tool name, or null when it has none.</param>
    public XmlToolCallArgumentStreamer(Func<string, ToolSchema?> schemaFor)
    {
        _schemaFor = schemaFor ?? throw new ArgumentNullException(nameof(schemaFor));
    }

    /// <summary>The function name, once <c>&lt;function=NAME&gt;</c> has been read; null before.</summary>
    public string? Name { get; private set; }

    /// <summary>True once the text stopped looking like a call this streamer can follow.</summary>
    public bool Stopped { get; private set; }

    /// <summary>All the arguments text returned so far.</summary>
    public string Streamed => _streamed.ToString();

    /// <summary>
    /// Reads the call text received so far (everything after the open marker) and returns the
    /// arguments text that became certain since the last call; empty when there is none.
    /// </summary>
    public string Update(string block)
    {
        if (Stopped) return "";
        int before = _streamed.Length;
        Scan(block);
        return _streamed.ToString(before, _streamed.Length - before);
    }

    /// <summary>
    /// The arguments text still to send once the call is complete, given the call as parsed and
    /// coerced from the whole block; null when that call's JSON does not start with what was streamed.
    /// </summary>
    public string? Finish(ParsedToolCall finalCall)
    {
        string full = JinjaChatTemplate.SerializeToJson(finalCall.Arguments);
        string streamed = _streamed.ToString();
        if (!string.Equals(finalCall.Name, Name, StringComparison.Ordinal) || !full.StartsWith(streamed, StringComparison.Ordinal))
            return null;
        _streamed.Append(full, streamed.Length, full.Length - streamed.Length);
        return full[streamed.Length..];
    }

    private void Scan(string b)
    {
        if (Name is null)
        {
            while (_pos < b.Length && char.IsWhiteSpace(b[_pos])) _pos++;
            if (!PrefixMatches(b, _pos, FuncTag, out bool fullTag)) { Stopped = true; return; }
            if (!fullTag) return;
            int nameEnd = b.IndexOf('>', _pos + FuncTag.Length);
            if (nameEnd < 0) return;
            string name = b[(_pos + FuncTag.Length)..nameEnd].Trim();
            if (name.Length == 0) { Stopped = true; return; }
            Name = name;
            _schema = _schemaFor(name);
            _pos = nameEnd + 1;
        }

        while (!Stopped)
        {
            if (_inValue)
            {
                if (!ScanValue(b)) return;
                continue;
            }

            while (_pos < b.Length && char.IsWhiteSpace(b[_pos])) _pos++;
            if (_pos == b.Length) return;
            if (PrefixMatches(b, _pos, FuncClose, out _)) return;   // the end: Finish writes the closing brace
            if (!PrefixMatches(b, _pos, ParamTag, out bool fullParam)) { Stopped = true; return; }
            if (!fullParam) return;
            int keyEnd = b.IndexOf('>', _pos + ParamTag.Length);
            if (keyEnd < 0) return;
            string key = b[(_pos + ParamTag.Length)..keyEnd].Trim();
            // A nameless or repeated parameter is one the final parse drops or overwrites: stop
            // here and let Finish reconcile (or refuse) instead of streaming text it won't keep.
            if (key.Length == 0 || !_keys.Add(key)) { Stopped = true; return; }

            _inValue = true;
            _key = key;
            _valueStreams = ValueStreams(key);
            _valueStart = -1;
            _pos = keyEnd + 1;
            _closeSearchFrom = _pos;
        }
    }

    /// <summary>Advances through the current value; true when it ended (and was written).</summary>
    private bool ScanValue(string b)
    {
        if (_valueStart < 0)
        {
            // One framing newline (LF or CRLF) after the tag is not part of the value.
            if (_pos == b.Length) return false;
            if (b[_pos] == '\n') _valueStart = _pos + 1;
            else if (b[_pos] == '\r')
            {
                if (_pos + 1 == b.Length) return false;
                _valueStart = b[_pos + 1] == '\n' ? _pos + 2 : _pos;
            }
            else _valueStart = _pos;
            _valueEmitted = _valueStart;
            _closeSearchFrom = Math.Max(_closeSearchFrom, _valueStart);
            if (_valueStreams) Append(KeyPrefix() + "\"");
        }

        while (true)
        {
            int k = b.IndexOf(ParamClose, _closeSearchFrom, StringComparison.Ordinal);
            if (k < 0)
            {
                // No candidate yet: everything except a tail that may begin </parameter> (or be the
                // framing newline in front of it) is value text.
                int hold = PartialSuffix(b, ParamClose);
                StreamValueUpTo(b, b.Length - hold);
                return false;
            }

            int j = k + ParamClose.Length;
            while (j < b.Length && char.IsWhiteSpace(b[j])) j++;
            bool ends;
            if (j == b.Length) { StreamValueUpTo(b, k); return false; }             // undecided yet
            if (PrefixMatches(b, j, ParamTag, out bool fullP))
            {
                if (!fullP) { StreamValueUpTo(b, k); return false; }
                ends = true;
            }
            else if (PrefixMatches(b, j, FuncClose, out bool fullF))
            {
                if (!fullF) { StreamValueUpTo(b, k); return false; }
                ends = true;
            }
            else ends = false;

            if (!ends) { _closeSearchFrom = k + 1; continue; }   // a literal </parameter> inside the value

            EndValue(b, k);
            _pos = k + ParamClose.Length;
            _inValue = false;
            return true;
        }
    }

    private void EndValue(string b, int closeIdx)
    {
        int end = closeIdx;
        if (end > _valueStart && b[end - 1] == '\n')
            end -= end - 1 > _valueStart && b[end - 2] == '\r' ? 2 : 1;
        if (end < _valueStart) end = _valueStart;

        if (_valueStreams)
        {
            if (end > _valueEmitted) Append(Escape(b[_valueEmitted..end]));
            Append("\"");
        }
        else
        {
            object? value = b[_valueStart..end];
            if (_schema is not null)
            {
                var one = new ParsedToolCall(_schema.Name, new Dictionary<string, object?>(StringComparer.Ordinal) { [_key] = value });
                value = ToolCallArgumentCoercion.Coerce(one, _schema).Arguments[_key];
            }
            Append(KeyPrefix() + JinjaChatTemplate.SerializeToJson(value));
        }
    }

    /// <summary>Writes value text up to <paramref name="limit"/>, keeping back a possible framing newline.</summary>
    private void StreamValueUpTo(string b, int limit)
    {
        if (!_valueStreams) return;
        // The newline (LF or CRLF) right before </parameter> is framing; until </parameter> is
        // settled any trailing CR/LF might be it.
        while (limit > _valueEmitted && (b[limit - 1] == '\n' || b[limit - 1] == '\r')) limit--;
        if (limit > _valueEmitted)
        {
            Append(Escape(b[_valueEmitted..limit]));
            _valueEmitted = limit;
        }
    }

    private string KeyPrefix() =>
        (_keys.Count == 1 ? "{" : ",") + JinjaChatTemplate.SerializeToJson(_key) + ":";

    private bool ValueStreams(string key)
    {
        if (_schema is null) return true;
        foreach (var p in _schema.Arguments.Properties)
            if (string.Equals(p.Name, key, StringComparison.Ordinal))
                return p.Value.Kind is JsonSchemaKind.String or JsonSchemaKind.Any;
        return true;   // undeclared: coercion leaves it as text
    }

    private void Append(string s) => _streamed.Append(s);

    private static string Escape(string s)
    {
        string quoted = JinjaChatTemplate.SerializeToJson(s);
        return quoted[1..^1];
    }

    /// <summary>
    /// Whether the text at <paramref name="at"/> is <paramref name="tag"/> or, where the text ends
    /// early, a start of it (<paramref name="full"/> false then).
    /// </summary>
    private static bool PrefixMatches(string b, int at, string tag, out bool full)
    {
        int n = Math.Min(tag.Length, b.Length - at);
        full = n == tag.Length;
        return string.CompareOrdinal(b, at, tag, 0, n) == 0;
    }

    /// <summary>The length of the longest end of <paramref name="b"/> that is a proper start of <paramref name="tag"/>.</summary>
    private static int PartialSuffix(string b, string tag)
    {
        for (int n = Math.Min(tag.Length - 1, b.Length); n > 0; n--)
            if (string.CompareOrdinal(b, b.Length - n, tag, 0, n) == 0) return n;
        return 0;
    }
}
