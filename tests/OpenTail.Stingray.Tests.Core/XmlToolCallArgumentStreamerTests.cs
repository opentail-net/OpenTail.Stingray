using OpenTail.Stingray.Core;
using OpenTail.Stingray.Core.Grammar;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="XmlToolCallArgumentStreamer"/> writes a Qwen XML call's JSON arguments while the call is still being
/// generated. Whatever the chunking, the streamed text must be exactly the JSON of the call the final parse produces,
/// and a string value must start arriving before its <c>&lt;/parameter&gt;</c>.
/// </summary>
public sealed class XmlToolCallArgumentStreamerTests
{
    private static readonly ToolSchema WriteSchema = ToolSchema.FromOpenAiFunction("write_file",
        System.Text.Json.JsonDocument.Parse("""
        {"type":"object","properties":{
          "path":{"type":"string"},
          "content":{"type":"string"},
          "mode":{"type":"integer"},
          "append":{"type":"boolean"},
          "tags":{"type":"array","items":{"type":"string"}},
          "free":{}
        }}
        """).RootElement);

    private static ToolSchema? SchemaFor(string name) => name == WriteSchema.Name ? WriteSchema : null;

    /// <summary>The JSON the non-streaming path would send for this block.</summary>
    private static (string Name, string Json) Expected(string block)
    {
        var calls = new QwenToolCallAdapter("qwen4exp").ParseBlock(block);
        Assert.Single(calls);
        var call = SchemaFor(calls[0].Name) is { } s ? ToolCallArgumentCoercion.Coerce(calls[0], s) : calls[0];
        return (call.Name, JinjaChatTemplate.SerializeToJson(call.Arguments));
    }

    /// <summary>Streams <paramref name="block"/> in pieces of <paramref name="step"/> chars and finishes it.</summary>
    private static (XmlToolCallArgumentStreamer Streamer, List<string> Pieces, string? Remainder) Stream(string block, int step)
    {
        var s = new XmlToolCallArgumentStreamer(SchemaFor);
        var pieces = new List<string>();
        for (int n = step; ; n += step)
        {
            int len = Math.Min(n, block.Length);
            pieces.Add(s.Update(block[..len]));
            if (len == block.Length) break;
        }
        var calls = new QwenToolCallAdapter("qwen4exp").ParseBlock(block);
        var call = SchemaFor(calls[0].Name) is { } sch ? ToolCallArgumentCoercion.Coerce(calls[0], sch) : calls[0];
        return (s, pieces, s.Finish(call));
    }

    public static TheoryData<string> Blocks() => new()
    {
        "\n<function=write_file>\n<parameter=path>\nsrc/a.cs\n</parameter>\n<parameter=content>\nline \"one\"\n\tline two\\\n</parameter>\n</function>\n",
        "<function=write_file>\n<parameter=mode>\n420\n</parameter>\n<parameter=append>\nTrue\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>",
        // A literal </parameter> inside the value does not end it (only one followed by a parameter or the end does).
        "<function=write_file>\n<parameter=content>\nx </parameter> y\n</parameter>\n<parameter=path>\np\n</parameter>\n</function>",
        // CRLF framing, an empty value, an undeclared key and an untyped key.
        "<function=write_file>\r\n<parameter=content>\r\nA\r\nB\r\n</parameter>\r\n<parameter=path>\n\n</parameter>\n<parameter=extra>\n7\n</parameter>\n<parameter=free>\n{\"k\":1}\n</parameter>\n</function>",
        // No parameters, and a tool with no schema.
        "<function=write_file>\n</function>",
        "<function=other>\n<parameter=n>\n5\n</parameter>\n</function>",
        // Non-ASCII and a value ending in whitespace before the framing newline.
        "<function=write_file>\n<parameter=content>\nкот 🐱  \n\n</parameter>\n</function>",
    };

    [Theory]
    [MemberData(nameof(Blocks))]
    public void StreamedText_IsTheParsedCallsJson_ForEveryChunkSize(string block)
    {
        var (name, json) = Expected(block);
        foreach (int step in new[] { 1, 2, 3, 7, 1000 })
        {
            var (s, pieces, rest) = Stream(block, step);
            Assert.False(s.Stopped);
            Assert.Equal(name, s.Name);
            Assert.NotNull(rest);
            Assert.Equal(json, string.Concat(pieces) + rest);
            Assert.Equal(json, s.Streamed);
        }
    }

    [Fact]
    public void AStringValue_ArrivesBeforeItsCloseTag()
    {
        var s = new XmlToolCallArgumentStreamer(SchemaFor);
        string head = "<function=write_file>\n<parameter=content>\nfirst line\nsecond";
        string got = s.Update(head);
        Assert.Equal("write_file", s.Name);
        Assert.Equal("{\"content\":\"first line\\nsecond", got);

        // A partial close tag and the framing newline are held back until they are settled.
        Assert.Equal("", s.Update(head + "\n</para"));
        Assert.Equal("", s.Update(head + "\n</parameter>\n"));
        Assert.Equal("\"", s.Update(head + "\n</parameter>\n</function>"));
    }

    [Fact]
    public void ATypedValue_IsHeldUntilItEnds_ThenCoerced()
    {
        var s = new XmlToolCallArgumentStreamer(SchemaFor);
        string head = "<function=write_file>\n<parameter=mode>\n42";
        Assert.Equal("", s.Update(head));
        Assert.Equal("{\"mode\":420,\"path\":\"", s.Update(head + "0\n</parameter>\n<parameter=path>\n"));
    }

    [Fact]
    public void ARepeatedParameter_StopsTheStream_AndFinishRefusesWhenItDiverged()
    {
        string block = "<function=write_file>\n<parameter=path>\na\n</parameter>\n<parameter=path>\nb\n</parameter>\n</function>";
        var s = new XmlToolCallArgumentStreamer(SchemaFor);
        s.Update(block);
        Assert.True(s.Stopped);
        var call = new QwenToolCallAdapter("qwen4exp").ParseBlock(block)[0];
        Assert.Null(s.Finish(call));   // streamed "a", the parse kept "b"
    }

    [Fact]
    public void ANonXmlBlock_StopsBeforeStreamingAnything()
    {
        var s = new XmlToolCallArgumentStreamer(SchemaFor);
        Assert.Equal("", s.Update("\n{\"name\": \"write_file\", \"arguments\": {}}"));
        Assert.True(s.Stopped);
        Assert.Null(s.Name);
    }
}
