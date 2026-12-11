using OpenTail.Stingray.Core;
using OpenTail.Stingray.Core.Grammar;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Qwen's XML call form carries every value as text. <see cref="ToolCallArgumentCoercion"/> gives each value the JSON
/// type its schema declares, so clients see <c>"days":3</c> and a real array, not <c>"3"</c> and <c>"[...]"</c>
/// (found on Qwen4-35B-A3B, 2026-12-11: nested attendees and options came back as strings; llama.cpp returns objects).
/// </summary>
public sealed class ToolCallArgumentCoercionTests
{
    private static readonly ToolSchema EventSchema = ToolSchema.FromOpenAiFunction("create_event",
        System.Text.Json.JsonDocument.Parse("""
        {"type":"object","properties":{
          "title":{"type":"string"},
          "count":{"type":"integer"},
          "ratio":{"type":"number"},
          "private":{"type":"boolean"},
          "nothing":{"type":"null"},
          "attendees":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}}}},
          "options":{"type":"object","properties":{"remind":{"type":"integer"}}},
          "free":{}
        },"required":["title"]}
        """).RootElement);

    private static IReadOnlyDictionary<string, object?> Coerce(params (string Key, object? Value)[] args) =>
        ToolCallArgumentCoercion.Coerce(
            new ParsedToolCall("create_event", args.ToDictionary(a => a.Key, a => a.Value, StringComparer.Ordinal)),
            EventSchema).Arguments;

    [Fact]
    public void Scalars_TakeTheirDeclaredTypes()
    {
        var a = Coerce(("title", "42"), ("count", "3"), ("ratio", "0.5"), ("private", "true"), ("nothing", "null"));

        Assert.Equal("42", a["title"]);          // string-typed text is never touched
        Assert.Equal(3L, a["count"]);
        Assert.Equal(0.5, a["ratio"]);
        Assert.Equal(true, a["private"]);
        Assert.True(a.ContainsKey("nothing"));
        Assert.Null(a["nothing"]);
    }

    /// <summary>Qwen4 writes Python-style booleans (<c>True</c>), which used to fail validation as "expected true or false".</summary>
    [Theory]
    [InlineData("True", true)]
    [InlineData("FALSE", false)]
    [InlineData(" true\n", true)]
    public void Booleans_AcceptAnyLetterCase(string text, bool expected)
    {
        var a = Coerce(("title", "t"), ("private", text));
        Assert.Equal(expected, a["private"]);
        Assert.Empty(ToolCallArgumentValidator.Validate(new ParsedToolCall("create_event", a), EventSchema));
    }

    [Fact]
    public void ArraysAndObjects_AreParsed_AndTheirInsidesCoercedToo()
    {
        var a = Coerce(
            ("title", "Team sync"),
            ("attendees", """[{"name": "Ann", "age": "30"}, {"name": "Bob"}]"""),
            ("options", """{"remind": 15}"""));

        var attendees = Assert.IsType<List<object?>>(a["attendees"]);
        var ann = Assert.IsType<Dictionary<string, object?>>(attendees[0]);
        Assert.Equal("Ann", ann["name"]);
        Assert.Equal(30L, ann["age"]);          // a string inside the array still gets its declared type
        var options = Assert.IsType<Dictionary<string, object?>>(a["options"]);
        Assert.Equal(15L, options["remind"]);

        Assert.Equal("""{"title":"Team sync","attendees":[{"name":"Ann","age":30},{"name":"Bob"}],"options":{"remind":15}}""",
            JinjaChatTemplate.SerializeToJson(a));
    }

    [Theory]
    [InlineData("count", "three")]
    [InlineData("count", "3.5")]
    [InlineData("private", "yes")]
    [InlineData("attendees", "not json")]
    [InlineData("attendees", """{"name":"Ann"}""")]  // valid JSON, wrong container: left for the validator to report
    [InlineData("options", "[1,2]")]
    public void TextThatDoesNotReadAsTheType_IsLeftAlone_SoTheValidatorStillReportsIt(string key, string text)
    {
        var a = Coerce(("title", "t"), (key, text));
        Assert.Equal(text, a[key]);
        Assert.NotEmpty(ToolCallArgumentValidator.Validate(new ParsedToolCall("create_event", a), EventSchema));
    }

    [Fact]
    public void UntypedAndUndeclaredValues_AndAlreadyTypedValues_AreUnchanged()
    {
        var a = Coerce(("title", "t"), ("free", "[1]"), ("extra", "5"), ("count", 7L));
        Assert.Equal("[1]", a["free"]);
        Assert.Equal("5", a["extra"]);
        Assert.Equal(7L, a["count"]);
    }

    [Fact]
    public void ACallToADifferentTool_IsReturnedAsIs()
    {
        var call = new ParsedToolCall("other", new Dictionary<string, object?> { ["count"] = "3" });
        Assert.Equal("3", ToolCallArgumentCoercion.Coerce(call, EventSchema).Arguments["count"]);
    }
}
