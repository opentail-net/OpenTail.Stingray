namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// lstrip_blocks (on, as in HF transformers and llama.cpp) strips spaces before a block tag only when the tag starts its
/// source line. Until 2026-12-11 a same-line <c>}} {% endfor %}</c> lost its space, because a whitespace-only text token
/// between two tags was taken for a line start.
/// </summary>
public sealed class JinjaLstripBlocksTests
{
    private static string Render(string source, Dictionary<string, object?> ctx) => new JinjaChatTemplate(source).Render(ctx);

    [Theory]
    [InlineData("{% for x in xs %}{{ x }} {% endfor %}", "a b ")]               // same line: the space stays
    [InlineData("{% for x in xs %}{{ x }}\n  {% endfor %}", "a\nb\n")]       // block at a line start: lstrip_blocks
    [InlineData("{% if true %}\n  {% if true %}y{% endif %}{% endif %}", "y")] // after trim_blocks, still a line start
    public void LstripBlocks_OnlyAtTheStartOfASourceLine(string src, string expected)
    {
        Assert.Equal(expected, Render(src, new() { ["xs"] = new List<object?> { "a", "b" } }));
    }
}
