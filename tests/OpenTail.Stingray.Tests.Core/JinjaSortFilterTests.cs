namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Jinja's <c>sort</c> filter (2026-12-11). Before, it compared every value as a string and its argument form was a
/// no-op, so the Qwen4 chat template's <c>sort(attribute='position')</c>, which puts tool results back in tool-call order,
/// left them in arrival order. The real Qwen4 template now renders byte-identical to llama.cpp's /apply-template on eight
/// requests, including out-of-order tool results (docs/4-performance/2026-12-10-qwen4-cpu-performance-plan.md).
/// </summary>
public sealed class JinjaSortFilterTests
{
    private static string Render(string source, Dictionary<string, object?> ctx) => new JinjaChatTemplate(source).Render(ctx);

    [Fact]
    public void Replace_ChangesEveryOccurrence_AlsoInsideAMacro()
    {
        // The shape Flint's template uses, so that a marker typed by the user cannot open a turn of its own.
        const string source = "{%- macro clean(t) -%}{{- t | replace(\"<think>\", \"\") | replace(\"<|user|>\", \"&lt;|user|&gt;\") -}}{%- endmacro -%}<|user|>{{ clean(x) }}";
        Assert.Equal("<|user|>a &lt;|user|&gt; b &lt;|user|&gt;", Render(source, new() { ["x"] = "a <think><|user|> b <|user|>" }));
        Assert.Equal("1.5", Render("{{ x | replace(',', '.') }}", new() { ["x"] = "1,5" }));
        Assert.Equal("abc", Render("{{ x | replace('', '-') }}", new() { ["x"] = "abc" }));
    }

    /// <summary>Muse Glimmer 1.5's list of tools: <c>flags.t or d is not sameas false</c>, without brackets. Only false itself is the same as false.</summary>
    [Theory]
    [InlineData("{% if a is sameas false %}y{% else %}n{% endif %}{% if a is not sameas false or a %}y{% else %}n{% endif %}", "yn")]
    [InlineData("{% if n is sameas false %}y{% else %}n{% endif %}{% if s is defined and s is sameas(true) %}y{% else %}n{% endif %}", "nn")]
    [InlineData("{% if a is sameas false and s == \"x\" %}y{% endif %}{% if s is equalto \"x\" %}y{% endif %}", "yy")]
    public void Sameas_IsReadWithAndWithoutBrackets(string source, string expected) =>
        Assert.Equal(expected, Render(source, new() { ["a"] = false, ["n"] = 0L, ["s"] = "x" }));

    /// <summary>Inkling 2's template: "Thinking effort level: 0.9", with a check that it lies between 0 and 0.99. The 0.9 was read as 0 and the rest lost.</summary>
    [Theory]
    [InlineData("{{ 0.9 }}|{{ 1.0 }}|{{ -0.5 }}|{{ 12 }}", "0.9|1.0|-0.5|12")]
    [InlineData("{% if 0.9 < 0.0 or 0.9 > 0.99 %}bad{% else %}ok{% endif %}", "ok")]
    [InlineData("{% if 10.5 > 9 and 2 < 10.5 and 1.0 == 1 and 0.0 == 0 %}ok{% endif %}", "ok")]
    [InlineData("{% set m = {\"low\": 0.2, \"max\": 0.99} %}{{ m[\"max\"] }} {{ m[\"low\"] + 1 }} {{ 3 / 2 }}", "0.99 1.2 1.5")]
    [InlineData("{{ xs[0] }}{{ xs[0:1] | length }}", "a1")]
    public void DecimalNumbers_AreReadComparedAndPrinted(string source, string expected) =>
        Assert.Equal(expected, Render(source, new() { ["xs"] = new List<object?> { "a", "b" } }));

    [Fact]
    public void Sort_Numbers_ByValueNotAsText()
    {
        Assert.Equal("2,9,10", Render("{{ xs | sort | join(',') }}", new() { ["xs"] = new List<object?> { 10L, 2L, 9L } }));
    }

    [Fact]
    public void Sort_Strings_CaseInsensitiveByDefault_AndStable()
    {
        Assert.Equal("apple,Banana,banana,cherry",
            Render("{{ xs | sort | join(',') }}", new() { ["xs"] = new List<object?> { "Banana", "cherry", "apple", "banana" } }));
    }

    [Fact]
    public void Sort_Reverse()
    {
        Assert.Equal("10,9,2", Render("{{ xs | sort(reverse=true) | join(',') }}", new() { ["xs"] = new List<object?> { 10L, 2L, 9L } }));
    }

    [Fact]
    public void Sort_ByAttribute_PutsToolResultsInCallOrder()
    {
        var pending = new List<object?>
        {
            new Dictionary<string, object?> { ["position"] = 1L, ["name"] = "second" },
            new Dictionary<string, object?> { ["position"] = 0L, ["name"] = "first" },
        };
        Assert.Equal("first;second;",
            Render("{% for p in pending | sort(attribute='position') %}{{ p.name }};{% endfor %}", new() { ["pending"] = pending }));
    }

    [Fact]
    public void Sort_InNamespaceSet_AsTheQwen4TemplateUsesIt()
    {
        const string src = "{%- set order = namespace(pending=[]) -%}"
            + "{%- set order.pending = order.pending + [{'position': 2, 'm': 'c'}] + [{'position': 0, 'm': 'a'}] + [{'position': 1, 'm': 'b'}] -%}"
            + "{%- set order.pending = order.pending | sort(attribute='position') -%}"
            + "{%- for item in order.pending -%}{{ item.m }}{%- endfor -%}";
        Assert.Equal("abc", Render(src, new()));
    }
}
