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
