using OpenTail.Stingray.Core;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Qwen4's chat template accepts reasoning_effort xhigh, high, low and off and raises on anything else, so OpenAI-style
/// clients sending "medium" (OpenAI's default), "minimal" or "none" failed every request (2026-12-11). The renderer probes
/// the accepted set once and maps other values to the nearest accepted one; templates without a restriction are untouched.
/// </summary>
public sealed class ReasoningEffortNormalizationTests
{
    private const string RestrictedTemplate =
        "{%- if reasoning_effort is defined and reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}" +
        "{{ raise_exception('Unsupported reasoning_effort=' ~ reasoning_effort) }}{%- endif -%}" +
        "{%- for m in messages -%}{{ m['role'] }}: {{ m['content'] }}\n{%- endfor -%}";

    private const string PlainTemplate = "{%- for m in messages -%}{{ m['role'] }}: {{ m['content'] }}\n{%- endfor -%}";

    [Theory]
    [InlineData("medium", "high")]
    [InlineData("minimal", "off")]
    [InlineData("none", "off")]
    [InlineData("low", "low")]
    [InlineData("xhigh", "xhigh")]
    [InlineData("off", "off")]
    public void RestrictedTemplate_MapsUnsupportedEfforts_ToTheNearestAccepted(string requested, string expected)
    {
        var renderer = new ChatTemplateRenderer("qwen4exp", new JinjaChatTemplate(RestrictedTemplate));
        Assert.Equal(expected, renderer.NormalizeReasoningEffort(requested));
    }

    [Theory]
    [InlineData("medium")]
    [InlineData("minimal")]
    [InlineData("none")]
    public void TemplateWithoutARestriction_LeavesTheValueAlone(string requested)
    {
        var renderer = new ChatTemplateRenderer("qwen3", new JinjaChatTemplate(PlainTemplate));
        Assert.Equal(requested, renderer.NormalizeReasoningEffort(requested));
    }
}
