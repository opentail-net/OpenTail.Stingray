using OpenTail.Stingray.Engine.Packaging;
using OpenTail.Stingray.Engine.Planning;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// A model whose feed-forward width differs by layer (OpenELM) must plan on the CPU: the Vulkan dense pass sizes one width per model, and
/// before this rule the default plan picked it and failed while uploading the weights. Real checkpoint, skipped loudly when absent.
/// </summary>
public sealed class PerLayerFeedForwardPlanningTests
{
    [Fact]
    public void OpenElm_PlansCpuOnly_BecauseItsFeedForwardWidthVariesByLayer()
    {
        string? path = ModelLocator.FindDeep("OpenELM-270M.Q8_0.gguf");
        Assert.SkipWhen(path is null, "OpenELM-270M.Q8_0.gguf not found in the model folders (see docs/2-coverage/2026-11-28-openelm-port-plan.md)");

        var desc = ModelDescription.FromPackage(LooseGgufModelPackage.Open(path!));

        Assert.NotNull(desc.PlanningFacts.CpuOnlyReason);
        Assert.Contains("per-layer feed-forward widths", desc.PlanningFacts.CpuOnlyReason);
    }
}
