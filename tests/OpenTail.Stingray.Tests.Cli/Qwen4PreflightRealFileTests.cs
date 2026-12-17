using OpenTail.Stingray.Engine.Scout;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Cli;

/// <summary>
/// The load preflight on the real Qwen4 checkpoint at the context the server uses for long documents (features plan 7.4). The
/// check reads only the file's index. Before 2026-12-17 it blocked 65,536 tokens on this host (55.4 GiB estimated plus the
/// 8 GiB reserve, against a 63.3 GiB budget): the scratch term was sized to the whole context, not to one prefill chunk.
/// </summary>
public sealed class Qwen4PreflightRealFileTests
{
    /// <summary>The host RAM the server reported in its preflight message (63.3 GiB), so the budget is the real one.</summary>
    private static readonly long HostRamBytes = (long)(63.3 * 1024 * 1024 * 1024);

    [Fact]
    public void Qwen4_at_65536_tokens_is_allowed_on_the_reported_host_when_the_checkpoint_is_present()
    {
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4-35B-A3B-Q4_K_M.gguf not found under the model folders.");

        PreflightResult result = LoadPreflight.EvaluateFile(path!, 65536, ramBytes: HostRamBytes);

        Assert.Equal(PreflightVerdict.Allowed, result.Verdict);
    }
}
