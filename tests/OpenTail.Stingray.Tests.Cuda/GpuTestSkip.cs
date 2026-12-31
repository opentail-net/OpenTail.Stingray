using Xunit;

namespace OpenTail.Stingray.Tests.Cuda;

/// <summary>
/// Skips the running test when the GPU, its memory or the configuration cannot run the test.
/// Item 28 of docs/1-correctness/bugstofix.md: an early <c>return</c> reports a pass without the
/// check having run, so every such guard skips visibly instead.
/// </summary>
/// <remarks>
/// For a catch block that must not fall through, write <c>throw GpuTestSkip.Because(...)</c>.
/// The block then ends in a throw, so variables assigned in the try block stay definitely
/// assigned for the compiler. <see cref="Assert.SkipUnless(bool, string)"/> throws, so
/// <see cref="Because"/> never returns in practice.
/// </remarks>
internal static class GpuTestSkip
{
    public static Exception Because(string reason)
    {
        Assert.SkipUnless(false, reason);
        return new InvalidOperationException(reason); // not reached: SkipUnless(false) throws
    }
}
