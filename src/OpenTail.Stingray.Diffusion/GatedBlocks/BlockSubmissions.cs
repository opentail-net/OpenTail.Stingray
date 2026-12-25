using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.GatedBlocks;

/// <summary>
/// Sends a transformer block to a graphics device: as one submission, long enough to keep the device busy and short enough for a desktop that shares it, or a large block in parts.
/// Windows takes a device away that works for two seconds on one submission.
/// </summary>
/// <param name="multiplications">Of one block.</param>
internal readonly struct BlockSubmissions(IImageOpsBackend device, long multiplications)
{
    /// <summary>About half a second's work of an integrated chip (Radeon of a Ryzen 7 5700G).</summary>
    private const long PerSubmission = 400_000_000_000;

    private readonly bool _inParts = multiplications > PerSubmission;

    public void Begin() => device.BeginBatch();

    /// <summary>A place where a large block may be cut.</summary>
    public void Next()
    {
        if (!_inParts) return;
        device.EndBatch();
        device.BeginBatch();
    }

    public void End() => device.EndBatch();
}
