namespace OpenTail.Stingray.Engine;

/// <summary>
/// One video for the qwen4exp pass: decoded frames already in the projector's input form (planar CHW, one array per frame,
/// each <see cref="Side"/> x <see cref="Side"/>), and the frame rate the frames were sampled at. The host decodes; the engine
/// only splices, so no decoder runs in the engine.
/// </summary>
public sealed record QwenVideoInput(IReadOnlyList<float[]> FramesChw, int Side, float Fps)
{
    /// <summary>Optional LFM3 payload. Qwen frames are empty when this is present.</summary>
    public Lfm3VideoInput? Lfm3 { get; init; }
    /// <summary>Optional Muse-Glimmer 1.5 video payload.</summary>
    public MuseVideoInput? Muse { get; init; }
}

/// <summary>Sampled, resized RGB frames and an optional mono 16 kHz soundtrack for LFM3.</summary>
public sealed record Lfm3VideoInput(
    int SourceFrames, double SourceFps, int SourceWidth, int SourceHeight,
    IReadOnlyList<byte[]> FramesRgb, float[]? Soundtrack)
{
    /// <summary>Maximum sampled frames accepted by the server integration.</summary>
    public const int MaxFrames = 60;
}

/// <summary>Sampled, resized RGB frames for Muse-Glimmer 1.5 temporal patches.</summary>
public sealed record MuseVideoInput(int SourceFrames, double SourceFps, int Width, int Height,
    IReadOnlyList<byte[]> FramesRgb);
