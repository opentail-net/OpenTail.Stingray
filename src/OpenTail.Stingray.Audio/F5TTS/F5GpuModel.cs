using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.F5TTS;

/// <summary>F5-TTS's network on the graphics card: its weights, uploaded once, and one pass at a time.</summary>
public sealed class F5GpuModel(IImageOpsBackend backend, F5TtsWeights weights) : IDisposable
{
    private readonly F5GpuWeights _gpuWeights = new((IComputeBackend)backend, weights);

    /// <summary>The graphics card's side of a backend, or null when it cannot run the whole network.</summary>
    public static F5GpuModel? For(IComputeBackend? backend, F5TtsWeights weights) =>
        backend is IImageOpsBackend images and IVisionOpsBackend ? new F5GpuModel(images, weights) : null;

    /// <summary>Working memory for sounds of this many frames, given back when disposed.</summary>
    public F5GpuWorkspace Room(int numFrames, float[] rotaryCos, float[] rotarySin) => new((IComputeBackend)backend, numFrames, rotaryCos, rotarySin);

    public float[] Velocity(F5GpuWorkspace room, float[] x, float[] cond, float[] textEmbed, float timestep, int numFrames) =>
        F5DiTModel.ForwardVelocityGpu(weights, _gpuWeights, room, x, cond, textEmbed, timestep, numFrames, backend);

    public void Dispose() => _gpuWeights.Dispose();
}
