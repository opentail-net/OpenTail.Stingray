namespace OpenTail.Stingray.Audio.MarbleNet;

/// <summary>
/// What MarbleNet hears: NVIDIA's spectrogram without pre-emphasis and without levelling the bands, and zeros up to an even number of frames (<c>compute_marblenet_features</c> in audio.cpp's
/// <c>marblenet_vad/runtime.cpp</c>). The window and the bands are the checkpoint's own.
/// </summary>
public sealed class MarbleNetVadMelExtractor(MarbleNetVadWeights weights)
{
    private readonly float[] _window = SpectralKernels.InTheMiddle(weights.Window.AsSpan(0, MarbleNetVadWeights.WinLength), MarbleNetVadWeights.NFft);

    /// <summary>[frames, NMels].</summary>
    public float[] ExtractMel(ReadOnlySpan<float> pcm)
    {
        if (pcm.IsEmpty) return [];
        int frames = pcm.Length / MarbleNetVadWeights.HopLength + 1, padded = (frames + MarbleNetVadWeights.PadTo - 1) / MarbleNetVadWeights.PadTo * MarbleNetVadWeights.PadTo;
        var mel = new float[padded * MarbleNetVadWeights.NMels];
        SpectralKernels.LogMel(pcm, mel, frames, _window, weights.MelFilterbank, MarbleNetVadWeights.HopLength, preemphasis: 0);
        return mel;
    }
}
