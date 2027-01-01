namespace OpenTail.Stingray.Audio.Citrinet;

/// <summary>
/// What Citrinet hears: NVIDIA's spectrogram without pre-emphasis, each band less its mean and over its deviation, and then zeros up to a multiple of the checkpoint's <c>pad_to</c>
/// (<c>compute_citrinet_features</c> in audio.cpp's <c>citrinet_asr/runtime.cpp</c>). The window and the bands are the checkpoint's own.
/// </summary>
public sealed class CitrinetAsrMelExtractor(CitrinetAsrWeights weights)
{
    private readonly float[] _window = SpectralKernels.InTheMiddle(weights.Window.AsSpan(0, CitrinetAsrWeights.WinLength), CitrinetAsrWeights.NFft);

    /// <summary>[PaddedFrames, NMels], of which the first RawFrames hold sound.</summary>
    public (float[] Values, int RawFrames, int PaddedFrames) ExtractMel(ReadOnlySpan<float> pcm, int padTo)
    {
        if (pcm.IsEmpty) return ([], 0, 0);
        int frames = pcm.Length / CitrinetAsrWeights.HopLength + 1, padded = padTo > 1 ? (frames + padTo - 1) / padTo * padTo : frames;
        var mel = new float[padded * CitrinetAsrWeights.NMels];
        SpectralKernels.LogMel(pcm, mel, frames, _window, weights.MelFilterbank, CitrinetAsrWeights.HopLength, preemphasis: 0);
        SpectralKernels.NormalizeBands(mel, frames, CitrinetAsrWeights.NMels);
        return (mel, frames, padded);
    }
}
