namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// Real VoxCPM2 AudioVAE config fields (`audio_vae_config` in the checkpoint's `config.json`),
/// parsed the same way `assets.cpp`'s `parse_audio_vae_config` does (not guessed). The encoder-side
/// fields are for a clip to copy the voice from.
/// </summary>
public sealed class VoxCpm2AudioVaeConfig
{
    /// <summary>The values in the released checkpoint's <c>config.json</c>. Clips go in at 16 kHz (640 samples a frame), speech comes out at 48 kHz (1920 samples a frame).</summary>
    public static VoxCpm2AudioVaeConfig VoxCpm2 => new()
    {
        LatentDim = 64, DecoderDim = 2048, DecoderRates = [8, 6, 5, 2, 2, 2], OutputSampleRate = 48000, SampleRateBinBoundaries = [20000, 30000, 40000],
        EncoderDim = 128, EncoderRates = [2, 5, 8, 8],
    };

    public required int LatentDim { get; init; }
    public required int DecoderDim { get; init; }
    public required int[] DecoderRates { get; init; }
    public required int OutputSampleRate { get; init; }
    public required int[] SampleRateBinBoundaries { get; init; }

    /// <summary>Real encoder-side fields, added 2026-09-07 for the AudioVAE ENCODER port (voice
    /// cloning / reference-audio conditioning). Confirmed real, NOT symmetric with the decoder
    /// (`EncoderRates=[2,5,8,8]`, 4 stages, vs `DecoderRates=[8,6,5,2,2,2]`, 6 stages) -- read
    /// directly from the real checkpoint's embedded `config.json`, not assumed/guessed.</summary>
    public required int EncoderDim { get; init; }
    public required int[] EncoderRates { get; init; }

    /// <summary>Pads before an odd stride of the encoder with one sample more: the first VoxCPM does, VoxCPM2 does not.</summary>
    public bool RoundsEncoderPaddingUp { get; init; }

    /// <summary>Real `sample_rate_bucket`: counts how many boundaries `output_sample_rate` exceeds.</summary>
    public int SampleRateBucket()
    {
        int bucket = 0;
        while (bucket < SampleRateBinBoundaries.Length && OutputSampleRate > SampleRateBinBoundaries[bucket])
            bucket++;
        return bucket;
    }

    public int SampleRateBucketCount => SampleRateBinBoundaries.Length + 1;
}
