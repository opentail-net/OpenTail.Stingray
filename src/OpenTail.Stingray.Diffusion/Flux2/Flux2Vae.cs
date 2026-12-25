using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Diffusion.Flux2;

/// <summary>
/// Real FLUX.2 VAE latent preprocessing (docs/087): un-normalizes the DiT's 128-channel patched
/// latent via the checkpoint's real per-channel BatchNorm running stats, then un-shuffles it back
/// to a 32-channel latent at 2x the spatial resolution -- confirmed against
/// `examples/flux2/src/flux2/autoencoder.py`'s real `AutoEncoder.inv_normalize`/`decode`:
/// <code>
/// s = sqrt(running_var + eps); m = running_mean
/// z = z * s + m                                      // per-channel affine, NOT a global scalar
/// z = rearrange(z, "(c pi pj) i j -> c (i pi) (j pj)", pi=2, pj=2)   // 2x2 pixel-unshuffle
/// </code>
/// The decoder blocks themselves (mid_block/up_blocks/conv_out) are the same real diffusers
/// `AutoencoderKL` schema this codebase's general-purpose <see cref="VaeDecoder"/> already parses
/// for FLUX.1/SD1.5/SDXL/SD3 -- only this input preprocessing step is FLUX.2-specific. After
/// calling <see cref="UnnormalizeAndUnshuffle"/>, pass the result to
/// <c>VaeDecoder.Decode(latent, h, w, scaleOverride: 1f, shiftOverride: 0f)</c> since the real
/// normalization already happened here.
/// </summary>
public static class Flux2Vae
{
    public const float BatchNormEps = 1e-4f;

    /// <summary>
    /// Real per-channel affine un-normalize (BatchNorm2d inverse) followed by the real 2x2
    /// pixel-unshuffle. <paramref name="normalizedLatent"/> is `[128, h, w]` (CHW, row-major);
    /// <paramref name="runningMean"/>/<paramref name="runningVar"/> are the checkpoint's real
    /// `bn.running_mean`/`bn.running_var` tensors (128 values each). Returns a `[32, 2h, 2w]`
    /// (CHW) latent ready for the standard VAE decoder blocks.
    /// </summary>
    public static (float[] latent, int h, int w) UnnormalizeAndUnshuffle(
        ReadOnlySpan<float> normalizedLatent, int inH, int inW,
        ReadOnlySpan<float> runningMean, ReadOnlySpan<float> runningVar)
    {
        int cIn = runningMean.Length;
        if (runningVar.Length != cIn)
            throw new ArgumentException("runningMean/runningVar length mismatch.", nameof(runningVar));
        if (normalizedLatent.Length != cIn * inH * inW)
            throw new ArgumentException($"normalizedLatent length {normalizedLatent.Length} != {cIn}*{inH}*{inW}.", nameof(normalizedLatent));
        if (cIn % 4 != 0)
            throw new ArgumentException($"Channel count {cIn} must be divisible by 4 (2x2 unshuffle).", nameof(runningMean));

        int cOut = cIn / 4;
        int outH = inH * 2, outW = inW * 2;
        int inPlane = inH * inW;
        var output = new float[cOut * outH * outW];

        for (int c = 0; c < cOut; c++)
        {
            for (int pi = 0; pi < 2; pi++)
            {
                for (int pj = 0; pj < 2; pj++)
                {
                    int cIndex = c * 4 + pi * 2 + pj;
                    float scale = MathF.Sqrt(runningVar[cIndex] + BatchNormEps);
                    float shift = runningMean[cIndex];
                    int inOff = cIndex * inPlane;
                    for (int i = 0; i < inH; i++)
                    {
                        int outRow = i * 2 + pi;
                        for (int j = 0; j < inW; j++)
                        {
                            int outCol = j * 2 + pj;
                            float v = normalizedLatent[inOff + i * inW + j] * scale + shift;
                            output[c * outH * outW + outRow * outW + outCol] = v;
                        }
                    }
                }
            }
        }

        return (output, outH, outW);
    }

    /// <summary>
    /// Decodes patch tokens of a FLUX.2 or FLUX.3 latent to RGB: tokens [h * w, 128] in row order become planes, are un-normalised and
    /// unshuffled by <see cref="UnnormalizeAndUnshuffle"/>, and go through the decoder blocks with the scale and shift already applied.
    /// </summary>
    /// <param name="vae">The VAE's tensors. Not disposed here.</param>
    /// <param name="tokens">[height * width, 128] in row order.</param>
    /// <param name="height">The token grid's height: the picture's height divided by 16.</param>
    /// <param name="width">The token grid's width: the picture's width divided by 16.</param>
    /// <param name="device">Where the decoder runs, or null for the processor.</param>
    public static float[] DecodeTokens(IWeightLoader vae, float[] tokens, int height, int width, IComputeBackend? device)
    {
        var planes = DiffusionOps.Transpose(tokens, height * width, tokens.Length / (height * width));
        var (latent, latH, latW) = UnnormalizeAndUnshuffle(planes, height, width, vae.ReadF32("bn.running_mean"), vae.ReadF32("bn.running_var"));
        using var decoder = new VaeDecoder(vae, device, ownsLoader: false);
        return decoder.Decode(latent, latH, latW, scaleOverride: 1f, shiftOverride: 0f);
    }

    /// <summary>Given pictures as patch tokens [height / 16 * width / 16, 128] in row order, the way <see cref="DecodeTokens"/> takes them.</summary>
    /// <param name="vae">The VAE's tensors. Not disposed here.</param>
    /// <param name="pictures">Red, green, blue in 0..1 [3, height, width].</param>
    /// <param name="device">Where the encoder runs, or null for the processor.</param>
    public static float[][] EncodeTokens(IWeightLoader vae, IReadOnlyList<float[]> pictures, int height, int width, IComputeBackend? device)
    {
        float[] mean = vae.ReadF32("bn.running_mean"), variance = vae.ReadF32("bn.running_var");
        using var encoder = new VaeEncoder(vae, device);
        return [.. pictures.Select(rgb => ShuffleAndNormalize(
            encoder.Encode(rgb, height, width, latentChannels: mean.Length / 4, scaleOverride: 1f), height / 8, width / 8, mean, variance))];
    }

    /// <summary>
    /// The way back, for a reference picture (<c>AutoEncoder.encode</c>): 2x2 pixels of the encoder's [32, h, w] mean become 128
    /// channels, normalized with the same running statistics, as tokens [h/2 * w/2, 128] in row order.
    /// </summary>
    public static float[] ShuffleAndNormalize(
        ReadOnlySpan<float> latent, int h, int w, ReadOnlySpan<float> runningMean, ReadOnlySpan<float> runningVar)
    {
        int channels = runningMean.Length;
        if (runningVar.Length != channels || channels % 4 != 0)
            throw new ArgumentException("runningMean and runningVar need the same length, a multiple of 4.", nameof(runningVar));
        if (h % 2 != 0 || w % 2 != 0 || latent.Length != channels / 4 * h * w)
            throw new ArgumentException($"The latent has {latent.Length} values, not {channels / 4}x{h}x{w} with even sides.", nameof(latent));

        int tokensH = h / 2, tokensW = w / 2;
        var tokens = new float[tokensH * tokensW * channels];
        for (int k = 0; k < channels; k++)
        {
            float scale = 1f / MathF.Sqrt(runningVar[k] + BatchNormEps), mean = runningMean[k];
            int row = k % 4 / 2, col = k % 2;
            var plane = latent.Slice(k / 4 * h * w, h * w);
            for (int i = 0; i < tokensH; i++)
                for (int j = 0; j < tokensW; j++)
                    tokens[(i * tokensW + j) * channels + k] = (plane[(i * 2 + row) * w + j * 2 + col] - mean) * scale;
        }
        return tokens;
    }
}
