using OpenTail.Stingray.Diffusion.QwenImage21;
using System.Numerics.Tensors;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>Streams one start picture followed by blank frames through the Wan 2.1 VAE encoder for A14B I2V.</summary>
public sealed class WanA14BImageEncoder : IDisposable
{
    private static readonly int[] s_dims = [96, 96, 192, 384, 384];
    private static readonly bool[] s_temporalDownsample = [false, true, true];
    private readonly IWeightLoader _weights;
    private readonly WanClipLayersOnProcessor _layers;
    private readonly QwenImage21VaeLayers _pictureLayers;
    private readonly Dictionary<string, (float[]? Older, float[]? Newer)> _history = new(StringComparer.Ordinal);

    /// <summary>Uses the Wan 2.1 VAE safetensors file also used to decode A14B output.</summary>
    public WanA14BImageEncoder(IWeightLoader weights)
    {
        _weights = weights ?? throw new ArgumentNullException(nameof(weights));
        _layers = new WanClipLayersOnProcessor(weights, keepWeights: true);
        _pictureLayers = new QwenImage21VaeLayers(weights);
    }

    /// <summary>
    /// Encodes an RGB first picture [3,H,W] in 0..1 plus blank frames into Wan's normalized 16-channel latent [16,T,H/8,W/8].
    /// The picture count must be 4n+1, matching A14B's temporal VAE stride.
    /// </summary>
    public float[] Encode(float[] rgb, int height, int width, int outputFrames)
    {
        ArgumentNullException.ThrowIfNull(rgb);
        if (width < 8 || height < 8 || width % 8 != 0 || height % 8 != 0 || rgb.Length != 3 * height * width)
            throw new ArgumentException($"Wan 2.1 VAE expects a planar RGB picture with sides divisible by 8 (got {width}x{height}, {rgb.Length} values).", nameof(rgb));
        if (outputFrames < 1 || (outputFrames - 1) % WanVaeDecoder3D.TemporalScale != 0)
            throw new ArgumentOutOfRangeException(nameof(outputFrames), outputFrames, "Wan I2V requires a picture count of 4n+1.");
        _history.Clear();

        int latentHeight = height / 8, latentWidth = width / 8, latentFrames = (outputFrames - 1) / 4 + 1;
        var first = new float[rgb.Length];
        for (int i = 0; i < first.Length; i++) first[i] = 2f * rgb[i] - 1f;
        var blank = new float[rgb.Length];
        var latentPictures = new List<float[]>(latentFrames);
        int[] stageTimes = new int[s_dims.Length - 1];

        for (int picture = 0; picture < outputFrames; picture++)
        {
            float[] x = CausalConv(picture == 0 ? first : blank, "encoder.conv1", 3, s_dims[0], height, width);
            int h = height, w = width;
            for (int stage = 0; stage < s_dims.Length - 1; stage++)
            {
                int stageTime = stageTimes[stage]++;
                int inChannels = s_dims[stage], outChannels = s_dims[stage + 1];
                int firstLayer = stage * 3;
                for (int block = 0; block < 2; block++)
                    x = Residual(x, $"encoder.downsamples.{firstLayer + block}", block == 0 ? inChannels : outChannels, outChannels, h, w);

                bool halvesSpatial = stage < s_dims.Length - 2;
                if (halvesSpatial)
                {
                    x = _pictureLayers.Halve(x, $"encoder.downsamples.{firstLayer + 2}.resample.1", outChannels, h, w);
                    (h, w) = (h / 2, w / 2);
                    if (s_temporalDownsample[stage])
                    {
                        x = TemporalDownsample(x, $"encoder.downsamples.{firstLayer + 2}.time_conv", outChannels, h, w, stageTime);
                        if (x.Length == 0) break;
                    }
                }
            }

            if (x.Length == 0) continue;
            x = Residual(x, "encoder.middle.0", s_dims[^1], s_dims[^1], h, w);
            x = _pictureLayers.AttentionBlock(x, "encoder.middle.1", s_dims[^1], h, w);
            x = Residual(x, "encoder.middle.2", s_dims[^1], s_dims[^1], h, w);
            x = WanVaeDecoder3D.ChannelRmsNorm(x, _pictureLayers.Read("encoder.head.0.gamma", s_dims[^1]), s_dims[^1], 1, h, w, 1e-12f);
            DiffusionOps.SiluInPlace(x);
            x = CausalConv(x, "encoder.head.2", s_dims[^1], 32, h, w);
            x = _layers.Conv(x, "conv1", 32, 32, h, w, 1);

            int plane = h * w;
            var means = x[..(16 * plane)];
            latentPictures.Add(WanVaeDecoder3D.Normalize21(means));
        }

        if (latentPictures.Count != latentFrames)
            throw new InvalidDataException($"Wan 2.1 VAE emitted {latentPictures.Count} latent frames, expected {latentFrames}.");
        int spatial = latentHeight * latentWidth;
        var result = new float[16 * latentFrames * spatial];
        for (int channel = 0; channel < 16; channel++)
            for (int time = 0; time < latentFrames; time++)
                latentPictures[time].AsSpan(channel * spatial, spatial).CopyTo(result.AsSpan((channel * latentFrames + time) * spatial, spatial));
        return result;
    }

    private float[] Residual(float[] x, string prefix, int inChannels, int outChannels, int h, int w)
    {
        float[] shortcut = inChannels == outChannels ? x : _layers.Conv(x, prefix + ".shortcut", inChannels, outChannels, h, w, 1);
        var y = WanVaeDecoder3D.ChannelRmsNorm(x, _pictureLayers.Read(prefix + ".residual.0.gamma", inChannels), inChannels, 1, h, w, 1e-12f);
        DiffusionOps.SiluInPlace(y);
        y = CausalConv(y, prefix + ".residual.2", inChannels, outChannels, h, w);
        y = WanVaeDecoder3D.ChannelRmsNorm(y, _pictureLayers.Read(prefix + ".residual.3.gamma", outChannels), outChannels, 1, h, w, 1e-12f);
        DiffusionOps.SiluInPlace(y);
        y = CausalConv(y, prefix + ".residual.6", outChannels, outChannels, h, w);
        TensorPrimitives.Add(y, shortcut, y);
        return y;
    }

    private float[] CausalConv(float[] x, string name, int inChannels, int outChannels, int h, int w)
    {
        _history.TryGetValue(name, out var history);
        var y = _layers.ConvOverTime(history.Older, history.Newer, x, name, inChannels, outChannels, h, w);
        _history[name] = (history.Newer, x);
        return y;
    }

    private float[] TemporalDownsample(float[] x, string name, int channels, int h, int w, int timeIndex)
    {
        _history.TryGetValue(name, out var history);
        float[]? y = null;
        if (timeIndex == 0) y = x;
        else if (timeIndex % 2 == 0) y = _layers.TemporalConvOverTime(history.Older, history.Newer, x, name, channels, channels, h, w);
        _history[name] = (history.Newer, x);
        return y ?? [];
    }

    public void Dispose() => _layers.Dispose();
}
