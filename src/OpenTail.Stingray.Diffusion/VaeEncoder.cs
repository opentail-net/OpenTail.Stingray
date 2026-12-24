using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// Universal VAE encoder: encodes RGB image [1, 3, H, W] to latent distribution [1, C, H/8, W/8].
/// Supports:
///   - 4-channel latents: Stable Diffusion 1.5 (scaling factor 0.18215, the default) and SDXL (0.13025, passed by its pipeline)
///   - 16-channel latents (SD3, FLUX.1) with scaling factor 1.5305 / 0.3611
/// Reference: stable-diffusion.cpp:src/model/vae/auto_encoder_kl.hpp
/// </summary>
public sealed class VaeEncoder : IDisposable
{
    private readonly IWeightLoader _st;
    private readonly Dictionary<string, float[]> _cpuWeights = new(StringComparer.Ordinal);
    private readonly VaeGpuBlocks? _blocks;   // null: read the picture on the processor
    private bool _disposed;
    private readonly bool _ownsLoader;

    public VaeEncoder(string path) : this(SafetensorsLoader.Open(path), null, ownsLoader: true) { }

    /// <summary>
    /// Encodes with weights the caller owns (the checkpoint a pipeline shares with its decoder and UNet). Disposing the encoder
    /// does not close that loader: the image pipelines dispose their encoder right after encoding, and used to close the shared
    /// checkpoint with it, so the denoising that followed read a closed file (img2img, 2026-12-18).
    /// </summary>
    public VaeEncoder(IWeightLoader st, IComputeBackend? backend = null) : this(st, backend, ownsLoader: false) { }

    private VaeEncoder(IWeightLoader st, IComputeBackend? backend, bool ownsLoader)
    {
        _st = st;
        _ownsLoader = ownsLoader;
        string prefix = Resolve("encoder.conv_in.weight")[..^"encoder.conv_in.weight".Length];
        _blocks = VaeGpuBlocks.On(backend, prefix.Length == 0 ? st : new PrefixWeightLoader(st, prefix));
    }

    private string Resolve(string name)
    {
        if (_st.Contains(name)) return name;
        if (_st.Contains("first_stage_model." + name)) return "first_stage_model." + name;
        if (_st.Contains("vae." + name)) return "vae." + name;
        return name;
    }

    /// <summary>
    /// Encodes RGB float [3, H, W] (in [0, 1]) into latent space [C, H/8, W/8]. <paramref name="scaleOverride"/> is the checkpoint's
    /// own scaling factor: the channel count cannot tell SDXL (0.13025) from SD 1.5 (0.18215).
    /// </summary>
    public float[] Encode(float[] rgb, int height, int width, int latentChannels = 4, bool sampleDeterministic = true, int seed = -1,
        float? scaleOverride = null)
    {
        if (height % 8 != 0 || width % 8 != 0)
            throw new ArgumentException($"Image dimensions must be divisible by 8 (got {width}x{height})");
        if (rgb.Length != checked(3 * height * width))
            throw new ArgumentException($"The input picture has {rgb.Length / 3} pixels, not {width}x{height}.");

        int latH = height / 8;
        int latW = width / 8;

        // 1. Normalize RGB to [-1, 1]
        var x = new float[rgb.Length];
        for (int i = 0; i < x.Length; i++)
            x[i] = rgb[i] * 2.0f - 1.0f;

        // 2. The network, up to the 2 * latentChannels moments
        int outChans = 2 * latentChannels, h = latH, w = latW;
        bool isCompVis = _st.Contains(Resolve("encoder.down.0.block.0.conv1.weight"));
        var moments = _blocks is not null && _blocks.HasRoom(128, (long)height * width)
            ? MomentsOnDevice(_blocks, x, height, width, outChans, isCompVis)
            : Moments(x, height, width, outChans, isCompVis);

        // quant_conv: a 1x1 conv that mixes the moment channels before they are split into mean and log-variance. The CompVis
        // AutoencoderKL applies it after conv_out (encoder -> quant_conv). This encoder skipped it, so the latent was a wrong mix of
        // channels and every img2img came out as noise (found 2026-12-18; SD 1.5 and SDXL checkpoints both have quant_conv).
        if (_st.Contains(Resolve("quant_conv.weight")))
            moments = ConvBlock("quant_conv", moments, 1, outChans, h, w, outChans, 1, padding: 0);

        // 3. Extract mean and optional variance sampling
        var latent = new float[latentChannels * latH * latW];
        float scale = scaleOverride ?? (latentChannels == 4 ? 0.18215f : 0.3611f);

        var rng = seed >= 0 ? new Random(seed) : new Random();

        for (int c = 0; c < latentChannels; c++)
        {
            int meanOffset = c * latH * latW;
            int logvarOffset = (latentChannels + c) * latH * latW;
            int targetOffset = c * latH * latW;

            for (int p = 0; p < latH * latW; p++)
            {
                float mean = moments[meanOffset + p];
                if (sampleDeterministic)
                {
                    latent[targetOffset + p] = mean * scale;
                }
                else
                {
                    float logvar = moments[logvarOffset + p];
                    float std = MathF.Exp(0.5f * Math.Clamp(logvar, -30.0f, 20.0f));
                    double u1 = 1.0 - rng.NextDouble();
                    double u2 = 1.0 - rng.NextDouble();
                    float eps = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
                    latent[targetOffset + p] = (mean + std * eps) * scale;
                }
            }
        }

        return latent;
    }

    // norm_out in the CompVis layout, conv_norm_out in diffusers'.
    private string NormOut => _st.Contains(Resolve("encoder.conv_norm_out.weight")) ? "encoder.conv_norm_out" : "encoder.norm_out";

    private float[] Moments(float[] x, int h, int w, int outChans, bool isCompVis)
    {
        string enc = Resolve("encoder");
        int ch = 128;
        x = ConvBlock("encoder.conv_in", x, 1, 3, h, w, ch, 3);

        if (isCompVis)
        {
            // CompVis SD1.5 schema
            (x, ch, h, w) = DownBlockCompVis(x, 1, ch, h, w, $"{enc}.down.0", outCh: 128, downsample: true);
            (x, ch, h, w) = DownBlockCompVis(x, 1, ch, h, w, $"{enc}.down.1", outCh: 256, downsample: true);
            (x, ch, h, w) = DownBlockCompVis(x, 1, ch, h, w, $"{enc}.down.2", outCh: 512, downsample: true);
            (x, ch, h, w) = DownBlockCompVis(x, 1, ch, h, w, $"{enc}.down.3", outCh: 512, downsample: false);

            x = ResBlock($"{enc}.mid.block_1", x, 1, ch, h, w);
            x = MidAttnCompVis($"{enc}.mid.attn_1", x, 1, ch, h, w);
            x = ResBlock($"{enc}.mid.block_2", x, 1, ch, h, w);
        }
        else
        {
            // Diffusers schema
            (x, ch, h, w) = DownBlockDiffusers(x, 1, ch, h, w, $"{enc}.down_blocks.0", outCh: 128, downsample: true);
            (x, ch, h, w) = DownBlockDiffusers(x, 1, ch, h, w, $"{enc}.down_blocks.1", outCh: 256, downsample: true);
            (x, ch, h, w) = DownBlockDiffusers(x, 1, ch, h, w, $"{enc}.down_blocks.2", outCh: 512, downsample: true);
            (x, ch, h, w) = DownBlockDiffusers(x, 1, ch, h, w, $"{enc}.down_blocks.3", outCh: 512, downsample: false);

            x = ResBlock($"{enc}.mid_block.resnets.0", x, 1, ch, h, w);
            x = MidAttnDiffusers($"{enc}.mid_block.attentions.0", x, 1, ch, h, w);
            x = ResBlock($"{enc}.mid_block.resnets.1", x, 1, ch, h, w);
        }

        var (noGamma, noBeta) = GetNormWeights(NormOut);
        DiffusionOps.GroupNorm(x, noGamma, noBeta, 1, ch, h, w, 32);
        DiffusionOps.SiluInPlace(x);

        return ConvBlock("encoder.conv_out", x, 1, ch, h, w, outChans, 3);
    }

    /// <summary>The same network on a GPU. Its one attention, in the middle block, runs on the processor.</summary>
    private float[] MomentsOnDevice(VaeGpuBlocks blocks, float[] rgb, int h, int w, int outChans, bool isCompVis)
    {
        const string enc = "encoder";   // the blocks know the checkpoint's prefix
        ReadOnlySpan<int> channels = [128, 256, 512, 512];
        var log = VaeGpuBlocks.StageClock("VAE encoder");
        int ch = channels[0];
        var x = blocks.Conv("encoder.conv_in", blocks.Upload(rgb), 3, ch, h, w, 3);
        for (int level = 0; level < channels.Length; level++)
        {
            string stage = isCompVis ? $"{enc}.down.{level}" : $"{enc}.down_blocks.{level}";
            for (int r = 0; r < 2; r++)
            {
                x = blocks.Residual(isCompVis ? $"{stage}.block.{r}" : $"{stage}.resnets.{r}", x, ch, channels[level], h, w);
                ch = channels[level];
            }
            log($"stage {level + 1} of {channels.Length}, {ch} channels");
            if (level == channels.Length - 1) break;
            x = blocks.Halve(isCompVis ? $"{stage}.downsample.conv" : $"{stage}.downsamplers.0.conv", x, ch, h, w);
            h /= 2;
            w /= 2;
        }

        x = blocks.Residual(isCompVis ? $"{enc}.mid.block_1" : $"{enc}.mid_block.resnets.0", x, ch, ch, h, w);
        var middle = blocks.Download(x);
        log("up to the attention");
        middle = isCompVis ? MidAttnCompVis($"{enc}.mid.attn_1", middle, 1, ch, h, w) : MidAttnDiffusers($"{enc}.mid_block.attentions.0", middle, 1, ch, h, w);
        log("attention (processor)");
        x = blocks.Residual(isCompVis ? $"{enc}.mid.block_2" : $"{enc}.mid_block.resnets.1", blocks.Upload(middle), ch, ch, h, w);
        var moments = blocks.Download(blocks.NormConv(NormOut, "encoder.conv_out", x, ch, outChans, h, w));
        log("last block and convolution");
        return moments;
    }

    /// <summary>The base name of the residual block's 1x1 shortcut: nin_shortcut (CompVis) or conv_shortcut (diffusers), whichever the checkpoint has.</summary>
    private string ShortcutKey(string prefix)
    {
        // Resolve matches exact tensor names, so the test is on the full ".weight" name; ConvBlock resolves the prefix later.
        foreach (string candidate in new[] { "nin_shortcut", "conv_shortcut" })
            if (_st.Contains(Resolve($"{prefix}.{candidate}.weight"))) return $"{prefix}.{candidate}";
        return $"{prefix}.nin_shortcut";
    }

    private (float[] outTensor, int outCh, int outH, int outW) DownBlockCompVis(float[] x, int b, int inCh, int h, int w, string prefix, int outCh, bool downsample)
    {
        x = ResBlock($"{prefix}.block.0", x, b, inCh, h, w, outCh);
        x = ResBlock($"{prefix}.block.1", x, b, outCh, h, w, outCh);

        if (downsample)
        {
            x = Downsample($"{prefix}.downsample.conv", x, b, outCh, h, w);
            h /= 2;
            w /= 2;
        }

        return (x, outCh, h, w);
    }

    private (float[] outTensor, int outCh, int outH, int outW) DownBlockDiffusers(float[] x, int b, int inCh, int h, int w, string prefix, int outCh, bool downsample)
    {
        x = ResBlock($"{prefix}.resnets.0", x, b, inCh, h, w, outCh);
        x = ResBlock($"{prefix}.resnets.1", x, b, outCh, h, w, outCh);

        if (downsample)
        {
            x = Downsample($"{prefix}.downsamplers.0.conv", x, b, outCh, h, w);
            h /= 2;
            w /= 2;
        }

        return (x, outCh, h, w);
    }

    private float[] ResBlock(string prefix, float[] x, int b, int inCh, int h, int w, int? outChOpt = null)
    {
        int outCh = outChOpt ?? inCh;
        var residual = x;

        // norm1 + SiLU + conv1
        var (g1, b1) = GetNormWeights($"{prefix}.norm1");
        var h1 = (float[])x.Clone();
        DiffusionOps.GroupNorm(h1, g1, b1, b, inCh, h, w, 32);
        DiffusionOps.SiluInPlace(h1);
        h1 = ConvBlock($"{prefix}.conv1", h1, b, inCh, h, w, outCh, 3);

        // norm2 + SiLU + conv2
        var (g2, b2) = GetNormWeights($"{prefix}.norm2");
        var h2 = (float[])h1.Clone();
        DiffusionOps.GroupNorm(h2, g2, b2, b, outCh, h, w, 32);
        DiffusionOps.SiluInPlace(h2);
        h2 = ConvBlock($"{prefix}.conv2", h2, b, outCh, h, w, outCh, 3);

        // Optional shortcut convolution if channel mismatch
        if (inCh != outCh)
        {
            // The shortcut is nin_shortcut in the original (CompVis) layout and conv_shortcut in diffusers'. The existence check
            // must test the tensor's full name (key + ".weight"): Resolve's result is a base name, and testing it bare made every
            // CompVis checkpoint fall through to conv_shortcut and fail (SDXL-Turbo img2img, 2026-12-18).
            string scKey = ShortcutKey(prefix);
            residual = ConvBlock(scKey, x, b, inCh, h, w, outCh, 1, padding: 0);
        }

        for (int i = 0; i < h2.Length; i++)
            h2[i] += residual[i];

        return h2;
    }

    private float[] MidAttnCompVis(string prefix, float[] x, int b, int ch, int h, int w)
    {
        var (gnGamma, gnBeta) = GetNormWeights($"{prefix}.norm");
        var normX = (float[])x.Clone();
        DiffusionOps.GroupNorm(normX, gnGamma, gnBeta, b, ch, h, w, 32);

        return VaeDecoder.ComputeSpatialSelfAttn(x, normX,
            GetWeight($"{prefix}.q.weight"), GetWeight($"{prefix}.k.weight"), GetWeight($"{prefix}.v.weight"), GetWeight($"{prefix}.proj_out.weight"),
            Bias($"{prefix}.q"), Bias($"{prefix}.k"), Bias($"{prefix}.v"), Bias($"{prefix}.proj_out"), b, ch, h, w);
    }

    private float[] MidAttnDiffusers(string prefix, float[] x, int b, int ch, int h, int w)
    {
        var (gnGamma, gnBeta) = GetNormWeights($"{prefix}.group_norm");
        var normX = (float[])x.Clone();
        DiffusionOps.GroupNorm(normX, gnGamma, gnBeta, b, ch, h, w, 32);

        return VaeDecoder.ComputeSpatialSelfAttn(x, normX,
            GetWeight($"{prefix}.to_q.weight"), GetWeight($"{prefix}.to_k.weight"), GetWeight($"{prefix}.to_v.weight"), GetWeight($"{prefix}.to_out.0.weight"),
            Bias($"{prefix}.to_q"), Bias($"{prefix}.to_k"), Bias($"{prefix}.to_v"), Bias($"{prefix}.to_out.0"), b, ch, h, w);
    }

    /// <summary>
    /// The VAE's strided convolution pads one row at the bottom and one column at the right only (diffusers <c>F.pad(0, 1, 0, 1)</c>,
    /// stable-diffusion.cpp <c>vae_downsample</c>). Padding every side instead shifts the picture by a pixel at each of the three levels.
    /// </summary>
    private float[] Downsample(string prefix, float[] x, int b, int ch, int h, int w)
    {
        var padded = new float[b * ch * (h + 1) * (w + 1)];
        for (int plane = 0; plane < b * ch; plane++)
            for (int row = 0; row < h; row++)
                Array.Copy(x, (plane * h + row) * w, padded, (plane * (h + 1) + row) * (w + 1), w);
        return ConvBlock(prefix, padded, b, ch, h + 1, w + 1, ch, 3, stride: 2, padding: 0);
    }

    private float[] ConvBlock(string prefix, float[] input, int b, int inCh, int h, int w, int outCh, int kernelSize, int stride = 1, int padding = 1)
    {
        var wData = GetWeight($"{prefix}.weight");
        var bData = Bias(prefix);
        return DiffusionOps.Conv2D(input, wData, bData, b, inCh, h, w, outCh, kernelSize, kernelSize, stride, padding);
    }

    /// <summary>
    /// A layer's bias, or null when the checkpoint has none. The name is resolved first: checkpoints that keep the VAE under
    /// "first_stage_model." or "vae." lost every convolution bias here (found 2026-12-22).
    /// </summary>
    private float[]? Bias(string layer) => _st.Contains(Resolve($"{layer}.bias")) ? GetWeight($"{layer}.bias") : null;

    /// <summary>
    /// A norm's weights, which every checkpoint has: a missing one is an error. Until 2026-12-24 ones and zeros took its place, and FLUX.2's converter, which calls
    /// its last norm conv_norm_out, read every reference picture a little wrong.
    /// </summary>
    private (float[] gamma, float[] beta) GetNormWeights(string prefix) => (GetWeight($"{prefix}.weight"), GetWeight($"{prefix}.bias"));

    private float[] GetWeight(string key)
    {
        string resolved = Resolve(key);
        if (_cpuWeights.TryGetValue(resolved, out var cached)) return cached;
        var data = _st.ReadF32(resolved);
        _cpuWeights[resolved] = data;
        return data;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _blocks?.Dispose();
            if (_ownsLoader) _st.Dispose();
        }
    }
}
