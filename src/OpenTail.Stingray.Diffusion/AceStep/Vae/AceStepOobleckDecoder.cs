
namespace OpenTail.Stingray.Diffusion.AceStep.Vae;

/// <summary>
/// Real `AutoencoderOobleck` decoder (`diffusers.models.autoencoders.autoencoder_oobleck`), the
/// VAE ACE-Step 1.5 uses to turn 25Hz stereo latents into 48kHz stereo PCM. Transcribed directly
/// from the real `diffusers` 0.40.0 source (already installed in this environment), tensor
/// names/shapes confirmed against the real checkpoint's own safetensors header -- see
/// docs/2-coverage/064-acestep-implementation-plan.md's "Corrections and confirmations" section.
///
/// <para><b>NOT the same architecture as this project's existing Stable Audio 3 `AcousticVae`</b>
/// (Stability's bespoke transformer-resampling design) -- confirmed different, do not conflate.
/// This IS structurally similar to `Parler.DacDecoder`/`Primitives.EncodecDecoderKernels`
/// (weight-normalized convs, residual units with dilations 1/3/9), but uses a real TWO-parameter
/// Snake activation (`alpha` AND `beta`, both LOG-SCALE -- `exp()` must be applied to both before
/// use) rather than DAC's single-parameter Snake or EnCodec's ELU. Written self-contained here
/// rather than force-reusing `EncodecDecoderKernels` (CLAUDE.md rule 7: DRY once duplication is
/// proven across a second real, verified user of the SAME activation formula -- Oobleck's Snake
/// differs from both existing variants).</para>
///
/// <para>Real decoder structure (`OobleckDecoder`, confirmed against the real checkpoint's tensor
/// shapes): `conv1(k=7,pad=3): decoder_input_channels(64) -&gt; decoder_channels(128)*channel_
/// multiples[-1](16) = 2048` -&gt; 5x `OobleckDecoderBlock` (snake1 -&gt; ConvTranspose1d(k=2*
/// stride, pad=ceil(stride/2)) -&gt; 3x `OobleckResidualUnit` at dilations 1/3/9), channel
/// progression `2048-&gt;1024-&gt;512-&gt;256-&gt;128-&gt;128` using strides = the REVERSE of the
/// real config's `downsampling_ratios` (`[2,4,4,6,10]` -&gt; decoder strides `[10,6,4,4,2]`) --
/// &gt; final `snake1(128)` -&gt; `conv2(k=7,pad=3,NO bias): 128 -&gt; audio_channels(2)`.</para>
///
/// <para>The sizes come from the file, so YuE2's converter (six stages, half as wide, one stride of 5) runs here too, from a file with
/// stable-audio-tools' names.</para>
/// </summary>
public sealed class AceStepOobleckDecoderWeights
{
    public required float[] Conv1Weight { get; init; }
    public required float[] Conv1Bias { get; init; }
    public required OobleckDecoderBlockWeights[] Blocks { get; init; }
    public required float[] FinalSnakeAlpha { get; init; }
    public required float[] FinalSnakeBeta { get; init; }
    public required float[] Conv2Weight { get; init; } // no bias, real config

    /// <summary>Channels of a latent frame.</summary>
    public required int LatentChannels { get; init; }

    /// <summary>Channels before the first block and after each one.</summary>
    public required int[] Channels { get; init; }

    /// <summary>How many times longer each block makes the sound.</summary>
    public required int[] Strides { get; init; }

    /// <summary>Samples of a latent frame, per channel.</summary>
    public int SamplesPerFrame => Strides.Aggregate(1, (all, stride) => all * stride);

    /// <summary>A diffusers file, as ACE-Step 1.5 ships it.</summary>
    public static AceStepOobleckDecoderWeights Load(SafetensorsLoader loader) =>
        Load(loader, "decoder.conv1", i => ($"decoder.block.{i}.snake1", $"decoder.block.{i}.conv_t1"),
            (i, unit) => { string p = $"decoder.block.{i}.res_unit{unit + 1}"; return ($"{p}.snake1", $"{p}.conv1", $"{p}.snake2", $"{p}.conv2"); },
            _ => ("decoder.snake1", "decoder.conv2"));

    /// <summary>The names of stable-audio-tools, where every part is a numbered layer of the one around it.</summary>
    /// <param name="prefix">What stands before "layers.0" in the file.</param>
    public static AceStepOobleckDecoderWeights LoadNumbered(SafetensorsLoader loader, string prefix) =>
        Load(loader, $"{prefix}layers.0", i => ($"{prefix}layers.{i + 1}.layers.0", $"{prefix}layers.{i + 1}.layers.1"),
            (i, unit) => { string p = $"{prefix}layers.{i + 1}.layers.{unit + 2}.layers"; return ($"{p}.0", $"{p}.1", $"{p}.2", $"{p}.3"); },
            blocks => ($"{prefix}layers.{blocks + 1}", $"{prefix}layers.{blocks + 2}"));

    private static AceStepOobleckDecoderWeights Load(SafetensorsLoader loader, string first, Func<int, (string Snake, string Up)> block,
        Func<int, int, (string Snake1, string Conv1, string Snake2, string Conv2)> unit, Func<int, (string Snake, string Conv)> last)
    {
        int[] opening = loader.GetShape($"{first}.weight_v");
        List<OobleckDecoderBlockWeights> blocks = [];
        List<int> channels = [opening[0]], strides = [];
        for (int i = 0; loader.Contains($"{block(i).Up}.weight_v"); i++)
        {
            var (snake, up) = block(i);
            int[] shape = loader.GetShape($"{up}.weight_v"); // [in, out, 2 * stride]
            channels.Add(shape[1]);
            strides.Add(shape[2] / 2);
            blocks.Add(new OobleckDecoderBlockWeights
            {
                Snake1Alpha = loader.ReadF32($"{snake}.alpha"),
                Snake1Beta = loader.ReadF32($"{snake}.beta"),
                ConvTWeight = FoldWeightNorm(loader, up),
                ConvTBias = loader.ReadF32($"{up}.bias"),
                ResUnits = [LoadResUnit(loader, unit(i, 0)), LoadResUnit(loader, unit(i, 1)), LoadResUnit(loader, unit(i, 2))],
            });
        }

        var (finalSnake, finalConv) = last(blocks.Count);
        return new AceStepOobleckDecoderWeights
        {
            LatentChannels = opening[1],
            Channels = [.. channels],
            Strides = [.. strides],
            Conv1Weight = FoldWeightNorm(loader, first),
            Conv1Bias = loader.ReadF32($"{first}.bias"),
            Blocks = [.. blocks],
            FinalSnakeAlpha = loader.ReadF32($"{finalSnake}.alpha"),
            FinalSnakeBeta = loader.ReadF32($"{finalSnake}.beta"),
            Conv2Weight = FoldWeightNorm(loader, finalConv),
        };
    }

    private static OobleckResidualUnitWeights LoadResUnit(SafetensorsLoader loader, (string Snake1, string Conv1, string Snake2, string Conv2) names) => new()
    {
        Snake1Alpha = loader.ReadF32($"{names.Snake1}.alpha"),
        Snake1Beta = loader.ReadF32($"{names.Snake1}.beta"),
        Conv1Weight = FoldWeightNorm(loader, names.Conv1),
        Conv1Bias = loader.ReadF32($"{names.Conv1}.bias"),
        Snake2Alpha = loader.ReadF32($"{names.Snake2}.alpha"),
        Snake2Beta = loader.ReadF32($"{names.Snake2}.beta"),
        Conv2Weight = FoldWeightNorm(loader, names.Conv2),
        Conv2Bias = loader.ReadF32($"{names.Conv2}.bias"),
    };

    /// <summary>Folds `weight_g`(`[outCh,1,1]`)*`weight_v`(`[outCh,inCh,K]`)/||v[outCh,:,:]||_2 into a plain conv weight -- same PyTorch `weight_norm` (dim=0) convention as `Parler.DacWeights`/`Primitives.EncodecDecoderWeights`'s identically-shaped helpers.</summary>
    private static float[] FoldWeightNorm(SafetensorsLoader loader, string layer)
    {
        var g = loader.ReadF32($"{layer}.weight_g");
        var v = loader.ReadF32($"{layer}.weight_v");
        int[] vShape = loader.GetShape($"{layer}.weight_v");
        int outCh = vShape[0];
        int perChannel = v.Length / outCh;

        var folded = new float[v.Length];
        for (int o = 0; o < outCh; o++)
        {
            double sumSq = 0;
            int baseIdx = o * perChannel;
            for (int j = 0; j < perChannel; j++) { double vv = v[baseIdx + j]; sumSq += vv * vv; }
            float norm = (float)Math.Sqrt(sumSq);
            float scale = norm > 1e-12f ? g[o] / norm : 0f;
            for (int j = 0; j < perChannel; j++) folded[baseIdx + j] = v[baseIdx + j] * scale;
        }
        return folded;
    }
}

public sealed class OobleckDecoderBlockWeights
{
    public required float[] Snake1Alpha { get; init; }
    public required float[] Snake1Beta { get; init; }
    public required float[] ConvTWeight { get; init; } // ConvTranspose1d, [inCh, outCh, K] flat
    public required float[] ConvTBias { get; init; }
    public required OobleckResidualUnitWeights[] ResUnits { get; init; } // 3, dilations 1/3/9
}

public sealed class OobleckResidualUnitWeights
{
    public required float[] Snake1Alpha { get; init; }
    public required float[] Snake1Beta { get; init; }
    public required float[] Conv1Weight { get; init; } // k=7, dilated
    public required float[] Conv1Bias { get; init; }
    public required float[] Snake2Alpha { get; init; }
    public required float[] Snake2Beta { get; init; }
    public required float[] Conv2Weight { get; init; } // k=1
    public required float[] Conv2Bias { get; init; }
}

public static class AceStepOobleckDecoder
{
    /// <summary>Full real decode: `[latentChannels(64), T]` latent -&gt; `[audioChannels(2), T*hopLength]` stereo PCM (interleave channels yourself if a single interleaved buffer is needed). NOT tanh-clamped -- real Oobleck returns the raw final conv output.</summary>
    public static float[] Decode(AceStepOobleckDecoderWeights w, float[] latent, int latentLen)
    {
        var x = AceStepOobleckKernels.FullConv1d(latent, w.LatentChannels, w.Channels[0], latentLen, w.Conv1Weight, w.Conv1Bias, kernel: 7, dilation: 1, padding: 3);

        int ch = w.Channels[0];
        int curT = latentLen;
        for (int i = 0; i < w.Blocks.Length; i++)
        {
            int outCh = w.Channels[i + 1];
            int stride = w.Strides[i];
            (x, curT) = DecoderBlock(x, ch, outCh, curT, w.Blocks[i], stride);
            ch = outCh;
        }

        x = AceStepOobleckKernels.Snake(x, ch, curT, w.FinalSnakeAlpha, w.FinalSnakeBeta);
        var pcm = AceStepOobleckKernels.FullConv1d(x, ch, AceStepConfig.VaeAudioChannels, curT, w.Conv2Weight, bias: null, kernel: 7, dilation: 1, padding: 3);
        return pcm; // [audioChannels, curT]
    }

    /// <summary>
    /// <see cref="Decode"/> a stretch at a time, for the memory: the last block alone holds a number per sample and channel, several times over.
    /// Each stretch is converted with the frames that its sound depends on around it, so the result is the same.
    /// </summary>
    public static float[] DecodeInStretches(AceStepOobleckDecoderWeights w, float[] latent, int frames, int stretch = 256)
    {
        int samples = w.SamplesPerFrame, channels = AceStepConfig.VaeAudioChannels, margin = Reach(w);
        var pcm = new float[channels * frames * samples];
        for (int from = 0; from < frames; from += stretch)
        {
            int count = Math.Min(stretch, frames - from), left = Math.Max(0, from - margin), right = Math.Min(frames, from + count + margin), all = right - left;
            var part = new float[w.LatentChannels * all];
            for (int c = 0; c < w.LatentChannels; c++) latent.AsSpan(c * frames + left, all).CopyTo(part.AsSpan(c * all));
            var sound = Decode(w, part, all);
            for (int c = 0; c < channels; c++)
                sound.AsSpan(c * all * samples + (from - left) * samples, count * samples).CopyTo(pcm.AsSpan((c * frames + from) * samples));
        }
        return pcm;
    }

    /// <summary>How many latent frames away a frame can still change the sound of another one.</summary>
    private static int Reach(AceStepOobleckDecoderWeights w)
    {
        double frames = 3, places = 1; // The first convolution, then what each block sees at its own length.
        foreach (int stride in w.Strides)
        {
            frames += 1 / places; // The lengthening convolution covers two neighbours.
            places *= stride;
            frames += 3 * (1 + 3 + 9) / places;
        }
        return (int)Math.Ceiling(frames + 3 / places);
    }

    private static (float[] Data, int T) DecoderBlock(float[] x, int inCh, int outCh, int t, OobleckDecoderBlockWeights w, int stride)
    {
        var y = AceStepOobleckKernels.Snake(x, inCh, t, w.Snake1Alpha, w.Snake1Beta);
        int kernel = 2 * stride;
        int padding = (int)MathF.Ceiling(stride / 2f);
        // An odd stride needs one place more at the end for a length of exactly t * stride.
        var (up, outT) = AceStepOobleckKernels.ConvTranspose1d(y, inCh, outCh, t, w.ConvTWeight, w.ConvTBias, kernel, stride, padding, outputPadding: stride % 2);

        var cur = up;
        cur = AceStepOobleckKernels.ResidualUnit(cur, outCh, outT, w.ResUnits[0], dilation: 1);
        cur = AceStepOobleckKernels.ResidualUnit(cur, outCh, outT, w.ResUnits[1], dilation: 3);
        cur = AceStepOobleckKernels.ResidualUnit(cur, outCh, outT, w.ResUnits[2], dilation: 9);
        return (cur, outT);
    }
}
