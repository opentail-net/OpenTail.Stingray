
namespace OpenTail.Stingray.Audio.MusicGen;

/// <summary>
/// Top-level MusicGen text-to-music generation: prompt -&gt; T5 conditioning -&gt; autoregressive
/// delayed-pattern decode over 4 EnCodec codebooks (with classifier-free guidance) -&gt; EnCodec
/// decode -&gt; mono 32kHz PCM.
///
/// <para><b>Classifier-free guidance null condition</b>: this implementation uses the real
/// AudioCraft/MusicGen convention of an all-ZERO encoder_hidden_states for the unconditional
/// branch (not a T5 encoding of an empty string) -- confirmed against AudioCraft's
/// `ClassifierFreeGuidanceDropout`/`ConditionFuser` null-conditioning behavior. This is the one
/// piece of this pipeline NOT yet golden-verified against a real independent reference run (see
/// docs/done/062-musicgen-implementation-plan.md) -- worth double-checking against real HF
/// `MusicgenForConditionalGeneration.generate` output before trusting audio quality closely tied
/// to guidance strength.</para>
/// </summary>
public sealed class MusicGenGenerator
{
    private readonly NonGatedT5EncoderWeights _textEncoderWeights;
    private readonly T5Tokenizer _tokenizer;
    private readonly MusicGenTransformerWeights _transformerWeights;
    private readonly Primitives.EncodecDecoderWeights _codecWeights;

    public MusicGenGenerator(
        NonGatedT5EncoderWeights textEncoderWeights,
        T5Tokenizer tokenizer,
        MusicGenTransformerWeights transformerWeights,
        Primitives.EncodecDecoderWeights codecWeights)
    {
        _textEncoderWeights = textEncoderWeights;
        _tokenizer = tokenizer;
        _transformerWeights = transformerWeights;
        _codecWeights = codecWeights;
    }

    /// <summary>Generates mono 32kHz PCM for `durationSeconds` of audio from a text prompt. `seed` drives sampling; pass `topK &lt;= 1` (or `temperature &lt;= 0`) for deterministic greedy decoding, useful for golden tests.</summary>
    public float[] Generate(string prompt, float durationSeconds, int seed = 0,
        float guidanceScale = MusicGenConfig.DefaultGuidanceScale,
        int topK = MusicGenConfig.DefaultTopK,
        float temperature = MusicGenConfig.DefaultTemperature, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int frames = Math.Max(1, (int)MathF.Round(durationSeconds * MusicGenConfig.FrameRate));
        float[][] text = MusicGenTextEncoder.Forward(_textEncoderWeights, _tokenizer.Tokenize(prompt));
        int[][] codes = AudiocraftGenerator.Generate(_transformerWeights.Lm, text, frames, seed, guidanceScale, topK, temperature, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        return EncodecDecoderKernels.Decode(_codecWeights, codes, cancellationToken);
    }
}
