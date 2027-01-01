using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// Real per-frame feature-generation loop wiring EVERY VoxCPM2 piece real-weight verified this
/// session (`base_lm`, `residual_lm`, <see cref="VoxCpm2StepProjection"/>,
/// <see cref="VoxCpm2CfmSolver"/>, <see cref="VoxCpm2LocalEncoder"/>) into the real algorithm
/// from `generator.cpp`'s `Impl::generate_once` (not guessed) -- a reference-audio-free
/// (`generate_zero_shot`-shaped) subset: no prompt/reference audio rows, only plain text prefill.
///
/// <para><b>Real prefill, reference-audio-free case</b> (`build_prefill_sequence` with
/// `prompt == nullptr`): every prefill row is a TEXT row (`text_mask=1`, `audio_mask=0`,
/// `feature=zero_patch`). Tracing `VoxCPM2PromptPrefillRuntime::Impl::build`'s real graph under
/// that condition (not guessed -- `audio_mask` zeroing the FSQ/current-embedding branches at
/// every position is exact, not an approximation): `masked_fsq` and `masked_current` are
/// identically zero at every step, so `lm_hidden_t = base_hidden_t` (raw post-final-norm
/// `base_lm` hidden, no FSQ contribution) and `residual_input_t = fusion_concat_proj(concat(
/// base_hidden_t, zeros))` at every step. Both networks read all rows in one go
/// (`ForwardPass.PrefillEmbeddings` with the state of every row, then `residual_lm.Run`), which gives
/// what one row at a time gives. The seed `lm_hidden`/`residual_hidden` for
/// `generate_once`'s loop are simply `base_hidden`/`residual_lm.Run`'s output at the LAST text
/// position (real `SliceModule({1, steps-1, 1})`), and the initial CFM `prefix_cond` is the real
/// all-zero patch (every prefill row's `feature` is `zero_patch` in this reference-audio-free
/// case, so `prefix_cond`'s last real assignment before the loop is unconditionally zero).</para>
///
/// <para><b>Real per-iteration algorithm</b> (`generate_once`, lines ~1568-1607, not guessed):
/// each iteration makes the patch from <see cref="VoxCpm2StepProjection.Conditions"/> of the two states, and only then does
/// the patch's embedding go through `base_lm` and, with the rounded state, into `residual_lm`: both seed the NEXT iteration.
/// Getting this backwards would silently produce wrong DiT conditioning.</para>
/// </summary>
public static class VoxCpm2Generator
{
    public const int HiddenDim = 2048;
    public const int DitHiddenDim = VoxCpm2MiniCpmBidirectionalStack.HiddenDim; // 1024
    public const int PatchSize = VoxCpm2DiTEstimator.PatchSize;
    public const int FeatDim = VoxCpm2DiTEstimator.FeatDim;

    public readonly struct Result(float[][][] patches, bool stoppedEarly)
    {
        /// <summary>Real per-frame `[PatchSize][FeatDim]`-shaped patches (real
        /// `generated_features`, patch-major -- concatenate/flatten before feeding the AudioVAE
        /// decoder, which expects channel-major `[LatentDim * frames]`).</summary>
        public float[][][] Patches { get; } = patches;
        public bool StoppedEarly { get; } = stoppedEarly;
    }

    /// <summary>
    /// Runs the real text-prefill + per-frame `generate_once` loop. `baseLmFwd` must be a fresh
    /// (just-constructed, empty-KV-cache) <see cref="ForwardPass"/> over VoxCPM2's `base_lm`;
    /// `residualLm` must be freshly `Reset()`.
    /// </summary>
    public static Result Generate(
        ForwardPass baseLmFwd,
        VoxCpm2ResidualLm residualLm,
        VoxCpm2StepProjectionWeights projWeights,
        VoxCpm2DiTEstimatorWeights ditWeights,
        VoxCpm2LocalEncoderWeights encoderWeights,
        int[] promptTokenIds,
        int maxPatches,
        int cfmTimesteps,
        float cfgValue,
        int minTokens,
        Random noiseRng)
    {
        if (promptTokenIds.Length == 0) throw new ArgumentException("Prompt must be non-empty.", nameof(promptTokenIds));
        return GenerateWithPrompt(baseLmFwd, residualLm, projWeights, ditWeights, encoderWeights, [.. promptTokenIds.Select(PrefillRow.Text)],
            maxPatches, cfmTimesteps, cfgValue, minTokens, noiseRng);
    }

    /// <summary>Real prefill row: either a TEXT token, or an AUDIO patch (real continuous
    /// `[PatchSize][FeatDim]` latent features from <see cref="VoxCpm2AudioVaeDecoder.Encode"/>,
    /// chunked into <see cref="PatchSize"/>-frame patches -- `AudioFeature` is the raw patch used
    /// for `prefix_cond` seeding, `AudioEmbedding` is that SAME patch already projected through
    /// <see cref="VoxCpm2LocalEncoder.EncodePatch"/>, the real `current_embeddings` row value).</summary>
    public readonly struct PrefillRow
    {
        public int? TextToken { get; init; }
        public float[][]? AudioFeature { get; init; }
        public float[]? AudioEmbedding { get; init; }
        public bool IsAudio => AudioFeature != null;

        public static PrefillRow Text(int token) => new() { TextToken = token };
        public static PrefillRow Audio(float[][] feature, float[] embedding) => new() { AudioFeature = feature, AudioEmbedding = embedding };
    }

    /// <summary>
    /// Real, general reference-audio-AWARE prefill + `generate_once` loop, ported from
    /// `VoxCPM2PromptPrefillRuntime::Impl::build`'s full real graph (not the text-only
    /// simplification <see cref="Generate"/> uses) -- supports real voice-cloning/reference-audio
    /// conditioning via mixed TEXT/AUDIO prefill rows (build the row sequence with
    /// <see cref="PrefillRow.Text"/>/<see cref="PrefillRow.Audio"/>, matching the real reference's
    /// `build_prefill_sequence` order: optional `[refAudioStart, ...reference patches...,
    /// refAudioEnd]`, then the target text tokens, then `audioStartTokenId`, then optional
    /// `[...prompt patches...]`).
    ///
    /// <para>Real per-row formula (traced from the reference's actual graph, not approximated):
    /// at every row, `base_hidden = base_lm(row's embedding)`; `fsq = FSQ(base_hidden)` (the SAME
    /// bottleneck, <see cref="VoxCpm2StepProjection.Round"/>); `lm_hidden = row.IsAudio ? fsq : base_hidden`
    /// (TEXT rows keep the raw hidden state, AUDIO rows are FSQ-quantized); `masked_current =
    /// row.IsAudio ? row.AudioEmbedding : zero`; `residual_input = fusion_concat_proj(concat(
    /// lm_hidden, masked_current))`; `residual_hidden = residual_lm(residual_input)`. The
    /// loop's seed `lm_hidden`/`residual_hidden` are the LAST row's values; the initial CFM
    /// `prefix_cond` is the LAST row's real feature (`zero_patch` for a text row, the real raw
    /// audio patch for an audio row -- matches the reference's own unconditional
    /// `prefix_cond = row.feature` assignment on every row).</para>
    /// </summary>
    public static Result GenerateWithPrompt(
        ForwardPass baseLmFwd,
        VoxCpm2ResidualLm residualLm,
        VoxCpm2StepProjectionWeights projWeights,
        VoxCpm2DiTEstimatorWeights ditWeights,
        VoxCpm2LocalEncoderWeights encoderWeights,
        IReadOnlyList<PrefillRow> rows,
        int maxPatches,
        int cfmTimesteps,
        float cfgValue,
        int minTokens,
        Random noiseRng,
        int patchSize = PatchSize)
    {
        if (rows.Count == 0) throw new ArgumentException("Prefill rows must be non-empty.", nameof(rows));

        int hiddenDim = projWeights.StopProjBias.Length;
        var zeroHidden = new float[hiddenDim];
        var zeroPatch = new float[patchSize][];
        for (int p = 0; p < patchSize; p++) zeroPatch[p] = new float[FeatDim];

        // Everything known goes through each network in one go: the weights are read from memory once instead of once per row.
        var embeddings = new float[rows.Count * hiddenDim];
        for (int i = 0; i < rows.Count; i++)
        {
            var row = embeddings.AsSpan(i * hiddenDim, hiddenDim);
            if (rows[i].IsAudio) rows[i].AudioEmbedding.CopyTo(row);
            else baseLmFwd.TokenEmbedding(rows[i].TextToken!.Value, row);
        }
        var states = new float[embeddings.Length];
        baseLmFwd.PrefillEmbeddings(embeddings, rows.Count, 0, states);

        var lmHidden = zeroHidden;
        var residualInputs = new float[embeddings.Length];
        for (int i = 0; i < rows.Count; i++)
        {
            float[] state = states[(i * hiddenDim)..((i + 1) * hiddenDim)];
            lmHidden = rows[i].IsAudio ? VoxCpm2StepProjection.Round(projWeights, state) : state;
            VoxCpm2StepProjection.ResidualInput(projWeights, lmHidden, rows[i].AudioEmbedding ?? zeroHidden).CopyTo(residualInputs, i * hiddenDim);
        }
        float[] residualHidden = residualLm.Run(residualInputs, rows.Count);
        float[][] prefixCond = rows[^1].AudioFeature ?? zeroPatch;

        var patches = new List<float[][]>();
        bool stoppedEarly = false;
        int position = rows.Count;
        for (int index = 0; index < maxPatches; index++)
        {
            var mu = VoxCpm2StepProjection.Conditions(projWeights, lmHidden, residualHidden);
            var patch = VoxCpm2CfmSolver.GeneratePatch(ditWeights, mu, prefixCond, cfmTimesteps, cfgValue, meanMode: false, noiseRng);
            patches.Add(patch);
            prefixCond = patch;

            if (index > minTokens && StopClass(VoxCpm2StepProjection.StopLogits(projWeights, lmHidden)) == 1)
            {
                stoppedEarly = true;
                break;
            }

            var currEmbed = VoxCpm2LocalEncoder.EncodePatch(encoderWeights, patch, hiddenDim);
            baseLmFwd.ForwardEmbedding(currEmbed, position++);
            lmHidden = VoxCpm2StepProjection.Round(projWeights, baseLmFwd.LastHidden.ToArray());
            residualHidden = residualLm.Step(VoxCpm2StepProjection.ResidualInput(projWeights, lmHidden, currEmbed));
        }

        return new Result([.. patches], stoppedEarly);
    }

    /// <summary>Real `stop_class`: argmax of the real 2-logit stop head.</summary>
    private static int StopClass(float[] stopLogits) => stopLogits[1] > stopLogits[0] ? 1 : 0;
}
