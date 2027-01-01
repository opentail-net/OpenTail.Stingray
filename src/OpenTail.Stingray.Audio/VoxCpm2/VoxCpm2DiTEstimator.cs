using System.Numerics.Tensors;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// Native C# port of VoxCPM2's DiT estimator (the flow-matching velocity-field network) forward
/// pass, from `generator.cpp`'s `VoxCPM2DiTEstimatorRuntime::Impl::build`/`run` and
/// `sinusoidal_time_embedding` (not guessed). Real, genuinely different design from F5-TTS's
/// AdaLN-Zero DiT (confirmed via this session's F5-TTS reuse check): NO modulation/gating at all
/// -- conditioning (`mu`, time, `cond`) is injected purely as PREFIX rows concatenated before the
/// noisy `x` rows in one sequence, consumed by ordinary self-attention through the SAME
/// bidirectional MiniCPM stack (<see cref="VoxCpm2MiniCpmBidirectionalStack"/>) the local encoder
/// uses. Real per-call sequence: `[mu(2 rows), time(1 row), cond(patchSize rows), x(patchSize
/// rows)]` -&gt; only the LAST `patchSize` rows (the `x` portion) survive after the transformer,
/// projected back to `featDim`.
/// </summary>
public static class VoxCpm2DiTEstimator
{
    public const int FeatDim = 64;
    public const int PatchSize = 4;
    private const int HiddenDim = VoxCpm2MiniCpmBidirectionalStack.HiddenDim;

    /// <summary>Real `sinusoidal_time_embedding`: sin/cos frequency embedding, `emb_scale =
    /// log(10000)/(half-1)`, `freq = exp(-index*emb_scale)`, `arg = 1000*timestep*freq`.</summary>
    public static float[] SinusoidalTimeEmbedding(float timestep, int hiddenSize)
    {
        if (hiddenSize <= 0 || hiddenSize % 2 != 0) throw new ArgumentException("hiddenSize must be even.", nameof(hiddenSize));
        int half = hiddenSize / 2;
        var output = new float[hiddenSize];
        double embScale = Math.Log(10000.0) / (half - 1);
        for (int i = 0; i < half; i++)
        {
            double freq = Math.Exp(-i * embScale);
            double arg = 1000.0 * timestep * freq;
            output[i] = (float)Math.Sin(arg);
            output[half + i] = (float)Math.Cos(arg);
        }
        return output;
    }

    /// <summary>
    /// One DiT estimator forward pass for a single CFG batch item. `x`/`cond` are
    /// `[PatchSize][FeatDim]` (patch-major); `mu` is the conditioning (each row `HiddenDim` wide): in VoxCPM2
    /// two rows that stand before the time, `[currentLmDitHidden, residualDitHidden]`; in the first VoxCPM one row, added to
    /// the time. The unconditional branch has zeros there.
    /// Returns `[PatchSize][FeatDim]` (patch-major), matching `x`'s own layout.
    /// </summary>
    public static float[][] Run(VoxCpm2DiTEstimatorWeights w, float[][] x, float[][] mu, float[][] cond, float timestep, float deltaTimestep) =>
        Run(w, x, [mu], cond, timestep, deltaTimestep)[0];

    /// <summary>The same for several conditioning prefixes in one pass, one output each: the two guidance branches differ in nothing else.</summary>
    public static float[][][] Run(VoxCpm2DiTEstimatorWeights w, float[][] x, float[][][] mus, float[][] cond, float timestep, float deltaTimestep)
    {
        foreach (var mu in mus)
            if (mu.Length is not (1 or 2) || mu.Length != mus[0].Length) throw new ArgumentException("Each mu must have 1 row, or each 2.", nameof(mus));

        int patchSize = x.Length, before = mus[0].Length == 1 ? 1 : 3;
        var xProj = new float[patchSize][];
        var condProj = new float[patchSize][];
        for (int i = 0; i < patchSize; i++)
        {
            xProj[i] = VoxCpm2MiniCpmBidirectionalStack.Linear(x[i], w.InProjWeight, w.InProjBias, FeatDim, HiddenDim);
            condProj[i] = VoxCpm2MiniCpmBidirectionalStack.Linear(cond[i], w.CondProjWeight, w.CondProjBias, FeatDim, HiddenDim);
        }

        float[] timeRow = w.TimeRow(timestep, deltaTimestep);

        int seqLen = before + patchSize + patchSize;
        var hidden = new float[mus.Length * seqLen][];
        for (int m = 0; m < mus.Length; m++)
        {
            int first = m * seqLen;
            if (before == 1)
            {
                hidden[first] = new float[HiddenDim];
                TensorPrimitives.Add(timeRow, mus[m][0], hidden[first]);
            }
            else
            {
                hidden[first] = mus[m][0];
                hidden[first + 1] = mus[m][1];
                hidden[first + 2] = timeRow;
            }
            condProj.CopyTo(hidden, first + before);
            xProj.CopyTo(hidden, first + before + patchSize);
        }

        hidden = VoxCpm2MiniCpmBidirectionalStack.Run(hidden, w.DecoderLayers, w.DecoderNorm, seqLen);

        var output = new float[mus.Length][][];
        for (int m = 0; m < mus.Length; m++)
        {
            output[m] = new float[patchSize][];
            for (int i = 0; i < patchSize; i++)
                output[m][i] = VoxCpm2MiniCpmBidirectionalStack.Linear(hidden[m * seqLen + before + patchSize + i], w.OutProjWeight, w.OutProjBias, HiddenDim, FeatDim);
        }
        return output;
    }
}
