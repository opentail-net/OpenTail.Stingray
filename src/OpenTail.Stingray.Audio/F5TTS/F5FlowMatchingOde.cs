
namespace OpenTail.Stingray.Audio.F5TTS;

/// <summary>
/// F5-TTS's Euler flow-matching ODE sampler with classifier-free guidance, ported from
/// `examples/f5-tts-py/f5_tts/model/cfm.py`'s `CFM.sample`. `condMel` is the reference-audio mel
/// (real frames in its prefix, zero-padded to `numFrames` -- fixed for the whole trajectory, per
/// `step_cond` in the reference: conditioning is NOT recomputed every step).
///
/// The steps are the reference's: "Empirically Pruned Step Sampling" (`use_epss=True`) for 5, 6, 7, 10, 12 and 16 steps, evenly spaced times for any other number,
/// both bent by the sway coefficient of -1; the guidance is the 2.0 of its command line for every step (`utils_infer.py`).
/// </summary>
public static class F5FlowMatchingOde
{
    public const int DefaultSteps = 16;

    public static float[] Solve(
        F5TtsWeights w,
        float[] condMel,
        ReadOnlySpan<int> text,
        int numFrames,
        int steps = DefaultSteps,
        float cfgStrength = 2.0f,
        float swaySamplingCoef = -1.0f,
        int seed = 42,
        F5GpuModel? gpu = null)
    {
        int melDim = F5TtsWeights.MelDim;
        var rng = new Random(seed);
        var x = new float[numFrames * melDim];
        for (int i = 0; i < x.Length; i++)
        {
            // Box-Muller N(0,1), matching torch.randn_like semantics closely enough for inference
            // (production sampling noise, not a value under golden-exactness verification).
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            x[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }

        var nullCond = new float[condMel.Length];
        var tokenArray = text.ToArray();

        // Caching: textEmbed and rotaryCos/Sin are invariant across all ODE steps
        var (rotaryCos, rotarySin) = F5RotaryEmbedding.Precompute(w.RotaryInvFreq, numFrames);
        bool guided = cfgStrength >= 1e-5f;
        var textEmbedCond = F5TextEmbedding.Forward(w, tokenArray, numFrames, dropText: false);
        float[] textEmbedUncond = guided ? F5TextEmbedding.Forward(w, tokenArray, numFrames, dropText: true) : [];

        using var room = gpu?.Room(numFrames, rotaryCos, rotarySin);
        float[] times = Times(steps);
        for (int step = 0; step < steps; step++)
        {
            float t = Sway(times[step], swaySamplingCoef);
            float dt = Sway(times[step + 1], swaySamplingCoef) - t;

            float[] v, unguided = [];
            if (room is not null)
            {
                v = gpu!.Velocity(room, x, condMel, textEmbedCond, t, numFrames);
                if (guided) unguided = gpu.Velocity(room, x, nullCond, textEmbedUncond, t, numFrames);
            }
            else if (guided)
                (v, unguided) = F5DiTModel.ForwardVelocityBatch2(w, x, condMel, nullCond, textEmbedCond, textEmbedUncond, t, numFrames, rotaryCos, rotarySin);
            else
                v = F5DiTModel.ForwardVelocity(w, x, condMel, textEmbedCond, t, numFrames, rotaryCos, rotarySin);

            if (guided)
                for (int i = 0; i < v.Length; i++) v[i] += (v[i] - unguided[i]) * cfgStrength;
            System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(v, dt, x, x);
        }

        return x;
    }

    /// <summary>The times between the steps, `steps` + 1 of them from 0 to 1 (`get_epss_timesteps`).</summary>
    internal static float[] Times(int steps)
    {
        int[]? of32 = steps switch
        {
            5 => [0, 2, 4, 8, 16, 32],
            6 => [0, 2, 4, 6, 8, 16, 32],
            7 => [0, 2, 4, 6, 8, 16, 24, 32],
            10 => [0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32],
            12 => [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32],
            16 => [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
            _ => null,
        };
        return of32 is not null ? [.. of32.Select(n => n / 32f)] : [.. Enumerable.Range(0, steps + 1).Select(n => (float)n / steps)];
    }

    private static float Sway(float t, float coef)
    {
        if (MathF.Abs(coef) < 1e-4f) return t;
        float swayed = t + coef * (MathF.Cos(MathF.PI / 2f * t) - 1f + t);
        return Math.Clamp(swayed, 0f, 1f);
    }
}
