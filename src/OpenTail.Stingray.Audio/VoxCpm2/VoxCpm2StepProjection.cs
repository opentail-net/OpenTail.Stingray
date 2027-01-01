using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// The linear layers between VoxCPM2's networks, ported from <c>VoxCPM2StepProjectionRuntime</c> in the reference's <c>generator.cpp</c>. The reference works all of them out in every step, several of them
/// twice, for the language model's state and for its rounded form. Each is a function of its own here, as a step uses only some of them.
/// </summary>
public static class VoxCpm2StepProjection
{
    /// <summary>The language model's state squeezed to a few values, each rounded to one of its levels, and widened again: what the networks see of sound.</summary>
    public static float[] Round(VoxCpm2StepProjectionWeights w, float[] state)
    {
        int latent = w.FsqInProjBias.Length, levels = w.Levels;
        float[] few = VoxCpm2MiniCpmBidirectionalStack.Linear(state, w.FsqInProjWeight, w.FsqInProjBias, state.Length, latent);
        for (int i = 0; i < few.Length; i++) few[i] = MathF.Round(MathF.Tanh(few[i]) * levels) / levels;
        return VoxCpm2MiniCpmBidirectionalStack.Linear(few, w.FsqOutProjWeight, w.FsqOutProjBias, latent, state.Length);
    }

    /// <summary>What the residual network reads: the language model's state and the patch's embedding, joined and projected in VoxCPM2, added up in the first VoxCPM.</summary>
    public static float[] ResidualInput(VoxCpm2StepProjectionWeights w, float[] state, float[] embedding)
    {
        if (!w.Joins)
        {
            var sum = new float[state.Length];
            TensorPrimitives.Add(state, embedding, sum);
            return sum;
        }
        var both = new float[state.Length + embedding.Length];
        state.CopyTo(both, 0);
        embedding.CopyTo(both, state.Length);
        return VoxCpm2MiniCpmBidirectionalStack.Linear(both, w.FusionConcatProjWeight, w.FusionConcatProjBias, both.Length, state.Length);
    }

    /// <summary>What tells the sound network what to make: two rows in VoxCPM2, their sum in the first VoxCPM.</summary>
    public static float[][] Conditions(VoxCpm2StepProjectionWeights w, float[] state, float[] residual)
    {
        float[] first = VoxCpm2MiniCpmBidirectionalStack.Linear(state, w.LmToDitProjWeight, w.LmToDitProjBias, state.Length, w.LmToDitProjBias.Length);
        float[] second = VoxCpm2MiniCpmBidirectionalStack.Linear(residual, w.ResToDitProjWeight, w.ResToDitProjBias, residual.Length, w.ResToDitProjBias.Length);
        if (w.Joins) return [first, second];
        TensorPrimitives.Add(first, second, first);
        return [first];
    }

    /// <summary>Two values: going on, and stopping.</summary>
    public static float[] StopLogits(VoxCpm2StepProjectionWeights w, float[] state)
    {
        float[] inner = VoxCpm2MiniCpmBidirectionalStack.Linear(state, w.StopProjWeight, w.StopProjBias, state.Length, state.Length);
        DenseKernels.SiluInPlace(inner);
        return VoxCpm2MiniCpmBidirectionalStack.Linear(inner, w.StopHeadWeight, [], state.Length, 2);
    }
}
