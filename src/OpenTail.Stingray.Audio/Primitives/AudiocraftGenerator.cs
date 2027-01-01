using OpenTail.Stingray.Audio.MusicGen;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>Writes the sound codes of MusicGen and AudioGen, which differ in their networks' sizes only: delayed codebooks, classifier-free guidance, top-k.</summary>
internal static class AudiocraftGenerator
{
    /// <summary>Returns <c>[codebook][frames]</c>.</summary>
    /// <param name="text">The text encoder's states. The unconditional branch gets zeros in their place, as AudioCraft's own T5 conditioner gives it.</param>
    /// <param name="guidanceScale">1 or less leaves the unconditional branch out.</param>
    /// <param name="topK">1 or less always takes the likeliest code, as does a <paramref name="temperature"/> of 0.</param>
    public static int[][] Generate(AudiocraftLmModel lm, float[][] text, int frames, int seed, float guidanceScale, int topK, float temperature, CancellationToken cancellationToken)
    {
        bool guided = guidanceScale > 1f;
        float[][][] conditions = guided ? [text, [.. text.Select(row => new float[row.Length])]] : [text];
        AudiocraftLmKvCache[] caches = [.. conditions.Select(_ => new AudiocraftLmKvCache(lm.Layers.Length))];
        for (int i = 0; i < caches.Length; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            AudiocraftLmKernels.PrepareCrossAttention(lm, conditions[i], caches[i]);
        }

        var rng = new Random(seed);
        int codebooks = lm.Codebooks;
        int[][] generated = [.. Enumerable.Range(0, codebooks).Select(_ => new int[frames])];
        for (int step = 0; step < frames + codebooks - 1; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int[] column = DelayPattern.InputColumnForStep(codebooks, step, generated, bosOrPadToken: lm.CodebookSize);
            float[][][] branches = AudiocraftLmKernels.StepBatch(lm, column, caches); // both in one step, which reads the weights once
            for (int q = 0; q < codebooks; q++)
            {
                int frame = step - q; // codebook q runs q steps behind
                if (frame < 0 || frame >= frames) continue;
                float[] logits = branches[0][q];
                if (guided)
                {
                    float[] free = branches[1][q];
                    TensorPrimitives.Subtract(logits, free, logits);
                    TensorPrimitives.MultiplyAdd(logits, guidanceScale, free, logits);
                }
                generated[q][frame] = topK <= 1 || temperature <= 0f ? TensorPrimitives.IndexOfMax(logits) : TopKSampler.Sample(logits, temperature, topK, rng);
            }
        }
        return generated;
    }
}
