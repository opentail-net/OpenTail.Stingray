using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Xtts;

/// <summary>
/// XTTS-v2's GPT-2 trunk (`gpt.gpt`, a standard HuggingFace `GPT2Model`, see <see cref="XttsGptWeights"/>): <see cref="Gpt2Network"/> and a last norm, `ln_f`.
/// It takes input embeddings; XTTS's own text, sound and position embeddings are the caller's (<see cref="XttsGptEmbeddings"/>).
/// </summary>
public static class XttsGptTrunk
{
    /// <summary>A whole prompt [rows, ModelDim] into an empty memory. Returns the last row after `ln_f`.</summary>
    public static float[] Prompt(XttsGptWeights w, HeadKvCache[] cache, float[] rowsMajor, int rows) => FinalNorm(w, w.Network.Run([.. rowsMajor], rows, rows - 1, cache));

    /// <summary>The next position [ModelDim]. Returns it after `ln_f`.</summary>
    public static float[] Step(XttsGptWeights w, HeadKvCache[] cache, ReadOnlySpan<float> input)
    {
        float[] x = input.ToArray();
        w.Network.Step(x, cache);
        return FinalNorm(w, x);
    }

    /// <summary>All rows of [rows, ModelDim] after `ln_f`, without a memory.</summary>
    public static float[] Forward(XttsGptWeights w, float[] rowsMajor, int rows)
    {
        float[] x = w.Network.Run([.. rowsMajor], rows), y = new float[x.Length];
        Gpt2Network.NormRows(x, rows, w.FinalNormWeight, w.FinalNormBias, y);
        return y;
    }

    private static float[] FinalNorm(XttsGptWeights w, float[] x)
    {
        var y = new float[XttsGptWeights.ModelDim];
        Gpt2Network.Norm(x.AsSpan(0, y.Length), w.FinalNormWeight, w.FinalNormBias, y);
        return y;
    }
}
