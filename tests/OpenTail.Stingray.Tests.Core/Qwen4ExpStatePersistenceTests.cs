using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

using static OpenTail.Stingray.Tests.Core.Qwen4ExpTestSupport;

/// <summary>
/// Cold sessions for qwen4exp: a sequence's whole state (GDN recurrent and conv states, PLE history and hasher, QSA rows)
/// saved to bytes and loaded into a fresh state continues exactly as the original. Real trunk; skipped when absent.
/// </summary>
public sealed class Qwen4ExpStatePersistenceTests
{
    private const string Text =
        "The printing press was one of the most important inventions in history. Johannes Gutenberg developed movable type in Mainz.";

    [Fact]
    public void ExportedState_ImportedIntoAFreshSequence_ContinuesBitIdentically()
    {
        string? path = TrunkPath();
        Assert.SkipUnless(path is not null, "Qwen3.8-Flash-Next UD-IQ1_S checkpoint is required (paged, 72.5 GB).");

        using var model = GgufModel.Open(path!);
        int totalLayers = (int)Convert.ToInt64(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, totalLayers);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors);
        var tok = GgufTokenizer.FromGgufModel(model);
        int[] prompt = tok.Encode(Text).ToArray();

        // Original: the prompt (layer-major prefill), then four greedy tokens.
        using var original = pass.CreateSequenceState();
        var lg = pass.PrefillSequence(prompt, 0, original, wantLogits: true).ToArray();
        byte[] saved = original.Export();
        var reference = Greedy(pass, original, lg, prompt.Length, 4);

        // Restored: a fresh sequence loaded from the bytes continues from the same logits.
        using var restored = pass.CreateSequenceState();
        restored.Import(saved);
        Assert.Equal(prompt.Length, restored.TokensProcessed);
        var continued = Greedy(pass, restored, lg, prompt.Length, 4);

        Assert.Equal(reference.Tokens, continued.Tokens);
        for (int i = 0; i < reference.Logits.Count; i++)
            Assert.True(reference.Logits[i].AsSpan().SequenceEqual(continued.Logits[i]), $"logits differ after restore at step {i}");

        // A second export of the restored state (before it moved on) is byte-identical to the first.
        using var again = pass.CreateSequenceState();
        again.Import(saved);
        Assert.True(saved.AsSpan().SequenceEqual(again.Export()), "re-exported state differs from the saved bytes");

        // A state from a different layout is refused, not half-loaded.
        Assert.Throws<InvalidDataException>(() => again.Import(saved.AsSpan(0, 12)));
    }

    private static (List<int> Tokens, List<float[]> Logits) Greedy(Qwen4ExpForwardPass pass, Qwen4ExpSequenceState s, float[] logits, int pos, int steps)
    {
        var tokens = new List<int>();
        var all = new List<float[]>();
        float[] lg = logits;
        for (int i = 0; i < steps; i++)
        {
            int t = Argmax(lg);
            tokens.Add(t);
            lg = pass.Forward(t, pos + i, s).ToArray();
            all.Add(lg);
        }
        return (tokens, all);
    }
}
