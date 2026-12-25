using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.MossImage;

/// <summary>
/// Text conditioning of MOSS-Image from Qwen3.5 9B: the last layer's states after the final norm, for every token of one user turn that ends where the model would start to think.
/// Reference: ComfyUI text_encoders/moss_image.py.
/// </summary>
public static class MossImageTextConditioning
{
    public static string Render(string prompt) => "<|im_start|>user\n" + prompt.Trim() + "<|im_end|>\n<|im_start|>assistant\n<think>\n";

    /// <summary>Loads the reader once, reads each prompt, and releases it again.</summary>
    /// <returns>For each prompt its states [tokens, hidden], in the order of <paramref name="prompts"/>.</returns>
    public static float[][] Encode(string readerPath, params string[] prompts)
    {
        using var model = GgufModel.Open(readerPath);
        var sizes = ArchitectureModelResolver.ResolveHyperparams(model);
        if (!sizes.IsHybridSsm) throw new NotSupportedException($"MOSS-Image reads its prompt with Qwen3.5 9B; {Path.GetFileName(readerPath)} is another kind of model.");
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        int[][] tokens = [.. prompts.Select(prompt => tokenizer.Encode(Render(prompt)).ToArray())];

        using var processor = new CpuBackend();
        using var reader = new HybridGdnForwardPass(model, processor, sizes, maxContextLength: tokens.Max(t => t.Length) + 1);
        return Array.ConvertAll(tokens, ids =>
        {
            var states = new float[ids.Length * sizes.EmbeddingDim];
            reader.ExtractHiddenStates(ids, states);
            return states;
        });
    }
}
