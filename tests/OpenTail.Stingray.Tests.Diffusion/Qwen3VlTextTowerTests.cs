using System.Linq;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// The Qwen3-VL 8B text tower (general.architecture qwen3vl, Q8_0 GGUF from the Hub) through the engine's own forward pass.
// A correct causal LM continues a question plausibly, so the next-token check is an independent sanity test of the path that
// the Qwen-Image-2.1 text encoder needs (plan Phase 4, item 4.3).
public sealed class Qwen3VlTextTowerTests : HeavyTestBase
{
    private readonly ITestOutputHelper _output;

    public Qwen3VlTextTowerTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    [Fact]
    public void Qwen3Vl8B_TextTower_NextTokenIsPlausible()
    {
        string? gguf = ModelLocator.FindDeep("Qwen3VL-8B-Instruct-Q8_0.gguf");
        Assert.SkipUnless(gguf is not null, "Qwen3VL-8B-Instruct-Q8_0.gguf not found in any _models folder");

        using var model = GgufModel.Open(gguf!);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        string prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        var ids = tokenizer.Encode(prompt).ToArray();
        Log($"[Qwen3VL] prompt tokens {ids.Length}, layers {hp.NumLayers}");

        using var cpu = new CpuBackend();
        using var fwd = new ForwardPass(model, cpu, hp);
        float[] logits = fwd.Prefill(ids).ToArray();
        var top = Enumerable.Range(0, logits.Length).OrderByDescending(v => logits[v]).Take(5).ToArray();
        foreach (int v in top) Log($"[Qwen3VL] next {v} '{tokenizer.Decode(new[] { v })}' logit {logits[v]:F2}");

        bool plausible = top.Any(v => tokenizer.Decode(new[] { v }).Trim() is "The" or "Paris");
        Assert.True(plausible, "the top five next tokens do not include 'The' or 'Paris'");
    }
}
