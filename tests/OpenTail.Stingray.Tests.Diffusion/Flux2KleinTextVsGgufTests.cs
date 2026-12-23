using System.Linq;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// The FLUX.2 Klein text encoder (our safetensors Qwen3-4B forward) against the engine's GGUF Qwen3 forward on the official
// Qwen3-4B Q8_0 GGUF, on the same token ids. Both are Qwen3-4B; if the Klein encoder carries the same weights and our forward
// is right, the three tapped layers should agree closely (Q8 quantisation is the only difference).
public sealed class Flux2KleinTextVsGgufTests : HeavyTestBase
{
    private const string Prompt = "a red apple on a wooden table";
    private const int Hidden = 2560;

    private readonly ITestOutputHelper _output;

    public Flux2KleinTextVsGgufTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    [Fact]
    public void Klein_TextEncoder_TapsMatchQwen3GgufOnSameTokens()
    {
        string? root = ModelLocator.FindDeep("flux-2-klein-4b.safetensors");
        string? gguf = ModelLocator.FindDeep("Qwen3-4B-Q8_0.gguf");
        Assert.SkipUnless(root is not null && gguf is not null,
            "FLUX.2 Klein folder or the Qwen3-4B Q8_0 GGUF not found in any _models folder");

        string dir = Path.GetDirectoryName(root!)!;
        using var enc = new Flux2KleinTextEncoder(Path.Combine(dir, "text_encoder"), Path.Combine(dir, "tokenizer"));
        int[] ids = enc.Tokenize(Prompt);
        float[] klein = enc.Encode(Prompt, ids.Length); // no padding: rows are exactly the prompt tokens
        Log($"[KleinVsGguf] tokens {ids.Length}");

        using var model = GgufModel.Open(gguf!);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        hp = hp with { NumLayers = Math.Min(hp.NumLayers, 27) }; // the taps stop at layer 27
        using var cpu = new CpuBackend();
        using var fwd = new ForwardPass(model, cpu, hp);
        int[] tapLayers = { 8, 17, 26 };                          // HF hidden_states 9, 18, 27
        fwd.EnableHiddenTaps(tapLayers);
        fwd.Prefill(ids);
        Assert.Equal(tapLayers.Length * Hidden, fwd.HiddenTapDim); // taps are concatenated per token

        for (int ti = 0; ti < tapLayers.Length; ti++)
        {
            double dot = 0, nk = 0, ng = 0;
            float maxAbs = 0f;
            for (int t = 0; t < ids.Length; t++)
            {
                var g = fwd.HiddenTapsAt(t);
                for (int d = 0; d < Hidden; d++)
                {
                    double k = klein[t * 3 * Hidden + ti * Hidden + d];
                    double gv = g[ti * Hidden + d];
                    dot += k * gv; nk += k * k; ng += gv * gv;
                    float diff = MathF.Abs((float)(k - gv));
                    if (diff > maxAbs) maxAbs = diff;
                }
            }
            Log($"[KleinVsGguf] tap {ti} (hidden_states {tapLayers[ti] + 1}): cosine {dot / (Math.Sqrt(nk) * Math.Sqrt(ng)):F6}, max abs diff {maxAbs:G4}, klein rms {Math.Sqrt(nk / (ids.Length * (double)Hidden)):F4}, gguf rms {Math.Sqrt(ng / (ids.Length * (double)Hidden)):F4}");
        }
    }

    /// <summary>
    /// The same encoder reading a Qwen3-4B GGUF: the safetensors file's tokens and sizes, and at every prompt row the chat engine's hidden states for that GGUF.
    /// Against the safetensors weights Q4_K_M gives 0.98 on average at worst 0.92, and the engine the same: that is the file's rounding.
    /// </summary>
    [Theory]
    [InlineData("Qwen3-4B-Q8_0.gguf")]
    [InlineData("Qwen3-4B-Q4_K_M.gguf")]
    public void Klein_TextEncoder_ReadsAGguf(string file)
    {
        string? root = ModelLocator.FindDeep("flux-2-klein-4b.safetensors");
        string? gguf = ModelLocator.FindDeep(file);
        Assert.SkipUnless(root is not null && gguf is not null, $"FLUX.2 Klein folder or {file} not found in any _models folder");

        string dir = Path.GetDirectoryName(root!)!;
        using var full = new Flux2KleinTextEncoder(Path.Combine(dir, "text_encoder"), Path.Combine(dir, "tokenizer"));
        using var packed = new Flux2KleinTextEncoder(gguf!, "");
        int[] ids = full.Tokenize(Prompt);
        Assert.Equal(ids, packed.Tokenize(Prompt));
        Assert.Equal((full.Hidden, full.Layers, full.Intermediate, full.KvHeads), (packed.Hidden, packed.Layers, packed.Intermediate, packed.KvHeads));

        float[] taps = packed.Encode(Prompt, ids.Length);
        using var model = GgufModel.Open(gguf!);
        using var cpu = new CpuBackend();
        using var fwd = new ForwardPass(model, cpu, ArchitectureModelResolver.ResolveHyperparams(model) with { NumLayers = 27 }); // the taps stop at layer 27
        fwd.EnableHiddenTaps([8, 17, 26]);
        fwd.Prefill(ids);
        for (int tap = 0; tap < 3; tap++)
        {
            double worst = 1;
            for (int t = 0; t < ids.Length; t++)
                worst = Math.Min(worst, System.Numerics.Tensors.TensorPrimitives.CosineSimilarity(taps.AsSpan((3 * t + tap) * full.Hidden, full.Hidden), fwd.HiddenTapsAt(t).Slice(tap * full.Hidden, full.Hidden)));
            Log($"[KleinGguf] {file} tap {tap}: worst row {worst:F5}");
            Assert.True(worst > 0.998, $"tap {tap}: worst row {worst:F5}"); // measured 0.9987 to 0.9998; the engine rounds its inputs to 8 bits
        }
    }

    /// <summary>Klein 9B's encoder, Qwen3-8B from a GGUF, against the chat engine: the same most likely next token.</summary>
    [Fact]
    public void Klein9B_TextEncoder_NextTokenMatchesTheEngine()
    {
        string? gguf = ModelLocator.FindDeep("Qwen3-8B-Q4_K_M.gguf");
        Assert.SkipUnless(gguf is not null, "Qwen3-8B-Q4_K_M.gguf not found in any _models folder");
        using var enc = new Flux2KleinTextEncoder(gguf!, "");
        Assert.Equal(Flux2Params.Klein9B.ContextInDim, enc.OutDim);
        var ours = enc.PredictNextTokens(Prompt, 5);

        using var model = GgufModel.Open(gguf!);
        using var cpu = new CpuBackend();
        using var fwd = new ForwardPass(model, cpu, ArchitectureModelResolver.ResolveHyperparams(model));
        float[] logits = fwd.Prefill(enc.Tokenize(Prompt)).ToArray();
        var engine = Enumerable.Range(0, logits.Length).OrderByDescending(v => logits[v]).Take(5).ToArray();
        foreach (var k in ours) Log($"[Klein9BNext] encoder {k.Id} '{k.Text}' {k.Logit:F2}, engine {logits[k.Id]:F2}");
        Assert.Equal(engine[0], ours[0].Id);
    }

    // Full-depth check: the next-token logits after the prompt from the GGUF forward and from the Klein encoder's own forward.
    [Fact]
    public void Klein_TextEncoder_NextTokensMatchQwen3Gguf()
    {
        string? root = ModelLocator.FindDeep("flux-2-klein-4b.safetensors");
        string? gguf = ModelLocator.FindDeep("Qwen3-4B-Q8_0.gguf");
        Assert.SkipUnless(root is not null && gguf is not null,
            "FLUX.2 Klein folder or the Qwen3-4B Q8_0 GGUF not found in any _models folder");

        string dir = Path.GetDirectoryName(root!)!;
        using var enc = new Flux2KleinTextEncoder(Path.Combine(dir, "text_encoder"), Path.Combine(dir, "tokenizer"));
        var kleinTop = enc.PredictNextTokens(Prompt, 5);

        using var model = GgufModel.Open(gguf!);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        using var cpu = new CpuBackend();
        using var fwd = new ForwardPass(model, cpu, hp);
        float[] logits = fwd.Prefill(enc.Tokenize(Prompt)).ToArray();
        var ggufTop = Enumerable.Range(0, logits.Length).OrderByDescending(v => logits[v]).Take(5).ToArray();

        foreach (var k in kleinTop) Log($"[KleinNext] klein  {k.Id} '{k.Text}' logit {k.Logit:F2}");
        foreach (int v in ggufTop) Log($"[KleinNext] gguf   {v} '{enc.Decode(v)}' logit {logits[v]:F2}");
        Assert.Equal(kleinTop[0].Id, ggufTop[0]);
    }
}
