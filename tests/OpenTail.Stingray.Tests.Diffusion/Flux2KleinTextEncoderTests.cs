using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Engine.Verification;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Real-weight checks for the FLUX.2 Klein Qwen3-4B text encoder: the chat template and special tokens, the output shape,
// and the padding invariance that the DiT relies on (real-token rows must not depend on the padding after them).
public sealed class Flux2KleinTextEncoderTests : HeavyTestBase
{
    private const string Prompt = "a red apple on a white table";

    private readonly ITestOutputHelper _output;

    public Flux2KleinTextEncoderTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    private static (string TextEncoderDir, string TokenizerDir)? FindKleinDirs()
    {
        string? root = ModelLocator.FindDeep("flux-2-klein-4b.safetensors");
        if (root is null) return null;
        string dir = Path.GetDirectoryName(root)!;
        string te = Path.Combine(dir, "text_encoder");
        string tok = Path.Combine(dir, "tokenizer");
        if (!Directory.Exists(te) || !Directory.Exists(tok)) return null;
        return (te, tok);
    }

    [Fact]
    public void Klein_TextEncoder_TokenizesTemplateWithSpecialTokens()
    {
        var dirs = FindKleinDirs();
        Assert.SkipUnless(dirs is not null, "FLUX.2 Klein text_encoder/tokenizer not found in any _models folder");
        using var enc = new Flux2KleinTextEncoder(dirs!.Value.TextEncoderDir, dirs.Value.TokenizerDir);
        int[] ids = enc.Tokenize(Prompt);
        Log($"[KleinTextEncoder] template tokens: {ids.Length}, first {ids[0]}, last {ids[^1]}");
        Assert.Equal(151644, ids[0]);   // <|im_start|>
        Assert.Contains(151667, ids);   // <think>
        Assert.Contains(151668, ids);   // </think>
        Assert.InRange(ids.Length, 15, 60);
    }

    [Fact]
    public void Klein_TextEncoder_ShapeAndFinite_Padded512()
    {
        var dirs = FindKleinDirs();
        Assert.SkipUnless(dirs is not null, "FLUX.2 Klein text_encoder/tokenizer not found in any _models folder");
        using var enc = new Flux2KleinTextEncoder(dirs!.Value.TextEncoderDir, dirs.Value.TokenizerDir);
        float[] emb = enc.Encode(Prompt);
        Assert.Equal(512 * 7680, emb.Length);

        int nonFinite = 0;
        foreach (float v in emb) if (!float.IsFinite(v)) nonFinite++;
        Log($"[KleinTextEncoder] output {emb.Length} values, non-finite {nonFinite}");
        Assert.Equal(0, nonFinite);

        int real = enc.Tokenize(Prompt).Length;
        double realEnergy = 0;
        for (int i = 0; i < real * 7680; i++) realEnergy += emb[i] * (double)emb[i];
        Assert.True(realEnergy > 0, "real-token rows are all zero");
    }

    [Fact]
    public void Klein_TextEncoder_RealRowsIndependentOfPadding()
    {
        var dirs = FindKleinDirs();
        Assert.SkipUnless(dirs is not null, "FLUX.2 Klein text_encoder/tokenizer not found in any _models folder");
        using var enc = new Flux2KleinTextEncoder(dirs!.Value.TextEncoderDir, dirs.Value.TokenizerDir);
        int real = enc.Tokenize(Prompt).Length;

        float[] padded = enc.Encode(Prompt, Flux2KleinTextEncoder.MaxSequenceLength);
        float[] unpadded = enc.Encode(Prompt, real);

        const int dim = 7680;
        float maxDiff = 0f, maxAbs = 0f;
        for (int i = 0; i < real * dim; i++)
        {
            float d = MathF.Abs(padded[i] - unpadded[i]);
            if (d > maxDiff) maxDiff = d;
            float a = MathF.Abs(unpadded[i]);
            if (a > maxAbs) maxAbs = a;
        }
        float relative = maxDiff / maxAbs;
        Log($"[KleinTextEncoder] real rows padded vs unpadded: max abs diff {maxDiff:G6}, max abs value {maxAbs:G6}, relative {relative:G4}");
        Assert.True(relative < 1e-3f, $"real-token rows depend on padding: relative diff {relative}");
    }
    // The encoder is a causal LM. After a question and the assistant turn, its next-token distribution should be
    // plausible English, so this checks the forward pass without any reference implementation.
    [Fact]
    public void Klein_TextEncoder_PredictsPlausibleNextTokens()
    {
        var dirs = FindKleinDirs();
        Assert.SkipUnless(dirs is not null, "FLUX.2 Klein text_encoder/tokenizer not found in any _models folder");
        using var enc = new Flux2KleinTextEncoder(dirs!.Value.TextEncoderDir, dirs.Value.TokenizerDir);
        var top = enc.PredictNextTokens("What is the capital of France?", 10);
        foreach (var (id, text, logit) in top) Log($"[KleinTextEncoder] next token {id} '{text}' logit {logit:F2}");
        Assert.Contains(top, c => c.Text.Trim() == "The" || c.Text.Trim() == "Paris");
    }
}
