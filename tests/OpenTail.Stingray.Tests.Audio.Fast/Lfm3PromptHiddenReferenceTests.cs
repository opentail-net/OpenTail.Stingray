// Compares the final normalized LM states consumed by the native speech bridge.
using System.IO.Compression;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3PromptHiddenReferenceTests
{
    private readonly ITestOutputHelper _output;
    public Lfm3PromptHiddenReferenceTests(ITestOutputHelper output) => _output = output;

    private static float[] Fixture(string suffix)
    {
        var assembly = typeof(Lfm3PromptHiddenReferenceTests).Assembly;
        string name = assembly.GetManifestResourceNames().Single(n => n.EndsWith(suffix, StringComparison.Ordinal));
        using Stream stream = assembly.GetManifestResourceStream(name)!;
        using var gzip = new GZipStream(stream, CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        gzip.CopyTo(bytes);
        return MemoryMarshal.Cast<byte, float>(bytes.ToArray()).ToArray();
    }

    private void Compare(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = 0, aa = 0, bb = 0, ab = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double a = actual[i], b = expected[i];
            error += (a - b) * (a - b);
            aa += a * a;
            bb += b * b;
            ab += a * b;
        }
        double rms = Math.Sqrt(error / bb), cosine = ab / Math.Sqrt(aa * bb);
        _output.WriteLine($"{label}: relative RMS {rms:G8}, cosine {cosine:G8}");
        Assert.True(rms <= 0.05 && cosine >= 0.999, $"{label}: RMS {rms:G8}, cosine {cosine:G8}");
    }

    [Fact(Timeout = 180_000)]
    public void TtsPromptAndSyntheticFeedback_MatchLlamaCppFinalHidden()
    {
        TestContext.Current.CancellationToken.ThrowIfCancellationRequested();
        string? path = ModelLocator.FindDeep("LFM3-Omni-2B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "LFM3 Q4 checkpoint required.");
        using var model = GgufModel.Open(path!);
        using var source = new GoldenForwardPassSource(model, maxContextLength: 512);
        using IForwardPass pass = source.Create();
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        const string prompt = "<|startoftext|><|im_start|>system\nPerform TTS in American English using a female voice.<|im_end|>\n" +
            "<|im_start|>user\nHello, world.<|im_end|>\n<|im_start|>assistant\n<think></think><|audio_start|>";
        int[] expectedTokens = [124894, 124899, 23630, 207, 116068, 336, 9754, 296, 1972, 3478, 1492, 267, 6672, 7902, 22, 124900, 207, 124899, 5922, 207, 35808, 20, 1530, 22, 124900, 207, 124899, 63514, 207, 124901, 124902, 125012];
        var tokens = tokenizer.Encode(prompt);
        Assert.Equal(expectedTokens, tokens);
        pass.Prefill(tokens);
        TestContext.Current.CancellationToken.ThrowIfCancellationRequested();
        Compare(pass.LastHidden, Fixture("prompt.hidden.f32.gz"), "prompt");
        Assert.True(pass.SupportsEmbeddingInput);
        float[] feedback = Enumerable.Range(0, 2048).Select(i => ((i * 17 % 101) - 50) / 100f).ToArray();
        pass.ForwardEmbedding(feedback, tokens.Count);
        Compare(pass.LastHidden, Fixture("feedback.hidden.f32.gz"), "feedback");
    }
}
