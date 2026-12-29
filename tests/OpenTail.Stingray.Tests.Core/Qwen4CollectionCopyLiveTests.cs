using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>Checks the document-copy path against the real Qwen4 trunk and draft head.</summary>
public sealed class Qwen4CollectionCopyLiveTests
{
    [Fact]
    public void DocumentDrafts_PreserveGreedyOutput()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_TEST_COLLECTION_COPY_LIVE") == "1",
            "Set STINGRAY_TEST_COLLECTION_COPY_LIVE=1 to run the checkpoint test.");
        string? path = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = (int)Convert.ToInt64(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        const string document = "The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is Madrid. "
            + "The capital of Germany is Berlin. The capital of Portugal is Lisbon. The capital of Greece is Athens.";
        int[] prompt = tokenizer.Encode("The capital of France is Paris. The capital of Italy is").ToArray();
        int[] doc = tokenizer.Encode(document).ToArray();

        (int[] Tokens, long Accepted, long Drafted) Run(bool useDocument)
        {
            pass.ResetCache();
            ReadOnlySpan<float> logits = default;
            for (int i = 0; i < prompt.Length; i++) logits = pass.Forward(prompt[i], i);
            float[] saved = logits.ToArray();
            pass.PrefillMtp(prompt, 0);
            var decoder = new MtpDecoder(pass);
            decoder.Initialize(prompt.Length, saved);
            decoder.EnableCopyDrafts(prompt, useDocument ? [doc] : null);
            List<int> tokens = [];
            var clock = Stopwatch.StartNew();
            decoder.Decode(24, [], tokens.Add, pMin: 1f, draftN: 1);
            clock.Stop();
            Console.WriteLine($"COLLECTION_COPY docs={useDocument} tokens={tokens.Count} copied={decoder.CopyAccepted}/{decoder.CopyDrafted} decode_ms={clock.ElapsedMilliseconds}");
            return (tokens.ToArray(), decoder.CopyAccepted, decoder.CopyDrafted);
        }

        var baseline = Run(false);
        var withDocument = Run(true);
        var withDocumentAgain = Run(true);
        var baselineAgain = Run(false);
        Assert.Equal(baseline.Tokens, withDocument.Tokens);
        Assert.Equal(baseline.Tokens, withDocumentAgain.Tokens);
        Assert.Equal(baseline.Tokens, baselineAgain.Tokens);
        Assert.True(withDocument.Drafted > 0, "The fixture did not exercise copy drafting.");
        Assert.True(withDocument.Accepted > 0, "The fixture did not accept any document drafts.");
    }
}
