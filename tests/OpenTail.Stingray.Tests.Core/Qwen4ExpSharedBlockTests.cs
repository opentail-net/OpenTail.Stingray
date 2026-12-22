using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Several requests in one verify block (levers plan, B18): each must get, bit for bit, what it gets alone. Real 35B checkpoint with
/// its in-file draft head; skipped when it is absent.
/// </summary>
public sealed class Qwen4ExpSharedBlockTests(ITestOutputHelper output)
{
    private const string Copy = "Repeat this list exactly. alpha one, beta two, gamma three, delta four, epsilon five, zeta six. alpha one, beta two, gamma three,";

    [Fact]
    public void RequestsTogether_MatchEachAlone_ThroughPrefillDraftsRollbackAndSampling()
    {
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path != null, "Qwen4-35B-A3B Q4_K_M checkpoint required.");
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors, mtpHistoryMaxTokens: 256);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var adapter = new Qwen4ExpBatchedForwardPass(pass, hp, layers);
        Assert.True(adapter.CanStepTogether);
        var tok = GgufTokenizer.FromGgufModel(model);

        string[] prompts = [Copy, "The printing press was one of the most important inventions in history because", "A prime number is"];
        SamplingParams[] sampling =
        [
            new() { Temperature = 0, MaxNewTokens = 64, SpecType = SpecType.Mtp },
            new() { Temperature = 0.9f, TopP = 0.95f, TopK = 40, MaxNewTokens = 64, SpecType = SpecType.Mtp },
            new() { Temperature = 0, MaxNewTokens = 64, SpecType = SpecType.None },
        ];
        var ids = prompts.Select(p => tok.Encode(p).ToArray()).ToArray();

        var alone = Enumerable.Range(0, 3).Select(i => new Request(adapter, sampling[i], ids[i], i)).ToArray();
        var shared = Enumerable.Range(0, 3).Select(i => new Request(adapter, sampling[i], ids[i], i)).ToArray();
        try
        {
            foreach (var r in alone) r.Start(adapter.PrefillWithCache(r.Prompt, r.Cache).ToArray());
            var first = adapter.PrefillPackedMulti([.. ids.Select(x => (ReadOnlyMemory<int>)x)], [0, 0, 0], [.. shared.Select(r => r.Cache)], [true, true, true]);
            for (int i = 0; i < 3; i++)
            {
                shared[i].Start(first[i]!);
                Assert.True(first[i].AsSpan().SequenceEqual(alone[i].FirstLogits), $"prefill logits of request {i}");
            }
            Assert.NotNull(shared[0].Decoder);
            Assert.NotNull(shared[1].Decoder);
            Assert.Null(shared[2].Decoder);

            int most = 0, uneven = 0;
            for (int step = 0; step < 14; step++)
            {
                foreach (var r in alone)
                    if (r.Decoder is { } d) r.Take(adapter.VerifyBlock(r.Cache, d, r.Token, 40, [], r.Accepted, r.Sampling, r.Rng));
                    else r.Take(Sampler.Greedy(adapter.ForwardOne(r.Token, r.Position, r.Cache)));
                var requests = shared.Select(r => new Qwen4ExpBatchedForwardPass.StepRequest
                {
                    Cache = r.Cache, Token = r.Token, Position = r.Position, Limit = 40, Decoder = r.Decoder, Stops = [],
                    Accepted = r.Accepted, Sampling = r.Sampling, Rng = r.Rng,
                }).ToArray();
                adapter.StepTogether(requests);
                for (int i = 0; i < 3; i++) shared[i].Take(requests[i].Next ?? Sampler.Greedy(requests[i].Logits!));
                for (int i = 0; i < 3; i++) Assert.Equal(alone[i].Written, shared[i].Written);
                most = Math.Max(most, shared[0].Accepted.Count);
                if (shared[0].Accepted.Count != shared[1].Accepted.Count) uneven++;
            }
            for (int i = 0; i < 3; i++)
            {
                output.WriteLine($"{i}: accepted {shared[i].Decoder?.TotalDraftsAccepted}/{shared[i].Decoder?.TotalDraftsEmitted}: {tok.Decode(shared[i].Written)}");
                Assert.True(adapter.ForwardOne(shared[i].Token, shared[i].Position, shared[i].Cache).AsSpan()
                    .SequenceEqual(adapter.ForwardOne(alone[i].Token, alone[i].Position, alone[i].Cache)), $"state of request {i} after the steps");
            }
            // The run must have exercised copies, unequal acceptance and at least one rollback.
            Assert.True(most >= 4, $"longest accepted block {most}");
            Assert.True(uneven > 0);
            Assert.Contains(shared, r => r.Decoder is { } d && d.TotalDraftsAccepted < d.TotalDraftsEmitted);
        }
        finally
        {
            foreach (var r in alone.Concat(shared)) r.Cache.Dispose();
        }
    }

    private sealed class Request
    {
        private readonly Qwen4ExpBatchedForwardPass _adapter;
        public readonly ISequenceKvCache Cache;
        public readonly SamplingParams Sampling;
        public readonly int[] Prompt;
        public readonly Random Rng;
        public readonly List<int> Accepted = [], Written = [];
        public MtpDecoder? Decoder;
        public float[] FirstLogits = [];
        public int Token, Position;

        public Request(Qwen4ExpBatchedForwardPass adapter, SamplingParams sampling, int[] prompt, int seed)
        {
            (_adapter, Sampling, Prompt, Rng) = (adapter, sampling, prompt, new Random(seed));
            Cache = adapter.CreateCache();
            adapter.PrepareDrafts(Cache, sampling, prompt.Length);
        }

        public void Start(float[] logits)
        {
            FirstLogits = logits;
            Decoder = _adapter.StartDrafts(Cache, Prompt, logits);
            Token = Sampler.Sample(logits, Sampling, Rng);
            Written.Add(Token);
            Position = Prompt.Length;
        }

        public void Take(int next)
        {
            Written.AddRange(Accepted);
            Position += 1 + Accepted.Count;
            Written.Add(Token = next);
        }
    }
}
