using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.ForwardPass;

/// <summary>
/// One data-driven test for every file under <c>Goldens/</c> (docs/done/2026-10-08-golden-parity-and-admission-tooling-plan.md):
/// the recorded prompt token ids go into the model (no tokenizer involved), the greedy continuation is compared with the llama.cpp
/// reference, mismatches are classified as near-ties or divergences by logit gap, and the stepwise-decode vs single-pass-prefill
/// self-check runs. Adding a model's receipt means adding a JSON file, not a test class. A missing checkpoint skips loudly with the
/// file name wanted and every folder searched.
/// </summary>
public sealed class GoldenParityTests : HeavyTestBase
{
    private static string? RepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir is not null && !File.Exists(Path.Combine(dir, "CLAUDE.md"))) dir = Path.GetDirectoryName(dir);
        return dir;
    }

    private static string? GoldensDir() =>
        RepoRoot() is { } root ? Path.Combine(root, "tests", "OpenTail.Stingray.Tests.ForwardPass", "Goldens") : null;

    public static IEnumerable<TheoryDataRow<string>> GoldenFiles()
    {
        var dir = GoldensDir();
        var files = dir is not null && Directory.Exists(dir)
            ? Directory.EnumerateFiles(dir, "*.json").OrderBy(f => f, StringComparer.OrdinalIgnoreCase).Select(Path.GetFileName).ToList()
            : [];
        if (files.Count == 0) yield return new TheoryDataRow<string>("(no goldens checked in yet)");
        foreach (var f in files) yield return new TheoryDataRow<string>(f!);
    }

    [Theory]
    [MemberData(nameof(GoldenFiles))]
    public void Golden_MatchesTheRecordedReference(string goldenFile, bool requireExact = false)
    {
        var dir = GoldensDir();
        Assert.SkipWhen(dir is null || goldenFile.StartsWith('(') || !File.Exists(Path.Combine(dir, goldenFile)), "no golden to run");

        var golden = GoldenFile.Load(Path.Combine(dir!, goldenFile));
        var path = ModelLocator.FindDeep(golden.Model.FileName);
        Assert.SkipWhen(path is null,
            ModelLocator.DescribeMiss([golden.Model.FileName], ModelLocator.Roots())
            + (golden.Model.Source is { } src ? $" Obtain it from {src} (e.g. `stingray pull -r {src}`)." : ""));

        using var modelHandle = SharedModelCacheFixture.Instance.Acquire(path!);
        // Guards the old parity classes asserted by hand: the architecture string, and any hyperparameters the golden pins for this file.
        string arch = Convert.ToString(modelHandle.Model.Metadata["general.architecture"]) ?? "";
        Assert.Equal(golden.Architecture, arch, ignoreCase: true);
        var guardFailures = HyperparameterExpectations.Check(ArchitectureModelResolver.ResolveHyperparams(modelHandle.Model), golden.ExpectedHyperparameters);
        Assert.True(guardFailures.Count == 0, "hyperparameter guards failed: " + string.Join("; ", guardFailures));
        using var source = new GoldenForwardPassSource(modelHandle.Model, maxContextLength: 2048);
        using var scope = new GoldenEngineSettingsScope(golden.EngineSettings);

        var pin = ModelFingerprinter.CheckPin(golden, path!);
        var result = GoldenParityRunner.Run(golden, source.Create);
        string pinLine = pin.Describe(golden.Model.FileName);
        Assert.True(result.Passed, (pin.Status == PinStatus.Mismatch ? pinLine + Environment.NewLine : "") + result.Format());
        // requireExact: a NearTie verdict is not enough (it still passes when per-case matches drop, e.g. with YaRN disabled).
        if (requireExact) Assert.DoesNotContain("NearTie", result.Format());
        Console.WriteLine(pinLine);
        Console.WriteLine(result.Format());   // visible with -verbose: near-ties are reported even when they pass
    }

    /// <summary>
    /// Named entry for the falcon-h1 receipt (Q8_0, llama-server 10306), so it can run alone with <c>-method</c>; the data-driven rows above run every file.
    /// A missing checkpoint skips loudly. Admission evidence: <c>admit-arch --golden</c> reported PASS (NearTie) on this file (2026-11-28).
    /// </summary>
    [Fact]
    public void FalconH1_Q8_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("falcon-h1.golden.json");

    /// <summary>
    /// Named entry for the k2-horizon receipt (1B Q8_0 checkpoint, llama.cpp 36d818e16): a short and a long prompt, teacher-forced, both reproduced exactly.
    /// The long prompt is the one that exercises the YaRN low-frequency rope dimensions past the short-prompt range.
    /// </summary>
    [Fact]
    public void K2Horizon_Q8_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("k2-horizon.golden.json", requireExact: true);

    /// <summary>
    /// Named entry for the arcee receipt (AFM-4.5B Q8_0, llama.cpp 36d818e16): a short and a long prompt, teacher-forced, both reproduced exactly.
    /// Exercises the non-gated ReLU-squared FFN (ffn_up and ffn_down only) and the YaRN rope (factor 20, original context 4096).
    /// </summary>
    [Fact]
    public void Arcee_Q8_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("arcee.golden.json", requireExact: true);
    /// <summary>
    /// Named entry for the BitNet b1.58 large receipt (F16, llama.cpp 36d818e16, build 12727): a 186-token passage and a short prompt,
    /// teacher-forced, both reproduced exactly by the standalone <c>BitNetForwardPass</c> (the dense pass is not used for this family).
    /// Heavy: it loads the 1.36 GiB checkpoint. Run this method alone (<c>-method</c>), not the whole class.
    /// </summary>
    [Fact]
    public void BitNet_F16_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("bitnet.golden.json", requireExact: true);

    /// <summary>
    /// Named entry for the ERNIE-4.5 21B-A3B MoE receipt (Q5_K_M, llama.cpp 36d818e16): softmax routing whose top-k choice uses the selection bias
    /// (exp_probs_b), 64 experts, 6 used, shared experts. Teacher-forced, a short and a long prompt, both required exact.
    /// </summary>
    [Fact]
    public void Ernie45Moe_Q5_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("ernie4_5-moe.golden.json", requireExact: true);

    /// <summary>
    /// Named entry for the AI21 Jamba Reasoning 3B receipt (F16, llama.cpp 36d818e16): Mamba-1 recurrent layers (per-channel decay,
    /// dt/B/C RMS norms) interleaved with attention layers without RoPE, dense FFN. Teacher-forced, a short and a long prompt, both required exact.
    /// </summary>
    [Fact]
    public void Jamba_F16_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("jamba.golden.json", requireExact: true);

    /// <summary>
    /// Named entry for the BLOOM-560M F16 receipt (llama.cpp 36d818e16): ALiBi (max bias 8), no RoPE, an embedding LayerNorm
    /// (token_embd_norm) before layer 0, LayerNorm with bias, a non-gated tanh-GELU FFN with biases and a separate output. Teacher-forced,
    /// a short and a long prompt, both required exact.
    /// </summary>
    [Fact]
    public void Bloom_F16_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("bloom.golden.json", requireExact: true);

    /// <summary>
    /// Named entry for the MPT-7B Q8_0 receipt (QuantFactory/mpt-7b-GGUF, llama.cpp 36d818e16): ALiBi (max bias 8, from the GGUF), no RoPE,
    /// LayerNorm without a bias, no projection biases, a non-gated tanh-GELU FFN and a tied output. Teacher-forced, a short and a long prompt,
    /// both required exact. The checkpoint sets no attention.clamp_kqv (the QKV clamp is refused by the engine when a file sets it).
    /// </summary>
    [Fact]
    public void Mpt_Q8_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("mpt.golden.json", requireExact: true);

    /// <summary>
    /// Named entry for the pure Mamba-1 receipt (Felladrin/gguf-mamba-130m-hf F16, llama.cpp 36d818e16): every block is a Mamba-1 mixer with no
    /// attention and no FFN; the dt, B and C norms are absent (optional in the reference). Teacher-forced, a short and a long prompt, both exact.
    /// </summary>
    [Fact]
    public void Mamba_F16_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("mamba.golden.json", requireExact: true);

    /// <summary>
    /// Named entry for OpenELM-270M (mradermacher/OpenELM-270M-GGUF at a7c55ba8, Q8_0; llama.cpp 36d818e16): layerwise scaling (query heads 12/16/20,
    /// KV heads 3/4/5 and FFN width 768 to 5120, all per layer), NeoX RoPE, QK RMSNorm, tied output. Teacher-forced, a short and a long prompt, both exact.
    /// </summary>
    [Fact]
    public void OpenElm_Q8_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("openelm.golden.json", requireExact: true);

    /// <summary>
    /// Named entry for the Seed-OSS-36B-Instruct receipt (IQ4_XS, unsloth/Seed-OSS-36B-Instruct-GGUF, llama.cpp 36d818e16): biased QKV, NEOX RoPE,
    /// 80 query heads of 128 (query width 10240 against embedding 5120), the post-attention norm used as the FFN pre-norm, and an untied output head.
    /// Teacher-forced over a short and a longer prompt. NearTie is accepted, as for falcon-h1: 39 of 40 positions match exactly, and the one
    /// flip (long prompt, position 1) is where the reference's own top-two margin is 0.005 (docs/reference/numerics-investigation-method.md,
    /// "one receipt is not a policy"). The checkpoint is 19.5 GB: run this one method alone with
    /// <c>-method</c> and <c>STINGRAY_RUN_HEAVY_TESTS=1</c>. The verdict (admit-arch) is recorded in docs/2-coverage/2026-11-30-seed-oss-port-plan.md.
    /// </summary>
    [Fact]
    public void SeedOss_IQ4XS_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("seed_oss.golden.json", requireExact: false);

    /// <summary>
    /// Named entry for Inkling 2 Mini (Q4_K_M, 17.5 GB) against llama.cpp 36d818e16 with a 32-bit cache: 16 of 16 and 47 of 48 teacher-forced positions,
    /// the miss being a near tie. Runs on <c>Inkling2ForwardPass</c>, the class the command line and the server use.
    /// </summary>
    [Fact]
    public void Inkling2Mini_Q4KM_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("inkling2_loop.golden.json");

    /// <summary>
    /// Named entry for flint: a 6-block, 32-expert F16 slice (2.5 GB, made for this check; the golden's notes say how) against llama.cpp 36d818e16 with a
    /// 32-bit cache, 16 and 48 teacher-forced positions, all matching. The whole model is too sensitive to rounding for a word-by-word
    /// recording (llama.cpp misses 5 of 48 positions of its own): there the evidence is perplexity, see docs/STATUS.md.
    /// </summary>
    [Fact]
    public void Flint_F16Slice_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("flint.golden.json", requireExact: true);

    /// <summary>
    /// Named entry for SmallThinker 4B-A0.6B (Q8_0, 4.5 GB) against llama-server 10306: experts gated by ReLU, and a router that reads the rows at the
    /// start of the layer. Teacher-forced, a short and a long prompt.
    /// </summary>
    [Fact]
    public void SmallThinker_Q8_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("smallthinker.golden.json");

    /// <summary>
    /// Named entry for Ling-3.0-tiny (bailingmoe3, Q8_0, 8.4 GB) against llama-server at 3a4d304: Kimi Delta Attention layers, latent attention
    /// with a gate for each head, and experts chosen by group. Teacher-forced, two short prompts and a longer one.
    /// </summary>
    [Fact]
    public void Ling3_Q8_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("bailingmoe3.golden.json");

    /// <summary>
    /// Named entry for Spark-X2.6 4B (spark2_5, Q4_K_M, 3.5 GB) against llama-server at 3a4d304: a gate for each head, and two widths of rotary
    /// embedding. Teacher-forced, two short prompts and a longer one, all 80 tokens exact.
    /// </summary>
    [Fact]
    public void SparkX_Q4KM_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("spark2_5.golden.json");

    /// <summary>
    /// Named entry for Refact 1.6B (refact, Q8_0, 1.7 GB) against llama-server at 3a4d304: positions as a bias on the scores, one key and value
    /// head. Teacher-forced, 79 of 80 tokens, the miss a near tie of 0.002.
    /// </summary>
    [Fact]
    public void Refact_Q8_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("refact.golden.json");

    /// <summary>
    /// Named entry for Ring-mini 2.0 (bailingmoe2, Q8_0, 17.3 GB) against llama-server at 3a4d304: experts chosen in groups, a shared expert.
    /// Teacher-forced, 78 of 80 tokens, the two misses near ties of 0.017 and 0.027.
    /// </summary>
    [Fact]
    public void RingMini2_Q8_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("bailingmoe2.golden.json");

    /// <summary>
    /// Named entry for MiniCPM3 4B (minicpm3, F16, 8.2 GB) against llama-server at 3a4d304: latent attention, scales on embeddings, residuals and
    /// logits. Teacher-forced, all 96 tokens exact.
    /// </summary>
    [Fact]
    public void MiniCpm3_F16_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("minicpm3.golden.json");

    /// <summary>
    /// Named entry for the GLM-4.5-Air receipt (glm4moe, Q2_K, 45.3 GB, llama-server 10306 (6b5c2efb4)): the recorded golden has
    /// 54 teacher-forced positions, all matching llama-server. The checkpoint does not fit in RAM, so it is mapped and paged;
    /// run this one method alone with <c>-method</c> and <c>STINGRAY_RUN_HEAVY_TESTS=1</c>, with free RAM checked first.
    /// This is the A13 run in docs/00-current-work.md (the data-driven rows above run every file, so a full class run is never this one).
    /// </summary>
    [Fact]
    public void Glm4Moe_Q2K_GoldenMatchesTheRecordedReference() => Golden_MatchesTheRecordedReference("glm4moe.golden.json", requireExact: true);

    /// <summary>
    /// Our tokenizer against the oracle the golden's prompt ids came from (<c>llama-tokenize</c>), kept separate from the forward-pass receipt so a
    /// tokenizer bug and a forward-pass bug cannot hide behind each other. The legacy parity classes asserted this inline; this keeps that coverage.
    /// </summary>
    [Theory]
    [MemberData(nameof(GoldenFiles))]
    public void Golden_TokenizerAgreesWithTheOracle(string goldenFile)
    {
        var dir = GoldensDir();
        Assert.SkipWhen(dir is null || goldenFile.StartsWith('(') || !File.Exists(Path.Combine(dir, goldenFile)), "no golden to run");

        var golden = GoldenFile.Load(Path.Combine(dir!, goldenFile));
        var cases = golden.Cases.Where(c => c.PromptText is not null && c.TokenizerOracle == "llama-tokenize").ToList();
        Assert.SkipWhen(cases.Count == 0, "no case in this golden has oracle-tokenized prompt text");

        var path = ModelLocator.FindDeep(golden.Model.FileName);
        Assert.SkipWhen(path is null, ModelLocator.DescribeMiss([golden.Model.FileName], ModelLocator.Roots()));

        using var modelHandle = SharedModelCacheFixture.Instance.Acquire(path!);
        var tokenizer = OpenTail.Stingray.Core.GgufTokenizer.FromGgufModel(modelHandle.Model);
        foreach (var c in cases)
        {
            var ours = tokenizer.Encode(c.PromptText!).ToList();
            // llama-tokenize (like llama-server on text) adds BOS when the model's metadata asks for it.
            if (tokenizer.AddBosToken && tokenizer.BosTokenId >= 0 && (ours.Count == 0 || ours[0] != tokenizer.BosTokenId))
                ours.Insert(0, tokenizer.BosTokenId);
            Assert.True(ours.SequenceEqual(c.PromptTokens),
                $"case '{c.Name}': our tokenizer gives [{string.Join(",", ours)}] but llama-tokenize gave [{string.Join(",", c.PromptTokens)}] for \"{c.PromptText}\"");
        }
    }
}
