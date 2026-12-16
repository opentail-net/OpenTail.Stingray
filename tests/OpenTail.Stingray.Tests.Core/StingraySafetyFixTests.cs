using System.Runtime.CompilerServices;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Executors;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>Regression tests for the 2026-12-16 Qwen4 review safety fixes.</summary>
public sealed class StingraySafetyFixTests
{
    private static Qwen4ExpHyperparams SmallHp(int contextLength = 1_048_576) => new()
    {
        EmbedDim = 128, NumHeads = 4, NumHeadsKv = 2, HeadDim = 32,
        NumLayer = 1, ContextLength = contextLength, VocabSize = 100,
    };

    [Fact]
    public void Qwen4Exp_ContextCap_ClampsMaxSeqLen()
    {
        using var capped = new Qwen4ExpForwardPass(null!, SmallHp(), null!, maxContextLength: 8192);
        Assert.Equal(8192, capped.MaxSeqLen);
        using var native = new Qwen4ExpForwardPass(null!, SmallHp(4096), null!, maxContextLength: 8192);
        Assert.Equal(4096, native.MaxSeqLen);
        using var uncapped = new Qwen4ExpForwardPass(null!, SmallHp(4096), null!);
        Assert.Equal(4096, uncapped.MaxSeqLen);
    }

    [Fact]
    public void Qwen4Exp_MtpHistoryCap_DefaultBoundedAndExplicit()
    {
        using var def = new Qwen4ExpForwardPass(null!, SmallHp(), null!, maxContextLength: 8192);
        Assert.Equal(8192, def.MtpHistoryMaxTokens);
        using var small = new Qwen4ExpForwardPass(null!, SmallHp(), null!, maxContextLength: 8192, mtpHistoryMaxTokens: 16);
        Assert.Equal(16, small.MtpHistoryMaxTokens);
        Assert.Equal(0, small.MtpHistoryCount);
        Assert.Equal(0, small.MtpHistoryBytes);
    }

    [Fact]
    public void Qwen4Exp_RopeScaling_RefusedLoudly()
    {
        var metadata = new Dictionary<string, object>
        {
            ["qwen4exp.rope.scaling.type"] = "yarn",
            ["qwen4exp.rope.scaling.factor"] = 4f,
        };
        var ex = Assert.Throws<InvalidOperationException>(
            () => Qwen4ExpHyperparams.FromMetadata(metadata, totalLayers: 40));
        Assert.Contains("rope.scaling", ex.Message);
    }

    [Fact]
    public void Qwen4Exp_DifferingCompressRatios_RefusedLoudly()
    {
        var metadata = new Dictionary<string, object>
        {
            ["qwen4exp.attention.compress_ratios"] = new[] { 0, 0, 0, 4, 0, 0, 0, 8 },
        };
        var ex = Assert.Throws<InvalidOperationException>(
            () => Qwen4ExpHyperparams.FromMetadata(metadata, totalLayers: 40));
        Assert.Contains("compress_ratios", ex.Message);
    }

    [Fact]
    public void InferenceParams_MapsStopSequencesChoicesAndThinking()
    {
        var sp = new InferenceParams
        {
            StopSequences = ["STOP"],
            AllowedChoices = ["YES", "NO"],
            EnableThinking = false,
        }.ToSamplingParams();
        Assert.Equal(["STOP"], sp.StopSequences);
        Assert.Equal(["YES", "NO"], sp.AllowedChoices);
        Assert.True(sp.ThinkingDisabled);
    }

    [Fact]
    public async Task StopSequenceFilter_CutsAtMatchSplitAcrossChunks()
    {
        static async IAsyncEnumerable<GenerateChunk> Source([EnumeratorCancellation] CancellationToken ct)
        {
            yield return new GenerateChunk(GenerateChunkKind.Text, "hello ST");
            yield return new GenerateChunk(GenerateChunkKind.Text, "OP trailing");
            yield return new GenerateChunk(GenerateChunkKind.Text, "never");
            await Task.CompletedTask;
        }

        var texts = new List<string>();
        await foreach (var chunk in StopSequenceFilter.Apply(["STOP"], Source, default))
            if (chunk.Kind == GenerateChunkKind.Text) texts.Add(chunk.Text);
        Assert.Equal("hello ", string.Concat(texts));
    }

    [Fact]
    public void StopSequenceFilter_EmptyStopRefused()
    {
        Assert.Throws<ArgumentException>(() =>
            StopSequenceFilter.Apply([""], _ => Empty(), default));

        static async IAsyncEnumerable<GenerateChunk> Empty()
        {
            await Task.CompletedTask;
            yield break;
        }
    }
}
