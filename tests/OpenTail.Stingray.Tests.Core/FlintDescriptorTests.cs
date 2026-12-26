using System.Collections;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// The flint descriptor (step 8): admitted 2026-12-26, CPU only (the sink term exists only on the CPU attention paths), and the layer-pattern rule.
/// The no-RoPE list is the HF config's <c>no_rope_layer_indices</c> (RecursiveSI/flint config.json, revision main, 2026-11-28); the slice
/// test reads the same pattern from the GGUF and compares it with that list.
/// </summary>
public sealed class FlintDescriptorTests
{
    private static readonly int[] NoRopeLayers = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48];
    private const int NumLayers = 49;

    private static string SlicePath => Environment.GetEnvironmentVariable("STINGRAY_FLINT_SLICE")
        ?? @"H:\_models\llm\flint-slice-l6-e32\flint-slice-l6-e32.gguf";

    [Fact]
    public void Descriptor_IsAdmitted_CpuOnly_NeoxRope()
    {
        var d = FlintArchitecture.Descriptor;
        Assert.Equal("flint", d.Id);
        Assert.Equal(AdmissionStatus.Admitted, d.Status);
        Assert.Equal(SupportedBackends.Cpu, d.SupportedBackends);
        Assert.True(d.UsesNeoxRope);
        Assert.False(string.IsNullOrWhiteSpace(d.EvidenceDoc));
    }

    [Fact]
    public void SlidingLayers_FollowsTheGgufPattern_AndCyclesWhenShorter()
    {
        // Pattern: sliding (true) everywhere except the HF no-RoPE layers, which are the full-attention layers.
        var pattern = Enumerable.Range(0, NumLayers).Select(i => !NoRopeLayers.Contains(i)).ToArray();
        var swa = FlintArchitecture.SlidingLayers(pattern, NumLayers);
        Assert.Equal(pattern, swa);

        // A short array cycles: [true, false] over 4 layers is [true, false, true, false].
        Assert.Equal(new[] { true, false, true, false }, FlintArchitecture.SlidingLayers(new[] { true, false }, 4));
    }

    [Fact]
    public void SlidingLayers_WithoutAPattern_IsAllFullAttention()
    {
        Assert.Equal(new bool[NumLayers], FlintArchitecture.SlidingLayers(null, NumLayers));
    }

    [Fact]
    public void SlidingLayers_FullAttentionLayers_AreExactlyTheHfNoRopeList()
    {
        var pattern = Enumerable.Range(0, NumLayers).Select(i => !NoRopeLayers.Contains(i)).ToArray();
        var swa = FlintArchitecture.SlidingLayers(pattern, NumLayers);
        Assert.Equal(NoRopeLayers, Enumerable.Range(0, NumLayers).Where(i => !swa[i]).ToArray());
    }

    [Fact]
    public void SlicePattern_EqualsTheHfNoRopeList()
    {
        string path = SlicePath;
        Assert.SkipUnless(File.Exists(path), "flint slice GGUF not present; set STINGRAY_FLINT_SLICE to run this check");

        using var model = GgufModel.Open(path);
        Assert.True(model.Metadata.TryGetValue("flint.attention.sliding_window_pattern", out var raw));
        var ggufPattern = ((IEnumerable)raw!).Cast<object>().Select(x => Convert.ToBoolean(x)).ToArray();

        // The slice keeps blocks 0 to 5; the first six entries of the HF list are 0, 1, 5 (no RoPE) and layers 2 to 4 are sliding.
        var expectedFirstSix = Enumerable.Range(0, 6).Select(i => !NoRopeLayers.Contains(i)).ToArray();
        Assert.Equal(expectedFirstSix, ggufPattern.Take(6).ToArray());
        Assert.Equal(new[] { false, false, true, true, true, false }, ggufPattern.Take(6).ToArray());
    }

    private static long[] Dims(GgufModel model, string name) =>
        model.FindTensor(name) is { } t ? t.Dimensions : throw new InvalidDataException($"slice is missing {name}");

    [Fact]
    public void SliceShapes_MatchTheSlicedFlintLayout()
    {
        string path = SlicePath;
        Assert.SkipUnless(File.Exists(path), "flint slice GGUF not present; set STINGRAY_FLINT_SLICE to run this check");

        using var model = GgufModel.Open(path);
        Assert.Equal(6u, Convert.ToUInt32(model.Metadata["flint.block_count"]));
        Assert.Equal(32u, Convert.ToUInt32(model.Metadata["flint.expert_count"]));

        // Dimensions are ne order (ne0 first). Expert tensors carry the expert count last; 32 kept of 256.
        Assert.Equal(new long[] { 2048, 150144 }, Dims(model, "token_embd.weight"));
        Assert.Equal(new long[] { 2048, 150144 }, Dims(model, "output.weight"));
        Assert.Equal(new long[] { 32 }, Dims(model, "blk.0.attn_sinks.weight"));
        Assert.Equal(new long[] { 2048, 6144 }, Dims(model, "blk.0.ffn_gate.weight"));
        Assert.Equal(new long[] { 2048, 4096 }, Dims(model, "blk.2.attn_q.weight"));
        Assert.Equal(new long[] { 2048, 512, 32 }, Dims(model, "blk.2.ffn_gate_exps.weight"));
        Assert.Equal(new long[] { 512, 2048, 32 }, Dims(model, "blk.2.ffn_down_exps.weight"));
        Assert.Equal(new long[] { 2048, 32 }, Dims(model, "blk.2.ffn_gate_inp.weight"));
        Assert.Equal(new long[] { 2048, 1024 }, Dims(model, "blk.2.ffn_gate_shexp.weight"));
        Assert.NotNull(model.FindTensor("blk.5.attn_q.weight"));
        Assert.Null(model.FindTensor("blk.6.attn_q.weight"));
    }
}
