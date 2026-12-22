using OpenTail.Stingray.Diffusion.TextEncoders;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>SDXL's pooled projection is stored as the transpose of the diffusers matrix, except in some fine-tunes. Both must end up the same.</summary>
public sealed class OpenClipProjectionTests
{
    private const int Dim = 1280;

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void KnownProjection_IsRecognisedInEitherLayout_WhateverTheName(bool transposedByName)
    {
        float[] linear = new float[Dim * Dim], stored = new float[Dim * Dim];
        foreach (var (i, j, ij, ji) in OpenClipGEncoder.s_projectionPairs)
        {
            linear[i * Dim + j] = stored[j * Dim + i] = ij;
            linear[j * Dim + i] = stored[i * Dim + j] = ji;
        }

        Assert.Equal(linear, OpenClipGEncoder.ToLinearLayout(stored, Dim, transposedByName));
        Assert.Equal(linear, OpenClipGEncoder.ToLinearLayout(linear, Dim, transposedByName));
    }

    [Fact]
    public void UnknownProjection_FollowsTheName()
    {
        float[] w = [1, 2, 3, 4];
        Assert.Equal([1f, 3f, 2f, 4f], OpenClipGEncoder.ToLinearLayout(w, 2, transposedByName: true));
        Assert.Equal(w, OpenClipGEncoder.ToLinearLayout(w, 2, transposedByName: false));
    }
}

/// <summary>The real SDXL files against SD 3.5's copy of the same frozen text encoder.</summary>
public sealed class OpenClipProjectionRealWeightsTests : HeavyTestBase
{
    [Theory]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 1e-6)]
    [InlineData("RealVisXL_V5.0_fp16.safetensors", 2e-3)]
    public void SdxlProjection_EqualsSd35s(string file, double tolerance)
    {
        string? sdxl = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(file);
        string? sd35 = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(Path.Combine("text_encoder_2", "model.fp16.safetensors"));
        if (sdxl is null || sd35 is null) Assert.Skip($"{file} or SD 3.5's text_encoder_2 not found.");

        using var a = SafetensorsLoader.Open(sdxl);
        using var b = SafetensorsLoader.Open(sd35);
        var ours = OpenClipGEncoder.ToLinearLayout(a.ReadF32("conditioner.embedders.1.model.text_projection"), Dim, transposedByName: true);
        var reference = b.ReadF32("text_projection.weight");

        double difference = 0;
        for (int i = 0; i < ours.Length; i++) difference += Math.Abs(ours[i] - reference[i]);
        Assert.True(difference / ours.Length <= tolerance, $"mean difference {difference / ours.Length:E2}");
    }

    private const int Dim = 1280;
}
