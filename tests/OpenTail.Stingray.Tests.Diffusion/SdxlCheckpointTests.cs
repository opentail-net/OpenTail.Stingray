using System.Buffers.Binary;
using System.Text;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class SdxlCheckpointTests
{
    [Theory]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", true)]
    [InlineData("DreamShaperXL_Lightning.safetensors", true)]
    [InlineData("RealVisXL_V5.0_Lightning_fp16.safetensors", true)]
    [InlineData("ponyDiffusionV6XL_v6StartWithThisOne.safetensors", true)]
    [InlineData("Juggernaut-XL_v9.safetensors", true)]
    [InlineData("dreamshaper_8.safetensors", false)]            // Stable Diffusion 1.5
    [InlineData("v1-5-pruned-emaonly.safetensors", false)]
    [InlineData("z_image_turbo-Q4_0.gguf", false)]
    public void IsNamedSdxl(string file, bool expected) => Assert.Equal(expected, SdxlCheckpoint.IsNamedSdxl("F:/models/" + file));

    [Theory]
    [InlineData("conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight", true)]
    [InlineData("cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.k_proj.weight", false)]
    public void IsSdxl_LooksIntoAFileWhoseNameDoesNotSay(string tensor, bool expected)
    {
        string path = Path.Combine(Path.GetTempPath(), $"photo-model-{Guid.NewGuid():N}.safetensors");
        try
        {
            byte[] header = Encoding.UTF8.GetBytes("{\"" + tensor + "\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}");
            var file = new byte[8 + header.Length + 4];
            BinaryPrimitives.WriteInt64LittleEndian(file, header.Length);
            header.CopyTo(file, 8);
            File.WriteAllBytes(path, file);
            Assert.Equal(expected, SdxlCheckpoint.IsSdxl(path));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void IsSdxl_IsFalseForADamagedOrMissingFile()
    {
        string path = Path.Combine(Path.GetTempPath(), $"photo-model-{Guid.NewGuid():N}.safetensors");
        Assert.False(SdxlCheckpoint.IsSdxl(path));
        try
        {
            File.WriteAllBytes(path, [2, 0, 0, 0, 0, 0, 0, 0, (byte)'n', (byte)'o', 1, 2, 3]);
            Assert.False(SdxlCheckpoint.IsSdxl(path));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void NoobAi11_UsesItsPublishedLeadingSchedule()
    {
        var defaults = SdxlCheckpoint.DefaultsFor("NoobAI-XL-v1.1.safetensors");
        Assert.True(SdxlCheckpoint.IsNamedSdxl("NoobAI-XL-v1.1.safetensors"));
        Assert.Equal(25, defaults.Steps);
        Assert.Equal(5.5f, defaults.Guidance);
        Assert.Equal(DiffusionSchedulerType.EulerAncestral, defaults.Sampler);
        Assert.Equal(TimestepSpacing.Leading, defaults.Spacing);
        var scheduler = new EulerDiscreteScheduler(defaults.Steps, defaults.Sampler, timestepSpacing: defaults.Spacing, stepsOffset: defaults.StepsOffset);
        Assert.Equal(961f, scheduler.Timesteps[0]);
        Assert.Equal(1f, scheduler.Timesteps[^1]);
        Assert.Equal(0f, scheduler.Sigmas[^1]);
    }

    [Fact]
    public void Defaults_FewStepsForTheDistilledOnes()
    {
        Assert.Equal(new SdxlDefaults(4, 0f, DiffusionSchedulerType.EulerAncestral, TimestepSpacing.Trailing), SdxlCheckpoint.DefaultsFor("sd_xl_turbo_1.0_fp16.safetensors"));
        Assert.Equal(new SdxlDefaults(20, 5f, DiffusionSchedulerType.Euler, TimestepSpacing.Linspace), SdxlCheckpoint.DefaultsFor("sd_xl_base_1.0.safetensors"));
        foreach (string file in new[] { "DreamShaperXL_Lightning.safetensors", "Juggernaut_RunDiffusionPhoto2_Lightning_4Steps.safetensors", "RealVisXL_V5.0_Lightning_fp16.safetensors" })
        {
            var defaults = SdxlCheckpoint.DefaultsFor(file);
            Assert.Equal(new SdxlDefaults(5, 2f, DiffusionSchedulerType.EulerAncestral, TimestepSpacing.Trailing, SecondPassStrength: 0.2f), defaults);
            // The pipelines' own sum: one of the five steps is left for the second pass.
            Assert.Equal(1, defaults.Steps - (int)(defaults.Steps * (1f - defaults.SecondPassStrength)));
        }
    }
}
