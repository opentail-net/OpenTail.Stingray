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

    // 2026-12-31: a full SDXL model drawn at 512 came out fried (NoobAI-XL 1.1, both backends); at 768 in one pass it was clean, and 768 then 1024 too.
    [Theory]
    [InlineData("NoobAI-XL-v1.1.safetensors", 512, 512, 768, 4f / 3f)]
    [InlineData("sd_xl_base_1.0.safetensors", 448, 448, 768, 896f / 768f)]
    [InlineData("sd_xl_base_1.0.safetensors", 768, 768, 768, 0f)]
    [InlineData("sd_xl_base_1.0.safetensors", 1024, 1024, 1024, 0f)]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 512, 512, 512, 2f)]
    public void DefaultPasses_FullModelsStartFrom768(string file, int width, int height, int draw, float factor)
    {
        var (w, h, pass) = SdxlCheckpoint.DefaultPasses(file, width, height);
        Assert.Equal((draw, draw), (w, h));
        if (factor == 0f) { Assert.Null(pass); return; }
        Assert.Equal(factor, pass!.Factor, 4);
        Assert.Equal(0.25f, pass.Strength);
    }

    // 2026-12-31: a full-model picture with its short side below 768 and no second pass is drawn once with the short side at 768 (512 x 768 and 640 x 640 came out fried).
    [Theory]
    [InlineData("NoobAI-XL-v1.1.safetensors", 512, 768, 768, 1152)]
    [InlineData("sd_xl_base_1.0.safetensors", 448, 640, 768, 1096)]
    [InlineData("sd_xl_base_1.0.safetensors", 768, 1152, 768, 1152)]
    [InlineData("NoobAI-XL-v1.1.safetensors", 640, 640, 768, 768)]
    [InlineData("sd_xl_base_1.0.safetensors", 1024, 512, 1024, 512)]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 512, 768, 512, 768)]
    public void DefaultPasses_SmallPicturesWithoutASecondPassAreDrawnOnceWithShortSideAt768(string file, int width, int height, int drawWidth, int drawHeight)
    {
        var (w, h, pass) = SdxlCheckpoint.DefaultPasses(file, width, height);
        Assert.Equal((drawWidth, drawHeight), (w, h));
        Assert.Null(pass);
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
