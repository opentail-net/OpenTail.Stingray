using OpenTail.Stingray.Audio.Kokoro;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>Kokoro models as their makers publish them, a PyTorch file with voices beside it: Kale TTS 1 Base.</summary>
public sealed class KokoroPyTorchTests(ITestOutputHelper output)
{
    /// <summary>
    /// Kale is Kokoro with its text part and its planner trained further, and its sound part left alone. So against Kokoro's own file every weight of the sound part must be
    /// the same but for Kokoro's rounding to 8 bits, and every other weight must still resemble its namesake, which a weight in the wrong place would not.
    /// </summary>
    [Fact]
    public void Kale_EveryWeightIsInItsPlace()
    {
        if (AudioTestPaths.FindModelFile("kale-tts-1-base.pth") is not { } kale || AudioTestPaths.FindModelFile("kokoro-82m-q8_0.gguf") is not { } kokoro)
        {
            Assert.Skip("kale-tts-1-base.pth or kokoro-82m-q8_0.gguf is not here.");
            return;
        }
        using var file = TorchCheckpointReader.Open(kale);
        using var original = GgufModel.Open(kokoro);
        double worstSound = 1, worstRest = 1;
        string worstSoundName = "", worstRestName = "";
        int compared = 0;
        foreach (var info in original.Tensors)
        {
            string name = KittenPipeline.PythonName(info.Name);
            name = name.Insert(name.IndexOf('.'), ".module");
            float[]? theirs = file.Contains(name + "_g") ? WeightNorm.Fold(file.ReadF32(name + "_g"), file.ReadF32(name + "_v")) : file.Contains(name) ? file.ReadF32(name) : null;
            if (theirs is null)
            {
                output.WriteLine($"not in the file: {info.Name} ({name})");
                continue;
            }
            var ours = new float[info.ElementCount];
            Dequantize.ToFloat32(original.GetTensorData(info), ours, info.DType, info.ElementCount);
            Assert.Equal(ours.Length, theirs.Length);
            double dot = 0, a = 0, b = 0;
            for (int i = 0; i < ours.Length; i++) (dot, a, b) = (dot + (double)ours[i] * theirs[i], a + (double)ours[i] * ours[i], b + (double)theirs[i] * theirs[i]);
            double alike = dot / Math.Sqrt(a * b);
            if (info.Name.StartsWith("dec.", StringComparison.Ordinal)) { if (alike < worstSound) (worstSound, worstSoundName) = (alike, info.Name); }
            else if (alike < worstRest) (worstRest, worstRestName) = (alike, info.Name);
            compared++;
        }
        output.WriteLine($"{compared} of {original.Tensors.Count} weights; sound part at least {worstSound:F6} alike ({worstSoundName}), the rest at least {worstRest:F4} ({worstRestName})");
        Assert.True(compared > 400);
        Assert.True(worstSound > 0.999, worstSoundName);
        Assert.True(worstRest > 0.9, worstRestName);
    }

    [Fact]
    public void Kale_SpeaksWithEachOfItsVoices()
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_RUN_HEAVY_TESTS") != "1" || AudioTestPaths.FindModelFile("kale-tts-1-base.pth") is not { } kale || !Directory.Exists(Path.Combine(Path.GetDirectoryName(kale)!, "voices")))
        {
            Assert.Skip("Heavy, or kale-tts-1-base.pth and its voices are not here.");
            return;
        }
        using var pipeline = KokoroPipeline.LoadPyTorch(kale);
        Assert.Equal(["amy", "darlene", "earl", "frankie", "jack", "kenzie", "magnus", "owen", "simone", "toby"], pipeline.Voices);
        float[] first = pipeline.Generate(new AudioGenerationRequest { Text = "Hello there, this is a test." }).Samples;
        Assert.Equal(first, pipeline.Generate(new AudioGenerationRequest { Text = "Hello there, this is a test.", Voice = "Kenzie" }).Samples);
        Assert.NotEqual(first, pipeline.Generate(new AudioGenerationRequest { Text = "Hello there, this is a test.", Voice = "magnus" }).Samples);
        Assert.InRange(first.Length / 24000.0, 1.2, 4);
        Assert.Throws<ArgumentException>(() => pipeline.Generate(new AudioGenerationRequest { Text = "Hello.", Voice = "nobody" }));
    }
}
