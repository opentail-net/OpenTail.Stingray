namespace OpenTail.Stingray.Tests.Audio;

/// <summary>A seed makes a voice repeatable: the same seed gives the same samples, another seed gives others.</summary>
public sealed class TtsSeedRealWeightsTests : HeavyTestBase
{
    [Theory]
    [InlineData("piper", "en_US-lessac-medium.onnx")]
    [InlineData("melo", "melotts-zh_en.onnx")]
    [InlineData("chatterbox", "chatterbox-turbo-t3-q4_k.gguf")]
    [InlineData("orpheus", "orpheus-3b-0.1-ft.Q4_K_M.gguf")]
    public void SameSeed_GivesTheSameSound_AndAnotherSeedDoesNot(string engine, string fileName)
    {
        var path = AudioTestPaths.FindModelFile(fileName);
        if (path is null) Assert.Skip($"{fileName} not found.");

        using ITextToSpeechPipeline voice = engine switch
        {
            "piper" => PiperPipeline.FromConfigFile(path + ".json"),
            "melo" => MeloPipeline.Load(path),
            "chatterbox" => ChatterboxPipeline.Load(path),
            _ => OrpheusPipeline.Load(path),
        };
        float[] Say(int seed) => voice.Generate(new AudioGenerationRequest { Text = "Good morning.", Voice = "", Seed = seed }).Samples;

        var first = Say(7);
        Assert.NotEmpty(first);
        Assert.Equal(first, Say(7));
        Assert.NotEqual(first, Say(8));
    }
}
