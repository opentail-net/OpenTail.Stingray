
namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class CosyVoiceRealWeightsTests : HeavyTestBase
{
    private const string ModelFileName = "cosyvoice2_0.5b.safetensors";

    private static string? FindModelPath(string fileName) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile(fileName);

    [Fact]
    public void CosyVoice_RealModelFile_SafetensorsValid()
    {
        string? modelPath = FindModelPath(ModelFileName);
        if (modelPath is null) Assert.Skip("modelPath not found (checkpoint or fixture missing).");

        using var st = SafetensorsLoader.Open(modelPath);
        Assert.NotNull(st);
        Assert.True(st.TensorCount > 0, "CosyVoice safetensors must contain tensors");
    }

    [Fact]
    public void CosyVoicePipeline_LoadRealSafetensors_RefusesUntilWired()
    {
        // Since 2026-12-18 the CosyVoice 2 safetensors path refuses to load: its LLM, flow and vocoder
        // are not built from the file, and Generate used to return a fixed-length placeholder waveform.
        // When those components are wired, replace this with a real synthesis check.
        string? modelPath = FindModelPath(ModelFileName);
        if (modelPath is null) Assert.Skip("modelPath not found (checkpoint or fixture missing).");

        var ex = Assert.Throws<NotSupportedException>(() => CosyVoicePipeline.Load(modelPath));
        Assert.Contains("not wired", ex.Message, StringComparison.Ordinal);
    }
}
