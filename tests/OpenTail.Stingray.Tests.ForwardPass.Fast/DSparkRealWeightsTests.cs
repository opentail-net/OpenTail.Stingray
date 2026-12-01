
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

public sealed class DSparkRealWeightsTests
{
    private const string DSparkDirName = "dspark_qwen3_4b_block7";

    // The checkpoint is a folder, so its config.json (which the test needs anyway) is the file the shared finder looks for.
    // ModelLocator covers the repo's models folders, every drive's _models and models folders, and STINGRAY_MODEL_DIRS.
    private static string? FindModelDir(string dirName)
    {
        string? config = ModelLocator.Find(Path.Combine(dirName, "config.json"));
        return config is null ? null : Path.GetDirectoryName(config);
    }

    [Fact]
    public void DSparkDraftModel_RealWeights_LoadsAndInitializesSuccessfully()
    {
        string? modelDir = FindModelDir(DSparkDirName);
        if (modelDir is null) Assert.Skip("modelDir not found (checkpoint or fixture missing).");

        string configPath = Path.Combine(modelDir, "config.json");
        string weightsPath = Path.Combine(modelDir, "model.safetensors");

        Assert.SkipUnless(File.Exists(configPath) && File.Exists(weightsPath), "DSpark config or weights not found");

        var cfg = DSparkConfig.FromJsonFile(configPath);
        Assert.NotNull(cfg);
        Assert.True(cfg.HiddenSize > 0);
        Assert.True(cfg.VocabSize > 0);

        using var st = SafetensorsLoader.Open(weightsPath);
        Assert.NotNull(st);
        Assert.True(st.TensorCount > 0, "DSpark weights safetensors must contain tensors");

        using var draft = new DSparkDraftModel(cfg, st, maxContextLength: 512);
        Assert.NotNull(draft);
        Assert.Equal(cfg.VocabSize, draft.VocabSize);
    }
}
