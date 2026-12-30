using OpenTail.Stingray.Audio.Phonon;
using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class TtsMissingFilesTests
{
    [Fact]
    public void PhononRejectsMissingCheckpointBeforeLoadingNativeRuntime()
    {
        string missing = Path.Combine(Path.GetTempPath(), $"stingray-missing-phonon-{Guid.NewGuid():N}");
        var error = Assert.Throws<DirectoryNotFoundException>(() => PhononPipeline.Load(missing));
        Assert.Contains(missing, error.Message);
    }

    [Fact]
    public void QwenRejectsMissingTalkerWithTheRequestedPath()
    {
        string missing = Path.Combine(Path.GetTempPath(), $"stingray-missing-qwen-{Guid.NewGuid():N}.gguf");
        var error = Assert.Throws<FileNotFoundException>(() => QwenTtsPipeline.Load(missing));
        Assert.Equal(Path.GetFullPath(missing), error.FileName);
    }
}
