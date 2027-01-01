using OpenTail.Stingray.Audio.Kyutai;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>The kyutai speech engine's voice lookup and its ring cache; no checkpoint needed.</summary>
public sealed class KyutaiEngineTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "kyutai-voices-" + Guid.NewGuid().ToString("N"));

    public KyutaiEngineTests()
    {
        foreach (string name in new[] { "b/two.wav", "a/one.wav" })
        {
            string file = Path.Combine(_root, name + KyutaiTtsPipeline.VoiceSuffix);
            Directory.CreateDirectory(Path.GetDirectoryName(file)!);
            File.WriteAllBytes(file, []);
        }
        File.WriteAllBytes(Path.Combine(_root, "other-model.wav.abcd@1.safetensors"), []);
    }

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private string FileOf(string name) => Path.Combine(_root, name.Replace('/', Path.DirectorySeparatorChar) + KyutaiTtsPipeline.VoiceSuffix);

    [Theory]
    [InlineData(null, "a/one.wav")]
    [InlineData("", "a/one.wav")]
    [InlineData("af_heart", "a/one.wav")]
    [InlineData("b/two", "b/two.wav")]
    [InlineData("B/Two.wav", "b/two.wav")]
    public void ResolveVoice_FindsAnInstalledVoice_OrTheFirstByDefault(string? asked, string expected) =>
        Assert.Equal(FileOf(expected), KyutaiTtsPipeline.ResolveVoice(_root, asked));

    [Theory]
    [InlineData("nobody")]
    [InlineData("../a/one")]
    [InlineData("other-model")]
    public void ResolveVoice_RefusesANameThatIsNotInstalled_AndListsWhatIs(string asked)
    {
        var ex = Assert.Throws<ArgumentException>(() => KyutaiTtsPipeline.ResolveVoice(_root, asked));
        Assert.Contains("a/one.wav, b/two.wav", ex.Message);
    }

    [Fact]
    public void ResolveVoice_WithNoVoices_SaysWhereToPutOne()
    {
        string empty = Path.Combine(_root, "none");
        Assert.Contains(empty, Assert.Throws<FileNotFoundException>(() => KyutaiTtsPipeline.ResolveVoice(empty, null)).Message);
    }
}
