using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

public sealed class ModelLocatorTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "stingray-locator-" + Guid.NewGuid().ToString("N"));

    public ModelLocatorTests() => Directory.CreateDirectory(_root);

    public void Dispose() { try { Directory.Delete(_root, recursive: true); } catch { /* best effort */ } }

    private string Make(string relativeDir, string? file = null)
    {
        string dir = Path.Combine(_root, relativeDir);
        Directory.CreateDirectory(dir);
        if (file is not null) File.WriteAllText(Path.Combine(dir, file), "x");
        return dir;
    }

    [Fact]
    public void Find_ReturnsTheFirstNameThatExists_TryingNamesInOrder()
    {
        string a = Make("a", "second.gguf");
        string b = Make("b", "first.gguf");
        // "first.gguf" is wanted before "second.gguf", so the file in b wins even though a is listed first.
        Assert.Equal(Path.Combine(b, "first.gguf"), ModelLocator.Find([a, b], ["first.gguf", "second.gguf"]));
        Assert.Equal(Path.Combine(a, "second.gguf"), ModelLocator.Find([a, b], ["missing.gguf", "second.gguf"]));
    }

    [Fact]
    public void FindDeep_FindsAFileOneFolderDown_ButADirectHitInAnyRootWins()
    {
        string a = Make("a");
        string nested = Make(Path.Combine("a", "own-folder"), "model.gguf");
        string b = Make("b", "model.gguf");
        // Only nested: found one level down.
        Assert.Null(ModelLocator.Find([a], ["model.gguf"]));
        Assert.Equal(Path.Combine(nested, "model.gguf"), ModelLocator.FindDeep([a], ["model.gguf"]));
        // A direct hit in a later root beats the nested one in an earlier root.
        Assert.Equal(Path.Combine(b, "model.gguf"), ModelLocator.FindDeep([a, b], ["model.gguf"]));
        // Two levels down (a quant-name folder under a model folder) is also in scope.
        string deeper = Make(Path.Combine("c", "x", "y"), "deep.gguf");
        Assert.Equal(Path.Combine(deeper, "deep.gguf"), ModelLocator.FindDeep([Path.Combine(_root, "c")], ["deep.gguf"]));
        // Three levels down is still out of scope.
        string tooDeep = Make(Path.Combine("d", "x", "y", "z"), "toodeep.gguf");
        Assert.Null(ModelLocator.FindDeep([Path.Combine(_root, "d")], ["toodeep.gguf"]));
        Assert.True(File.Exists(Path.Combine(tooDeep, "toodeep.gguf")));
    }
    [Fact]
    public void FindAll_ReturnsEveryCopyInSearchOrder_OncePerPath()
    {
        string a = Make("a", "m.gguf");
        string b = Make("b", "m.gguf");
        string c = Make("c");
        Assert.Equal([Path.Combine(a, "m.gguf"), Path.Combine(b, "m.gguf")], ModelLocator.FindAll([a, b, c, a], ["m.gguf"]));
        Assert.Empty(ModelLocator.FindAll([c], ["m.gguf"]));
    }
    [Fact]
    public void Find_ReturnsNull_WhenNothingMatches_AndTheMissNamesWhatWasWantedAndWhereItLooked()
    {
        string a = Make("a");
        Assert.Null(ModelLocator.Find([a], ["nope.gguf"]));
        string text = ModelLocator.DescribeMiss(["nope.gguf", "alt.gguf"], [a]);
        Assert.Contains("nope.gguf", text);
        Assert.Contains("alt.gguf", text);
        Assert.Contains(a, text);
        Assert.Contains("STINGRAY_MODEL_DIRS", text);
    }

    [Fact]
    public void Roots_ListsOnlyExistingFolders_WithoutDuplicates_AndHonoursTheEnvironmentVariable()
    {
        string extra = Make("env-models");
        string missing = Path.Combine(_root, "does-not-exist");
        string? old = Environment.GetEnvironmentVariable("STINGRAY_MODEL_DIRS");
        try
        {
            Environment.SetEnvironmentVariable("STINGRAY_MODEL_DIRS", string.Join(Path.PathSeparator, extra, missing, extra));
            var roots = ModelLocator.Roots();
            Assert.Equal(extra, roots[0]);                                   // highest priority
            Assert.DoesNotContain(missing, roots);
            Assert.Equal(roots.Count, roots.Distinct(StringComparer.OrdinalIgnoreCase).Count());
            Assert.All(roots, r => Assert.True(Directory.Exists(r), r));
        }
        finally { Environment.SetEnvironmentVariable("STINGRAY_MODEL_DIRS", old); }
    }

    [Fact]
    public void Roots_FindsModelsAndModelsUnderModelsInAnAncestorOfTheStartDirectory()
    {
        string nested = Make(Path.Combine("repo", "models", "_models"), "ancestor.gguf");
        string start = Make(Path.Combine("repo", "tests", "bin", "Debug"));
        var roots = ModelLocator.Roots(start);
        Assert.Contains(nested, roots);
        Assert.Equal(Path.Combine(nested, "ancestor.gguf"), ModelLocator.Find(roots, ["ancestor.gguf"]));
    }

    [Fact]
    public void ConventionalFolders_FindsAQwenModelDirectly_InItsFolderInsideLlm()
    {
        string qwen = Make(Path.Combine("drive", "_models", "llm", "qwen"), "q.gguf");
        Assert.Equal(Path.Combine(qwen, "q.gguf"), ModelLocator.Find(ModelLocator.ConventionalFolders(Path.Combine(_root, "drive")), ["q.gguf"]));
    }

    [Theory]
    [InlineData("llm")]
    [InlineData("vision")]
    [InlineData("diffusion")]
    [InlineData("video")]
    [InlineData("embed")]
    [InlineData("tts")]
    [InlineData("stt")]
    [InlineData("audio")]
    [InlineData("other")]
    public void ConventionalFolders_SearchesEachGroupFolderAsARootOfItsOwn(string group)
    {
        // drive/_models/<group>/<package>/text_encoder/<file> is one level deeper than FindDeep looks from _models alone.
        string encoder = Make(Path.Combine("drive", "_models", group, "klein", "text_encoder"), "encoder.safetensors");
        string drive = Path.Combine(_root, "drive");
        Assert.Null(ModelLocator.FindDeep([Path.Combine(drive, "_models")], ["encoder.safetensors"]));

        var folders = ModelLocator.ConventionalFolders(drive).ToList();
        string expected = Path.Combine(encoder, "encoder.safetensors");
        Assert.Equal(expected, ModelLocator.FindDeep(folders, ["encoder.safetensors"]));
        Assert.Equal(expected, ModelLocator.Find(folders, [Path.Combine("klein", "text_encoder", "encoder.safetensors")]));
    }
}
