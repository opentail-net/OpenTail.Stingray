using OpenTail.Stingray.Diffusion;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>The count of a finished picture against its prompt.</summary>
public sealed class PictureCheckTests
{
    [Theory]
    [InlineData("bottles=3, lemons=2", "bottles:3 lemons:2")]
    [InlineData("Green glass bottles = 3,\nlemons=12.", "Green glass bottles:3 lemons:12")]
    [InlineData("cups=3, Cups=4", "cups:3")]
    [InlineData("a=1, b=99999999999999", "a:1")]
    [InlineData("There are none.", "")]
    public void ReadsThePairsOfAnAnswer(string answer, string expected) =>
        Assert.Equal(expected, string.Join(' ', PictureCheck.ReadCounts(answer).Select(c => $"{c.Thing}:{c.Count}")));

    [Theory]
    [InlineData("lighthouse=1, storm=1, oil painting=1", false)]
    [InlineData("cats=2, dog=1", true)]
    [InlineData("", false)]
    public void HasSomethingToCount_OnlyWhereMoreThanOneIsAskedFor(string asked, bool expected) =>
        Assert.Equal(expected, PictureCheck.NamesNumbers(PictureCheck.ReadCounts(asked)));

    [Fact]
    public void ComparesByName_AndDoesNotTakeSilenceForAgreement()
    {
        var counts = PictureCheck.Compare([("bottles", 3), ("lemons", 2), ("cats", 1)], [("Lemons", 2), ("bottles", 2)]);
        Assert.Equal([new("bottles", 3, 2), new("lemons", 2, 2), new("cats", 1, null)], counts);
        Assert.Equal([false, true, false], counts.Select(c => c.Right));
    }

    [Fact]
    public void FindsTheReaderAndItsEye()
    {
        string root = Directory.CreateTempSubdirectory("picture-check").FullName;
        try
        {
            string File_(string folder, string name)
            {
                string path = Path.Combine(Directory.CreateDirectory(Path.Combine(root, folder)).FullName, name);
                File.WriteAllBytes(path, []);
                return path;
            }
            string model = File_("mage-flow", "mage_flow_turbo_bf16.safetensors");
            Assert.Equal((null, null), PictureCheck.FindReader(model));

            string reader = File_("krea-2-turbo", "Qwen3-VL-4B-Instruct-Q4_K_M.gguf");
            Assert.Equal((reader, null), PictureCheck.FindReader(model));

            string eye = File_("krea-2-turbo", "mmproj-Qwen3VL-4B-Instruct-F16.gguf");
            Assert.Equal((reader, eye), PictureCheck.FindReader(model));

            // A prompt reader without an eye of its own (FLUX.2 Klein's Qwen3 4B) is not asked to look.
            Assert.Equal((reader, eye), PictureCheck.FindReader(model, File_("klein", "Qwen3-4B-Q4_K_M.gguf")));
            string other = File_("eight", "Qwen3VL-8B-Instruct-Q8_0.gguf");
            Assert.Equal((other, "my-eye.gguf"), PictureCheck.FindReader(model, other, "my-eye.gguf"));
        }
        finally { Directory.Delete(root, recursive: true); }
    }
}
