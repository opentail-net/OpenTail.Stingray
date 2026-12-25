using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.AceMusicFlash;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>ACE-Music's texts, without its file: the prompt, the plan and its length, the score, and what the sound model is told.</summary>
public sealed class AceMusicTests
{
    private const string Plan = "<think>\nbpm: 92\ncaption: 'It''s a warm song'\nduration: 63\nkeyscale: G major\nlanguage: en, de\ntimesignature: 4/4 time signature\n</think>";

    [Fact]
    public void Entries_AreReadFromAFinishedPlan()
    {
        var entries = AceMusicWords.Entries(Plan)!;
        Assert.Equal("92", entries["bpm"]);
        Assert.Equal("It's a warm song", entries["caption"]);
        Assert.Equal("4/4 time signature", entries["timesignature"]);
        Assert.Null(AceMusicWords.Entries(Plan[..^3]));
        Assert.Null(AceMusicWords.Entries("<think>\n</think>"));
    }

    [Theory]
    [InlineData("caption: one\n  two\nbpm: 90", "one two")]
    [InlineData("caption: |-\n  one\n  two\nbpm: 90", "one two")]
    [InlineData("caption: \"say \\\"hi\\\"\"\nbpm: 90", "say \"hi\"")]
    [InlineData("caption: null\nbpm: 90", "")]
    [InlineData("caption: a piano: soft\nbpm: 90", "a piano: soft")]
    public void Entries_KeepTextsOverSeveralLinesAndInQuotes(string plan, string caption)
    {
        var entries = AceMusicWords.Entries($"<think>\n{plan}\n</think>")!;
        Assert.Equal(caption, entries["caption"]);
        Assert.Equal("90", entries["bpm"]);
    }

    /// <summary>The length that was asked for takes the place of the plan's own, and the model writes on after it.</summary>
    [Fact]
    public void UpToDuration_PutsTheWantedLengthInThePlan()
    {
        const string before = "<think>\nbpm: 92\ncaption: 'It''s a warm song'\n";
        Assert.Equal(before + "duration: 20\n", AceMusicWords.UpToDuration(Plan, 20));
        Assert.Null(AceMusicWords.UpToDuration(Plan, 63));
        Assert.Equal(before + "duration: 20.5\n", AceMusicWords.UpToDuration(Plan.Replace("duration: 63\n", ""), 20.5f));
    }

    [Fact]
    public void WholeBars_DropABarThatWasCutOff()
    {
        const string head = "X:1\nM:4/4\nK:G\n";
        Assert.Equal(head + "GABc|d2", AceMusicWords.WholeBars(head + "GABc|d2</abc>\nmore"));
        Assert.Equal(head + "GABc|\n", AceMusicWords.WholeBars(head + "GABc|d2"));
        Assert.Equal("", AceMusicWords.WholeBars(head + "GAB"));
        Assert.Equal("", AceMusicWords.WholeBars("X:1\nM:4/4"));
    }

    [Fact]
    public void Chat_WithoutWordsToSing_SaysSo()
    {
        Assert.Contains("# Lyric\n[Instrumental]\n", AceMusicWords.Chat("piano", "[intro]\n\n[outro]", withScore: true));
        Assert.Contains("# Lyric\n[Instrumental]\n", AceMusicWords.Chat("piano", "", withScore: false));
        Assert.Contains("use_abc: false", AceMusicWords.Chat("piano", "", withScore: false));
        Assert.Contains("# Lyric\n[verse]\nla la\n\n\n# Reference", AceMusicWords.Chat("piano", "[verse]\r\n  la la  \r\n", withScore: true));
    }

    [Fact]
    public void SoundModel_IsToldThePlan_OrWhatWasAskedFor()
    {
        var entries = AceMusicWords.Entries(Plan)!;
        string told = AceMusicWords.Description(entries, "folk", 20.2f);
        Assert.Contains("# Caption\nIt's a warm song\n", told);
        Assert.Contains("- timesignature: 4/4\n", told);
        Assert.Contains("- duration: 21 seconds\n", told);
        entries["caption"] = "N/A";
        entries.Remove("bpm");
        told = AceMusicWords.Description(entries, "folk", 20);
        Assert.Contains("# Caption\nfolk\n", told);
        Assert.Contains("- bpm: N/A\n", told);

        Assert.StartsWith("# Languages\nen\n", AceMusicWords.Lyrics(entries, "[verse]\nla la"));
        Assert.StartsWith("# Languages\nzxx\n", AceMusicWords.Lyrics(entries, "[intro]"));
    }

    [Fact]
    public void Levels_AreWholeThousandths_FromAllNoiseOn()
    {
        Assert.Equal([1f, 0.75f, 0.5f, 0.25f, 0f], AceMusicPipeline.Levels(4));
        Assert.Equal([1f, 0.934f, 0.867f], AceMusicPipeline.Levels(15)[..3]);
    }

    /// <summary>The widening layers as the chip gets them, and its two operations, against the way the file's own form is unpacked on the processor.</summary>
    [Theory]
    [InlineData(2)]   // 2 times in time and frequency
    [InlineData(5)]   // 4 times in frequency
    public void Widening_AsAPicture_IsTheSame(int index)
    {
        VulkanBackend device;
        try { device = new VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var _ = device;
        const int columns = 5, bins = 6;
        var block = AceMusicDecoder.Blocks[index];
        var (_, to, time, frequency) = block;
        int high = time > 1 ? 2 : 3, wide = frequency > 1 ? 2 : 3, places = columns * bins, together = time * frequency;
        string name = $"{AceMusicDecoder.Prefix}block.{index}.", weight = name + "upsample.weight";
        using var file = new MadeUpWeights((weight, to * together * to * high * wide, 0.1f), (name + "bias", to, 1f), ("x", to * places, 1f), ("shortcut", to * places, 1f), ("alpha", bins, 9f), ("beta", bins, 1f));
        float[] x = file.ReadF32("x"), shortcut = file.ReadF32("shortcut"), alpha = file.ReadF32("alpha"), beta = file.ReadF32("beta");

        using var arranged = new AceMusicDecoderOnDevice.WideningAsPicture(file);
        var picture = DiffusionOps.Conv2D(x, arranged.ReadF32(weight), arranged.ReadF32(name + "upsample.bias"), 1, to, columns, bins, to * together, 3, 3);
        using var there = device.Upload(picture, TensorShape.D1(picture.Length), exact: true);
        using var added = device.Upload(shortcut, TensorShape.D1(shortcut.Length), exact: true);
        using var wider = device.Allocate(TensorShape.D1(picture.Length));
        device.Widen(wider, there, added, to, columns, bins, time, frequency);
        device.Synchronize();
        var ours = new float[picture.Length];
        device.Download(wider, ours);
        var expected = AceMusicDecoder.Unfolded(DiffusionOps.Conv2D(x, file.ReadF32(weight), null, 1, to, columns, bins, to * together, high, wide, padding: 1), shortcut, file.ReadF32(name + "bias"), block, columns, bins);
        Assert.InRange(TorchGolden.Distance(ours, expected), 0, 1e-5);

        using var waves = device.Upload(alpha, TensorShape.D1(bins), exact: true);
        using var inverse = device.Upload(beta, TensorShape.D1(bins), exact: true);
        using var given = device.Upload(x, TensorShape.D1(x.Length), exact: true);
        device.SnakeInPlace(given, waves, inverse, to, columns, bins);
        device.Synchronize();
        var bent = new float[x.Length];
        device.Download(given, bent);
        for (int i = 0; i < x.Length; i++) Assert.Equal(x[i] + Math.Pow(Math.Sin(x[i] * alpha[i % bins]), 2) * beta[i % bins], bent[i], 1e-5);
    }
}
