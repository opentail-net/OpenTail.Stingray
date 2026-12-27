using OpenTail.Stingray.Audio.VibeVoice;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>The voices of VibeVoice's speakers who bring no clip.</summary>
public sealed class VibeVoiceSpeakerTests
{
    private static string[] Names(string? voice, int speakers, int clips = 0) => [.. VibeVoiceSpeaker.Choose(voice, speakers, clips).Select(one => one?.Name ?? "-")];

    private static readonly string[] s_usual = [.. VibeVoiceSpeaker.All.Select(one => one.Name)];

    [Fact]
    public void FourPeople_HaveFourVoices_EachOfAFewSecondsOfSpeech()
    {
        Assert.InRange(s_usual.Distinct().Count(), VibeVoicePipeline.MaxSpeakers, s_usual.Length);
        Assert.All(VibeVoiceSpeaker.All, one =>
        {
            Assert.Equal(64, one.Latents.Length);
            Assert.InRange(one.Latents[0].Length, 20, 220); // 7.5 frames a second; the makers cut a clip at 30 s
            Assert.All(one.Latents, row => Assert.All(row, value => Assert.True(float.IsFinite(value))));
        });
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("af_heart")] // what the command line and the server send when nobody chose
    public void NobodyChose_TheUsualOrder(string? voice) => Assert.Equal(s_usual[..4], Names(voice, 4));

    [Fact]
    public void AChosenVoice_IsTheFirstSpeakers_AndNobodyElses()
    {
        string[] names = Names(s_usual[2].ToUpperInvariant(), 4);
        Assert.Equal(s_usual[2], names[0]);
        Assert.Equal(4, names.Distinct().Count());
    }

    [Fact]
    public void WhoBringsAClip_GetsNoBuiltInVoice()
    {
        Assert.Equal(["-", s_usual[0], s_usual[1]], Names(null, 3, 1));
        Assert.Equal(["-", "-"], Names(null, 2, 2));
        Assert.Equal(["-"], Names(null, 1, 3));
        Assert.Equal(["-", "-", "-"], Names("random", 3));
    }

    [Fact]
    public void AnUnknownVoice_IsRefused_WithTheNamesThatThereAre()
    {
        string message = Assert.Throws<ArgumentException>(() => Names("nobody", 1)).Message;
        Assert.All(s_usual, name => Assert.Contains(name, message));
    }

    [Fact]
    public void WhatIsWritten_IsRead()
    {
        var rng = new Random(1);
        VibeVoiceSpeaker[] speakers = [.. new[] { ("one", 3), ("another", 7) }.Select(s => new VibeVoiceSpeaker(s.Item1, [.. Enumerable.Range(0, 64).Select(_ => Enumerable.Range(0, s.Item2).Select(_ => rng.NextSingle() * 4 - 2).ToArray())]))];
        using var file = new MemoryStream();
        foreach (var one in speakers) one.Write(file);
        file.Position = 0;
        VibeVoiceSpeaker[] read = [.. VibeVoiceSpeaker.Read(file)];
        Assert.Equal(["one", "another"], read.Select(one => one.Name));
        foreach (var (was, now) in speakers.Zip(read))
            for (int c = 0; c < 64; c++) Assert.All(was.Latents[c].Zip(now.Latents[c]), pair => Assert.Equal(pair.First, pair.Second, 1e-3f));
    }
}
