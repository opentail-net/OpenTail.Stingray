using OpenTail.Stingray.Audio.Bark;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>Texts longer than Bark can say at once (about 15 seconds), with a stand-in for the model that is cut off after a number of characters.</summary>
public sealed class BarkLongTextTests
{
    private const int End = 10000; // the token that ends what the model has finished saying
    private const int Pause = BarkCodec.SampleRate / 4;

    private static (List<(string Text, BarkVoicePreset? Voice)> Said, List<float[]> Sound) Say(int longest, BarkVoicePreset? voice, params string[] pieces)
    {
        var said = new List<(string, BarkVoicePreset?)>();
        string thinking = "";
        var sound = BarkPipeline.SayPieces(pieces, voice,
            (text, _) => { thinking = text; return text.Length <= longest ? [text.Length, End] : [text.Length]; },
            (semantic, speaker) =>
            {
                said.Add((thinking, speaker));
                return (new float[thinking.Length], BarkVoicePreset.FromSpeech(semantic, [.. Enumerable.Range(0, 8).Select(_ => new[] { thinking.Length })]));
            }).ToList();
        return (said, sound);
    }

    [Fact]
    public void TheFirstSpeaker_SaysTheOtherPiecesToo_WithAQuarterOfASecondBetween()
    {
        var (said, sound) = Say(100, null, "One sentence.", "Another one here.", "The last.");

        Assert.Equal(["One sentence.", "Another one here.", "The last."], said.Select(s => s.Text));
        Assert.Null(said[0].Voice);
        Assert.Equal([13], said[1].Voice!.Semantic);     // what the first piece was, without the end token
        Assert.Equal(2, said[1].Voice!.Coarse.Length);
        Assert.Same(said[1].Voice, said[2].Voice);
        Assert.Equal([13, Pause + 17, Pause + 9], sound.Select(s => s.Length));
    }

    [Fact]
    public void AChosenVoice_SaysEveryPiece()
    {
        var voice = BarkVoicePreset.FromSpeech([5, End], [.. Enumerable.Range(0, 8).Select(_ => new[] { 1 })]);

        Assert.All(Say(100, voice, "One sentence.", "Another one here.").Said, s => Assert.Same(voice, s.Voice));
    }

    [Fact]
    public void APieceThatIsCutOff_IsSaidAgainInSmallerOnes_InOrder_WithNoWordLost()
    {
        const string text = "The boats come home at night, the nets are full, and everyone on the shore is singing.";

        var (said, _) = Say(40, null, text, "Then it is quiet.");

        Assert.Equal(text + " Then it is quiet.", string.Join(' ', said.Select(s => s.Text)));
        Assert.All(said, s => Assert.True(s.Text.Length <= 40, s.Text));
    }

    [Fact]
    public void AShortPieceThatNeverEnds_IsKept() =>
        Assert.Equal(["Hm, well then."], Say(0, null, "Hm, well then.").Said.Select(s => s.Text));

    [Theory]
    [InlineData(new[] { 1, 2, End }, true)]
    [InlineData(new[] { 1, 2, 3 }, false)]
    [InlineData(new int[0], false)]
    public void OnlyWhatTheModelEndedItself_IsWhole(int[] semantic, bool whole) => Assert.Equal(whole, BarkPipeline.IsWhole(semantic));
}
