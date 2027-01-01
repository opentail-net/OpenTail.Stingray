using OpenTail.Stingray.Audio;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class SpeakerNamesTests
{
    private static TimeSpan At(double seconds) => TimeSpan.FromSeconds(seconds);

    private static SpeechSegment Said(double from, double to) => new() { Start = At(from), End = At(to), Text = "words" };

    [Fact]
    public void ASegmentIsOfWhoeverSpeaksLongestInIt()
    {
        SpeakerTurn[] turns = [new(0, At(0), At(4)), new(1, At(3), At(5)), new(0, At(5.5), At(6)), new(1, At(5.2), At(5.5)), new(1, At(5.7), At(6.1)), new(7, At(20), At(21))];
        // 3 to 6.1 s: A has 1 + 0.5 s, B 2 + 0.3 + 0.4 s in three pieces.
        Assert.Equal(["A", "B", null, "H"], SpeakerNames.Name([Said(0, 3.5), Said(3, 6.1), Said(8, 9), Said(19, 30)], turns).Select(said => said.Speaker));
    }

    [Fact]
    public void AWordAtTheEdgeOfATurn_IsOfTheNearestSpeaker_WithinHalfASecond()
    {
        SpeakerTurn[] turns = [new(0, At(0), At(1)), new(1, At(1.6), At(3))];
        Assert.Equal(["A", "B", "B", null], SpeakerNames.Name([Said(1.1, 1.2), Said(1.4, 1.5), Said(3.4, 3.6), Said(3.6, 4)], turns).Select(said => said.Speaker));
    }

    [Fact]
    public void Join_MakesOneSegmentOfWhatOnePersonSaysWithoutABreak()
    {
        SpeechSegment[] words = [Said(0, 1) with { Speaker = "A", Text = " Good" }, Said(1, 2) with { Id = 1, Speaker = "A", Text = " morning." }, Said(2, 3) with { Id = 2, Speaker = "B", Text = "Hm." }, Said(4, 5) with { Id = 3, Speaker = "A", Text = "Well?" }];
        Assert.Equal([(0, "A", "Good morning.", At(0), At(2)), (1, "B", "Hm.", At(2), At(3)), (2, "A", "Well?", At(4), At(5))],
            SpeakerNames.Join(words).Select(said => (said.Id, said.Speaker, said.Text, said.Start, said.End)));
    }

    [Fact]
    public void WithNobodyHeard_NobodyIsNamed_AndNothingElseChanges()
    {
        var segment = Said(1, 2);
        Assert.Equal([segment], SpeakerNames.Name([segment], []));
    }
}
