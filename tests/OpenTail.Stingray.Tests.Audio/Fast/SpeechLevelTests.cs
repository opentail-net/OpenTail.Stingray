using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>How loud a voice leaves its pipeline, and how its last sound ends.</summary>
public sealed class SpeechLevelTests
{
    private const int Rate = 44100;

    /// <summary>A "voice" that speaks for 0.3 s and pauses for 0.2 s.</summary>
    private static float[] Voice(float loudness, double seconds = 3) =>
        [.. Enumerable.Range(0, (int)(seconds * Rate)).Select(i => i % (Rate / 2) < Rate * 3 / 10 ? loudness * MathF.Sqrt(2) * MathF.Sin(2 * MathF.PI * 220 * i / Rate) : 0f)];

    private static double Spoken(IEnumerable<float> sound)
    {
        float[] loud = [.. sound.Chunk(Rate / 10).Select(part => MathF.Sqrt(part.Average(x => x * x))).Where(level => level > 0.01f)];
        return loud.Average();
    }

    [Theory]
    [InlineData(0.35f)] // Fish Speech's narration: louder than any other voice from start to end
    [InlineData(0.2f)]
    public void ALoudVoice_IsTurnedDownToTheLimit_AllOfItAlike(float loudness)
    {
        float[] sound = Voice(loudness), before = [.. sound];
        LoudnessLimit.Apply(sound);
        Assert.InRange(Spoken(sound), LoudnessLimit.Loudest * 0.97, LoudnessLimit.Loudest * 1.03);
        float factor = sound[100] / before[100];
        Assert.All(sound.Zip(before), pair => Assert.Equal(pair.Second * factor, pair.First, 1e-5f));
    }

    [Theory]
    [InlineData(0.12f)]
    [InlineData(0.03f)]
    [InlineData(0f)]
    public void AnOrdinaryAQuietAndASilentOne_AreNotTouched(float loudness)
    {
        float[] whole = Voice(loudness), before = [.. whole], streamed = [.. whole];
        LoudnessLimit.Apply(whole);
        Assert.Equal(before, whole);
        var limit = new LoudnessLimit();
        for (int at = 0; at < streamed.Length; at += 2048) limit.Next(streamed.AsSpan(at, Math.Min(2048, streamed.Length - at)));
        Assert.Equal(before, streamed);
    }

    [Fact]
    public void AStreamedVoice_IsAsLoudAsAWholeOne_FromItsFirstPart_WithoutSteps()
    {
        const int silence = 5000;
        float[] sound = [.. new float[silence], .. Voice(0.35f)], before = [.. sound];
        var limit = new LoudnessLimit();
        for (int at = 0; at < sound.Length; at += 2048) limit.Next(sound.AsSpan(at, Math.Min(2048, sound.Length - at)));
        Assert.InRange(Spoken(sound[silence..]), LoudnessLimit.Loudest * 0.95, LoudnessLimit.Loudest * 1.05);
        Assert.InRange(Spoken(sound[silence..15000]), LoudnessLimit.Loudest * 0.8, LoudnessLimit.Loudest * 1.1);
        float last = float.NaN;
        for (int i = 0; i < sound.Length; i++)
        {
            if (MathF.Abs(before[i]) < 0.1f) continue;
            float factor = sound[i] / before[i];
            if (!float.IsNaN(last)) Assert.Equal(last, factor, 0.01f);
            last = factor;
        }
    }

    [Fact]
    public void AModelThatIsLoudAsARule_DoesNotBeginLouderThanItGoesOn()
    {
        float[] Streamed(LoudnessLimit limit)
        {
            float[] sound = Voice(0.3f);
            for (int i = 0; i < 4096; i++) sound[i] *= 0.1f + 0.9f * i / 4096; // the first word swells
            for (int at = 0; at < sound.Length; at += 2048) limit.Next(sound.AsSpan(at, Math.Min(2048, sound.Length - at)));
            return sound;
        }
        const double twoDecibels = 1.26;
        float[] prepared = Streamed(new LoudnessLimit(expected: 0.25f, samples: Rate / 4)), unprepared = Streamed(new LoudnessLimit());
        Assert.InRange(Spoken(prepared[2048..8192]), LoudnessLimit.Loudest / twoDecibels, LoudnessLimit.Loudest * twoDecibels);
        Assert.InRange(Spoken(prepared), LoudnessLimit.Loudest * 0.9, LoudnessLimit.Loudest * 1.1);
        Assert.True(Spoken(unprepared[2048..8192]) > LoudnessLimit.Loudest * twoDecibels, "the case this is for");
    }

    [Fact]
    public void AClipThatEndsInTheMiddleOfASound_KeepsThatSound_AndIsFollowedByAShortSilence()
    {
        float[] sound = [.. Enumerable.Repeat(0.5f, Rate)];
        float[] ended = SpeechLevel.End(sound, Rate);
        Assert.Equal(sound.Length + Rate * 3 / 20, ended.Length);
        Assert.Equal(sound[..^(Rate / 200)], ended[..(sound.Length - Rate / 200)]);
        Assert.All(ended[(sound.Length - 1)..], x => Assert.Equal(0f, x, 1e-6f));
        Assert.Empty(SpeechLevel.End([], Rate));
        Assert.Equal(3 + Rate * 3 / 20, SpeechLevel.End([1f, 1f, 1f], Rate).Length);
    }

    /// <summary>Tenths of a second, s for speech and a space for silence.</summary>
    [Theory]
    [InlineData("ssssss", 0.6)] // stops on its last sound: all of it
    [InlineData("ssss ss", 0.7)]
    [InlineData("ssss               ", 0.6)] // a long silence: 0.2 s of it
    [InlineData("ssss          s", 0.6)] // the beginning of something else
    [InlineData("ssss          sss", 1.7)] // 0.3 s may be a word
    [InlineData("ssss    s", 0.9)] // after a short pause too
    [InlineData("ssss          s     ", 1.7)] // and so may be what is followed by silence
    [InlineData("          s", 0.3)] // nothing before it: a word after a long silence
    [InlineData(" ssss", 0.5)]
    [InlineData("         ssss ss      ", 1.1)] // a slow start: 0.2 s of it
    [InlineData("      ", 0.6)]
    [InlineData("", 0)]
    public void SilenceAroundTheWords_AndScrapsAfterThem_AreLeftOut(string tenths, double kept)
    {
        float[] sound = [.. tenths.SelectMany(c => Enumerable.Range(0, Rate / 10).Select(i => c == 's' ? 0.3f * MathF.Sin(2 * MathF.PI * 220 * i / Rate) : 1e-4f))];
        float[] finished = SpeechLevel.Trim(sound, Rate);
        int from = Math.Max(0, (tenths.IndexOf('s') - 2) * Rate / 10);
        Assert.Equal(kept == 0 ? 0 : kept + 0.15, finished.Length / (double)Rate, 0.03);
        int same = Math.Max(0, (int)(kept * Rate) - Rate / 20);
        Assert.Equal(sound[from..(from + same)], finished[..same]);
    }

    [Theory]
    [InlineData(0.2f, 0.85f)]
    [InlineData(0.9f, 0.9f)]
    [InlineData(0f, 0f)]
    public void OnlyAQuietClip_IsRaised(float peak, float after)
    {
        float[] sound = [0f, peak, -peak / 2];
        SpeechLevel.RaiseQuiet(sound);
        Assert.Equal(after, sound[1], 1e-6f);
        Assert.Equal(-after / 2, sound[2], 1e-6f);
    }
}
