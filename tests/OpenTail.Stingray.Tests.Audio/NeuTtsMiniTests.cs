using OpenTail.Stingray.Audio.NeuTtsMini;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>NeuTTS Mini 1. The expected values are audio.cpp's (revision 4b3ff2cc, 2027-01-01) for the same text, voice and seed.</summary>
public sealed class NeuTtsMiniTests : HeavyTestBase
{
    [Fact]
    public void The_random_numbers_are_those_of_the_standard()
    {
        // C++ [rand.predef]: the 10000th number of a default-constructed mt19937_64, whose seed is 5489.
        var numbers = new Mersenne64(5489);
        for (int i = 1; i < 10000; i++) numbers.Next();
        Assert.Equal(9981545732273789042UL, numbers.Next());
    }

    [Fact]
    public void The_words_of_a_recording_are_found_where_the_network_looks()
    {
        // Two words of one and two pieces in six frames: silence, the first word, the second word twice each.
        float[] looks = [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
        int[] events = NeuTtsMiniPipeline.Places(looks, [0, 1, 1], count: 6, words: 2);
        Assert.Equal(6, events.Count(id => id == -1));
        // The first word begins at tick 4 * 1 + 6 = 10 (frame 2, tick 2) and ends where the second begins, at 4 * 3 + 6 = 18 (frame 4, tick 2).
        Assert.Equal([-1, -1, 2 + 2, 10 + 8, -1, -1, 6 + 2, 2 + 2], events[..8]);
    }

    [Fact]
    public void The_network_answers_as_the_reference_does_and_copies_a_voice()
    {
        string? file = AudioTestPaths.FindModelFile("neutts-mini-1-q8_0.gguf");
        if (file is null) Assert.Skip("neutts-mini-1-q8_0.gguf not found.");
        using var model = GgufModel.Open(file);
        using var pipeline = NeuTtsMiniPipeline.Load(file);
        var amelia = pipeline.SpeakerFor(new AudioGenerationRequest { Text = "" });
        const string Text = "The meeting starts at nine tomorrow morning. Please bring your notes.";
        var (ids, words) = new NeuTtsMiniText(model).Prompt("en", amelia.Text, Text);
        Assert.Equal(11, words);

        // What the network says after the text alone. The reference rounds the inputs of every product to 8 bits, so the two are close and not equal.
        float[] said = new NeuTtsMiniNetwork(new AudioCppPackedTensorSource(model)).Read([.. ids.Select(NeuTtsMiniNetwork.Input.Of), NeuTtsMiniNetwork.Input.Begin], [new()]);
        float[] expected = [-0.07f, 1.04f, 2.48f, 1.68f, 0.52f, 1.20f, 9.06f, 0.14f, 1.39f, -2.28f, 0.15f, 0.27f];
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], said[i], 0.1f);

        // With seed 42 the reference speaks for 3.9 seconds.
        float[] speech = pipeline.Say(Text, null, amelia, 42)!;
        Assert.InRange(speech.Length, 3.4 * 24000, 4.4 * 24000);

        // Its own speech as the recording of a voice: every word is found, and the copy says a new text.
        var copy = pipeline.Copy(speech, Text, "en");
        Assert.Equal(speech.Length / 1920 + (speech.Length % 1920 > 0 ? 1 : 0), copy.Events.Count(id => id == -1));
        Assert.Equal(11, copy.Events.Count(id => id is >= 2 and < 6));
        Assert.InRange(pipeline.Say("The train leaves at six.", null, copy, 42)!.Length, 24000, 3 * 24000);
        Assert.Contains("oscar", Assert.Throws<ArgumentException>(() => pipeline.SpeakerFor(new AudioGenerationRequest { Text = "", Voice = "nobody" })).Message);
    }
}
