using OpenTail.Stingray.Audio.Kokoro;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Kitten TTS Mini 0.8. The expected values are those of KittenML's published ONNX file (2027-01-01, onnxruntime 1.25.1), its 8-bit operators replaced by floating-point ones with the same
/// weights. With the operators as published, 3 of the 78 lengths of sound differ, each by one.
/// </summary>
public sealed class KittenPipelineTests : HeavyTestBase
{
    private const string Text = "The meeting starts at nine tomorrow morning. Please bring your notes.";
    private const string Phonemes = "ðə mˈiːɾɪŋ stˈɑːɹts æt nˈaɪn təmˈɑːɹoʊ mˈɔːɹnɪŋ . plˈiːz bɹˈɪŋ jʊɹ nˈoʊts .";

    private static readonly int[] Ids =
    [
        0, 81, 83, 16, 55, 156, 51, 158, 125, 102, 112, 16, 61, 62, 156, 69, 158, 123, 62, 61, 16, 72, 62, 16, 56, 156, 43, 102, 56, 16, 62, 83, 55, 156, 69, 158, 123, 57, 135, 16, 55, 156, 76, 158,
        123, 56, 102, 112, 16, 4, 16, 58, 54, 156, 51, 158, 68, 16, 44, 123, 156, 102, 112, 16, 52, 135, 123, 16, 56, 156, 57, 135, 62, 61, 16, 4, 10, 0,
    ];

    private static readonly int[] Lengths =
    [
        20, 2, 2, 2, 2, 2, 1, 2, 3, 3, 2, 3, 2, 2, 2, 1, 2, 3, 3, 2, 3, 2, 3, 4, 3, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 2, 3, 2, 2, 2, 2, 2, 1, 2, 2, 3, 4, 13, 2, 1, 2, 2, 2, 4, 1, 4, 2, 3, 2, 1, 2, 2, 2, 2, 1, 2,
        2, 2, 2, 3, 2, 3, 5, 15, 2, 1, 1, 1,
    ];

    private static readonly float[] PitchEvery40 = [1.09f, 197.02f, 194.78f, 183.82f, 232.88f, 197.35f, 114.63f, 0.43f, 146.33f, 200.75f, 0.18f];

    [Fact]
    public void TextBecomesEspeaksPhonemes_AndTheirIds()
    {
        Assert.Equal(Ids, KittenPipeline.TokensOf(Phonemes));
        Assert.Equal(Phonemes.Replace("ɹoʊ", "ɹˌoʊ"), EspeakEnglish.Phonemes(Text)); // the dictionary stresses the end of "tomorrow" a little
        Assert.Equal("wˈʌtʃ jɔːɹ", EspeakEnglish.FromKokoro("wˈʌʧ jɔɹ"));
    }

    [Fact]
    public void LengthsPitchAndLoudness_AreThoseOfTheMakersNetwork()
    {
        string? file = AudioTestPaths.FindModelFile("kitten-tts-mini-0.8-orig.gguf");
        if (file is null) Assert.Skip("kitten-tts-mini-0.8-orig.gguf not found.");
        using var kitten = KittenPipeline.Load(file);
        Assert.Contains("Bella", Assert.Throws<ArgumentException>(() => kitten.Style("Nobody")).Message);
        float[] style = [.. kitten.Style("leo").AsSpan(Text.Length * 256, 256)];
        var w = kitten.Model.Weights!;
        int count = Ids.Length;

        float[] read = KokoroBertEncoder.ProjectToWorkingDim(w, KokoroBertEncoder.Forward(w, Ids), count);
        float[] encoded = KokoroProsodyPredictor.EncodeDuration(w, read, style[128..], count);
        int[] lengths = KokoroAlignment.ToPredDur(KokoroProsodyPredictor.PredictDurations(w, encoded, count), 1);
        Assert.Equal(Lengths, lengths);

        int[] frames = KokoroAlignment.BuildFrameToTokenMap(lengths);
        var byChannel = new float[encoded.Length];
        for (int t = 0; t < count; t++) for (int c = 0; c < 640; c++) byChannel[c * count + t] = encoded[t * 640 + c];
        var (pitch, _) = KokoroProsodyPredictor.F0Ntrain(w, KokoroAlignment.Expand(byChannel, 640, frames), frames.Length, style[128..]);
        for (int i = 0; i < PitchEvery40.Length; i++) Assert.Equal(PitchEvery40[i], pitch[40 * i], 0.02f);

        float[] sound = kitten.Model.Forward(Ids, style);
        Assert.Equal(129000, sound.Length);
        Assert.InRange(Math.Sqrt(sound.Average(value => (double)value * value)), 0.137, 0.146); // 0.1416 there, with other noise
    }
}
