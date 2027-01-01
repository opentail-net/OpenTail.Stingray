using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Chatterbox;
using OpenTail.Stingray.Audio.CosyVoice;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>The original Chatterbox with its real files (ResembleAI/chatterbox).</summary>
public sealed class ChatterboxMultilingualTests : HeavyTestBase
{
    private static string Folder()
    {
        string? file = AudioTestPaths.FindModelFile("chatterbox-multilingual/grapheme_mtl_merged_expanded_v1.json");
        if (file is null) Assert.Skip("chatterbox-multilingual not found (checkpoint missing).");
        return Path.GetDirectoryName(file)!;
    }

    /// <summary>
    /// Expected tokens: the maker's <c>punc_norm</c> and <c>MTLTokenizer</c> steps with the <c>tokenizers</c> library on the same file (2027-01-01), without the optional packages
    /// for Chinese words, Hebrew vowels and Russian stress.
    /// </summary>
    [Theory]
    [InlineData("en", "The meeting starts at nine tomorrow morning. Please bring your notes.", new[] { 708, 42, 2, 80, 18, 242, 2, 63, 59, 192, 2, 48, 2, 27, 203, 2, 51, 26, 57, 31, 69, 2, 26, 57, 27, 52, 9, 2, 29, 64, 55, 18, 2, 243, 52, 2, 223, 2, 149, 61, 9 })]
    [InlineData("en", "wait… “really” — it’s: fine", new[] { 708, 36, 14, 60, 7, 2, 2, 256, 46, 195, 256, 2, 8, 2, 60, 4, 32, 7, 2, 19, 203, 9 })]
    [InlineData("fr", "Où est la bibliothèque ? Ça alors, c’est près d’ici", new[] { 634, 45, 768, 2, 218, 2, 25, 14, 2, 15, 22, 15, 75, 28, 42, 768, 194, 18, 2, 13, 2, 16, 766, 14, 2, 56, 57, 32, 7, 2, 16, 4, 218, 2, 29, 46, 768, 32, 2, 17, 4, 91, 22, 9 })]
    [InlineData("de", "Übermorgen größere Straßen.", new[] { 636, 34, 762, 15, 44, 26, 57, 20, 50, 2, 20, 89, 762, 392, 138, 2, 63, 31, 14, 392, 50, 9 })]
    [InlineData("tr", "İstanbul ışıl ışıl.", new[] { 712, 22, 773, 63, 43, 15, 167, 2, 779, 32, 766, 779, 25, 2, 779, 32, 766, 779, 25, 9 })]
    [InlineData("el", "Ο Σωκράτης ήταν σοφός.", new[] { 711, 1036, 2, 1040, 1045, 1032, 1038, 1024, 764, 1041, 1026, 1039, 2, 1026, 764, 1041, 1024, 1034, 2, 1040, 1036, 1042, 1036, 764, 1039, 9 })]
    [InlineData("ru", "Ещё один мой день.", new[] { 716, 1127, 1146, 1127, 762, 2, 1135, 1126, 1130, 1134, 2, 1133, 1135, 1130, 771, 2, 1126, 1127, 1134, 1149, 9 })]
    [InlineData("ko", "안녕하세요, 반갑습니다.", new[] { 724, 1794, 1880, 1954, 1785, 1886, 1971, 1801, 1880, 1792, 1885, 1794, 1892, 7, 2, 1790, 1880, 1954, 1783, 1880, 1967, 1792, 1898, 1967, 1785, 1900, 1786, 1880, 9 })]
    [InlineData("zh", "你好，今天天气很好。", new[] { 725, 747, 746, 738, 2064, 754, 746, 736, 2064, 7, 747, 741, 746, 2064, 745, 743, 2064, 745, 743, 2064, 756, 747, 745, 746, 2064, 740, 747, 733, 754, 2064, 754, 746, 736, 2064, 2119 })]
    [InlineData("ja", "こんにちは、がっこう。", new[] { 723, 2164, 2208, 2177, 2171, 2181, 2118, 2159, 2160, 2172, 2164, 2154, 2119 })]
    [InlineData("hi", "नमस्ते, क़लम ज़रा।", new[] { 722, 1706, 1712, 1720, 1740, 1702, 1734, 7, 2, 1687, 1707, 1715, 1712, 2, 1694, 1707, 1714, 1725, 1755, 9 })]
    [InlineData("ar", "مرحبا بك، أهلاً.", new[] { 721, 1491, 1471, 1467, 1462, 1456, 2, 1462, 1489, 1434, 2, 1456, 1458, 1493, 1490, 1456, 1495, 9 })]
    [InlineData("he", "שלום לכם.", new[] { 2110, 1414, 1401, 1394, 1402, 2, 1401, 1400, 1402, 9 })]
    public void Letters_MatchTheMakersTokenizer(string language, string text, int[] expected)
    {
        string folder = Folder();
        var letters = new ChatterboxLetters(Path.Combine(folder, "grapheme_mtl_merged_expanded_v1.json"), Path.Combine(folder, "Cangjie5_TC.json"));
        Assert.Equal(expected, letters.Encode(text, language));
    }

    /// <summary>
    /// Expected tokens: the maker's <c>t3.py</c> (3f35dfc8), <c>cond_enc.py</c> and <c>perceiver.py</c> on transformers' Llama in float32, the built-in voice, the likeliest token each time (2027-01-01).
    /// </summary>
    [Theory]
    [InlineData("en", "The meeting starts at nine tomorrow morning. Please bring your notes.", new[] { 1708, 1887, 73, 909, 4314, 3104, 5100, 66, 4822, 6505, 5859, 6454, 2490, 3080, 4052, 3137, 3462, 5409, 59, 1762, 3670, 3666, 2918, 3413, 3170, 4715, 5533, 303, 2280, 4311, 1400, 4217, 4079, 3836, 667, 4317, 674, 1385, 1622, 1507, 251, 1322, 2050, 2112, 4299, 4218, 4299, 2139, 3510, 3519, 4535, 4857, 5166, 2166, 4114, 6053, 6424, 4886, 3839, 1658, 1563, 89, 758, 1280, 1756, 2004, 6374, 6455, 6373, 1488, 2031, 6486, 6486, 6405, 6405, 6405, 6405, 6405, 6081 })]
    [InlineData("fr", "Où est la bibliothèque ? Ça alors, c’est près d’ici", new[] { 3677, 4218, 2032, 5830, 6559, 5827, 4595, 2425, 4379, 193, 1929, 4778, 1698, 3804, 5668, 2420, 2243, 2139, 57, 35, 467, 2112, 168, 2274, 736, 4299, 6486, 6405, 6405, 6405, 4137, 6377, 6373, 29, 3647, 5834, 3151, 77, 353, 5050, 4860, 6454, 2238, 232, 2163, 5427, 2201, 132, 3480, 5669, 4435, 6217, 5407, 2024, 4992, 4983, 2031, 6486, 6486, 6486, 6486, 6486, 6486, 6405, 6405, 6405, 6405, 6405, 4218 })]
    public void TextNetwork_WritesTheMakersTokens(string language, string text, int[] expected)
    {
        string folder = Folder();
        var letters = new ChatterboxLetters(Path.Combine(folder, "grapheme_mtl_merged_expanded_v1.json"), Path.Combine(folder, "Cangjie5_TC.json"));
        using var weights = new ChatterboxT3Weights(Path.Combine(folder, "t3_mtl23ls_v3.safetensors"), eightBits: false); // the precision the maker runs
        using var model = new ChatterboxTextModel(weights);
        var (speech, ended) = model.Generate(ChatterboxVoice.Load(Path.Combine(folder, "conds.pt")), letters.Encode(text, language), new ChatterboxOptions(Temperature: 0), new Random(1));
        Assert.Equal(expected, speech);
        Assert.True(ended);
    }

    /// <summary>What 8 bits change: the chances before each token, with the same tokens said so far, against the file's full precision.</summary>
    [Theory]
    [InlineData("en", "The harbour was quiet when the first boats came home. A cold wind moved over the water, and the old men stood by the wall.")]
    [InlineData("de", "Morgen fahren wir mit dem Zug in die Stadt und besuchen unsere alten Freunde.")]
    public void TextNetwork_InEightBits_StaysCloseToFullPrecision(string language, string text)
    {
        string folder = Folder(), file = Path.Combine(folder, "t3_mtl23ls_v3.safetensors");
        var letters = new ChatterboxLetters(Path.Combine(folder, "grapheme_mtl_merged_expanded_v1.json"), Path.Combine(folder, "Cangjie5_TC.json"));
        ChatterboxVoice voice = ChatterboxVoice.Load(Path.Combine(folder, "conds.pt"));
        var options = new ChatterboxOptions();
        List<int> text1 = letters.Encode(text, language);

        List<int> speech;
        var full = new List<float[]>();
        using (var weights = new ChatterboxT3Weights(file, eightBits: false))
        using (var model = new ChatterboxTextModel(weights))
        {
            speech = model.Generate(voice, text1, options, new Random(3)).Speech;
            foreach (float[] scores in model.Scores(voice, text1, options, speech))
            {
                full.Add(Chances(scores));
                if (full.Count == speech.Count) break;
            }
        }
        double moved = 0;
        int step = 0, other = 0;
        using (var weights = new ChatterboxT3Weights(file))
        using (var model = new ChatterboxTextModel(weights))
            foreach (float[] scores in model.Scores(voice, text1, options, speech))
            {
                float[] chances = Chances(scores);
                moved += chances.Zip(full[step], (a, b) => Math.Abs(a - b)).Sum() / 2;
                if (Array.IndexOf(chances, chances.Max()) != Array.IndexOf(full[step], full[step].Max())) other++;
                if (++step == speech.Count) break;
            }
        TestContext.Current.TestOutputHelper?.WriteLine($"{language}: {speech.Count} tokens, {100 * moved / step:F2}% of the chance moved, another likeliest token in {other}");
        Assert.InRange(moved / step, 0, 0.05);

        float[] Chances(float[] scores)
        {
            var chances = new float[scores.Length];
            TensorPrimitives.Divide(scores, options.Temperature, chances);
            TensorPrimitives.SoftMax(chances, chances);
            return chances;
        }
    }

    /// <summary>
    /// What the two networks are told about a speaker. Expected values: the maker's <c>voice_encoder.py</c>, <c>xvector.py</c> and <c>prepare_conditionals</c> and the S3 tokenizer's <c>model_v2.py</c>, written
    /// again on torch, librosa and torchaudio, on the same 16 kHz samples (2027-01-01); every eighth value of the two vectors. With librosa's own resampling the maker's text prompt differs in 2 of 70 tokens.
    /// </summary>
    [Fact]
    public void Voice_FromAClip_IsWhatTheMakerHears()
    {
        string folder = Folder();
        string? clip = AudioTestPaths.FindRepoOrModel("docs/audio-samples/kokoro-af_heart-sample.wav");
        Assert.SkipWhen(clip is null, "The Kokoro sample is missing.");
        float[] speaker = [0.0457f, 0.0000f, 0.0500f, 0.0016f, 0.0512f, 0.0000f, 0.0662f, 0.0685f, 0.0066f, 0.0000f, 0.0000f, 0.0000f, 0.0638f, 0.0773f, 0.0000f, 0.0340f, 0.0582f, 0.0457f, 0.0600f, 0.0000f, 0.0637f, 0.0812f, 0.0887f, 0.0000f, 0.0000f, 0.1024f, 0.0221f, 0.0000f, 0.0364f, 0.0000f, 0.1208f, 0.0139f];
        float[] soundSpeaker = [-1.1531f, 0.9229f, 1.9959f, 0.2800f, -0.9223f, 1.9826f, 0.7302f, 1.4667f, -0.8176f, 0.2369f, 0.5850f, -2.1140f, -2.6833f, 0.1426f, -1.4389f, 0.3225f, -0.8174f, 1.1897f, 0.2142f, 0.5380f, 0.3062f, -0.3071f, -0.5034f, 1.2059f];
        int[] textPrompt = [1517, 4299, 4299, 4218, 4218, 4218, 2031, 3651, 5106, 2197, 4205, 6391, 56, 4835, 5097, 5790, 6534, 6534, 6534, 1919, 1625, 2432, 4311, 6501, 4317, 246, 162, 632, 489, 423, 217, 1684, 2138, 3971, 3744, 3080, 2166, 238, 2258, 3670, 2013, 2217, 5849, 2195, 2243, 4690, 6455, 5647, 2490, 4777, 4803, 1480, 877, 1652, 1460, 737, 341, 2770, 1069, 4218, 4299, 4299, 4299, 6486, 6405, 6405, 6405, 6405, 4299, 6079];
        int[] soundPrompt = [1490, 4299, 4299, 4218, 4218, 4218, 2031, 3651, 5106, 2197, 3476, 6394, 56, 4835, 5097, 5790, 6534, 6534, 6534, 1919, 1625, 2432, 4311, 6501, 4317, 246, 162, 632, 489, 423, 217, 1684, 2138, 3971, 3663, 3080, 2166, 238, 2258, 3670, 2013, 2217, 5849, 2195, 2243, 4690, 6455, 5647, 2490, 4777, 4803, 1480, 877, 1652, 1460, 737, 368, 2770, 1069, 4218, 4299, 4299, 4299, 4299, 6486, 6405, 6405, 6405, 4299];

        using var sound = SafetensorsLoader.Open(Path.Combine(folder, "s3gen_v3.safetensors"));
        ChatterboxVoice voice = ChatterboxVoice.FromClip(clip, Path.Combine(folder, "ve.safetensors"), sound);
        for (int i = 0; i < speaker.Length; i++) Assert.Equal(speaker[i], voice.Speaker[8 * i], tolerance: 0.0005f);
        for (int i = 0; i < soundSpeaker.Length; i++) Assert.Equal(soundSpeaker[i], voice.SoundSpeaker[8 * i], tolerance: 0.002f);
        Assert.Equal(textPrompt, voice.TextPrompt);
        Assert.Equal(soundPrompt, voice.SoundPrompt);
        Assert.Equal(2 * 80 * soundPrompt.Length, voice.SoundPromptMel.Length);
    }

    /// <summary>
    /// The sound network's spectrogram after ten guided steps, for given tokens and noise. Expected values: audio.cpp's <c>S3GenRuntime</c> (version of 2026-12-31) on the same file with the same
    /// tokens and noise (2027-01-01). Over all 14,080 values the two differ by 0.06%, at most by 0.02.
    /// </summary>
    [Fact]
    public void SoundNetwork_GivesTheReferencesSpectrogram()
    {
        string folder = Folder();
        string file = Path.Combine(folder, "s3gen_v3.safetensors");
        ChatterboxVoice voice = ChatterboxVoice.Load(Path.Combine(folder, "conds.pt"));
        int[] speech = [1708, 1887, 73, 909, 4314, 3104, 5100, 66, 4822, 6505, 5859, 6454, 2490, 3080, 4052, 3137, 3462, 5409, 59, 1762, 3670, 3666, 2918, 3413, 3170, 4715, 5533, 303, 2280, 4311, 1400, 4217, 4079, 3836, 667, 4317, 674, 1385, 1622, 1507, 251, 1322, 2050, 2112, 4299, 4218, 3975, 2031, 2139, 3510, 3519, 4535, 4857, 5166, 2166, 4114, 6053, 6424, 4886, 3839, 1658, 1563, 89, 758, 1280, 1756, 2004, 6374, 6455, 6373, 1488, 1788, 6486, 6405, 6162, 3894, 3976, 4219, 3895, 6163, 6406, 6082, 6079, 6078, 3891, 3972, 4215, 4134];
        (int At, float Value)[] expected = [(4132, -6.4073524f), (9821, -7.4598837f), (12179, -3.7033737f), (2794, -5.7447343f), (7891, -8.785716f), (2542, -1.5216403f), (3522, -5.8632727f), (13337, -2.6599865f),
            (4909, -9.367477f), (5349, -3.6861112f), (7069, -1.0155805f), (11397, -3.3107f), (9785, -2.6868691f), (426, -1.0292057f), (1155, -0.9359621f), (12727, -2.689857f),
            (1738, -8.019737f), (12043, -9.859511f), (10678, -3.5342364f), (6704, -4.277248f), (3034, -0.64335567f), (8223, -4.8771715f), (7024, -5.625973f), (1135, -2.0211995f)];

        using var flow = new CosyVoiceFlowWeights(file, "flow.");
        float[] mel = CosyVoiceSoundDecoder.Spectrogram(flow, new CosyVoiceCfmDecoderWeights(flow), voice.SoundSpeaker, voice.SoundPrompt, voice.SoundPromptMel, speech, steps: 10, new Random(5), out int frames);

        Assert.Equal(2 * speech.Length, frames);
        Assert.Equal(80 * frames, mel.Length);
        foreach (var (at, value) in expected) Assert.Equal(value, mel[at], tolerance: 0.03f);
    }
}
