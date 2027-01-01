using OpenTail.Stingray.Audio.Vad;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class SmartTurnTests : HeavyTestBase
{
    /// <summary>
    /// Against the makers' ONNX network (v3.2) with the 32-bit weights in place of its 8-bit ones, on two tracked clips that are cut off at several places. At the end of a clip the sentence is
    /// finished; the published 8-bit network agrees on that, and is far off at some of the cuts (0.75 and 0.17 at one second).
    /// </summary>
    [Theory]
    [InlineData("mms-eng-sample", 0.08100f, 0.00674f, 0.01275f, 0.01764f, 0.21281f, 0.96259f)]
    [InlineData("tts-mms", 0.94335f, 0.00607f, 0.00647f, 0.06286f, 0.03873f, 0.96745f)]
    public void Hears_whether_a_sentence_is_finished(string clip, params float[] expected)
    {
        var turn = SmartTurn.TryLoadDefault();
        Assert.SkipWhen(turn is null, "smart-turn-v3.2-f32.gguf is not on this computer.");
        var (samples, rate, _) = WavReader.ReadWav(AudioTestPaths.FindRepoOrModel($"docs/audio-samples/{clip}.wav")!);
        Assert.Equal(SmartTurn.SampleRate, rate);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], turn.Finished(samples.AsSpan(0, i == expected.Length - 1 ? samples.Length : 16000 + i * 8000)), 0.003f);
    }
}
