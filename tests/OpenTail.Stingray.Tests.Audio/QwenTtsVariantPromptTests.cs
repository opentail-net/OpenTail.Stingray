namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsVariantPromptTests
{
    [Fact]
    public void BaseLayoutWithoutOptionsKeepsOriginalRoleCodecAndTextOrdering()
    {
        int[] utterance = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        int[] codec = [20, 21, 22, 23];

        var layout = QwenTtsTalkerPromptBuilder.CreateLayout(utterance, [], codec);

        Assert.Empty(layout.InstructionIds);
        Assert.Equal(new[] { 0, 1, 2 }, layout.RoleIds);
        Assert.Equal(new[] { 0, 1, 2 }, layout.HeadIds);
        Assert.Equal(codec, layout.CodecLeft);
        Assert.Equal(new[] { 3 }, layout.TextIds);
        Assert.Equal(10, layout.NumRows);
    }

    [Fact]
    public void CustomVoiceAddsSpeakerCodecRowImmediatelyBeforeCodecPad()
    {
        int[] utterance = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        int[] codec = [20, 21, 22, 23];

        var layout = QwenTtsTalkerPromptBuilder.CreateLayout(utterance, [], codec, speakerCodecId: 88);

        Assert.Equal(new[] { 20, 21, 22, 88, 23 }, layout.CodecLeft);
        Assert.Equal(11, layout.NumRows);
    }

    [Fact]
    public void VoiceDesignInstructionTokensAreOrderedBeforeRoleAndCodecRows()
    {
        int[] utterance = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        int[] instruction = [90, 91];

        var layout = QwenTtsTalkerPromptBuilder.CreateLayout(utterance, instruction, [20, 21, 22, 23]);

        Assert.Equal(instruction, layout.InstructionIds);
        Assert.Equal(new[] { 0, 1, 2 }, layout.RoleIds);
        Assert.Equal(new[] { 90, 91, 0, 1, 2 }, layout.HeadIds);
        Assert.Equal(new[] { 20, 21, 22, 23 }, layout.CodecLeft);
        Assert.Equal(12, layout.NumRows);
    }

    [Fact]
    public void SpeakerMetadataIsReadAsParallelNameIdDialectArrays()
    {
        IReadOnlyDictionary<string, object> metadata = new Dictionary<string, object>
        {
            ["qwen3-tts.codec.speaker_names"] = new object[] { "Vivian", "Ryan" },
            ["qwen3-tts.codec.speaker_ids"] = new object[] { 110, 111 },
            ["qwen3-tts.codec.speaker_dialects"] = new object[] { "chinese", "" },
        };

        var speakers = QwenTtsTalkerPromptBuilder.ReadSpeakerTable(metadata);

        Assert.Collection(speakers,
            speaker => { Assert.Equal("Vivian", speaker.Name); Assert.Equal(110, speaker.CodecId); Assert.Equal("chinese", speaker.Dialect); },
            speaker => { Assert.Equal("Ryan", speaker.Name); Assert.Equal(111, speaker.CodecId); Assert.Equal(string.Empty, speaker.Dialect); });
    }
}
