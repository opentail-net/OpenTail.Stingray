using System.Text;
using OpenTail.Stingray.Cli;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Cli;

/// <summary>A reply is written with its reasoning apart from its answer, also where the prompt has opened the reasoning already.</summary>
public sealed class ReplyWriterTests
{
    private const int Open = 1001, Close = 1002;

    [Theory]
    [InlineData(new[] { 5, Open }, true)]                      // Qwen, Ling, Spark-X: the template ends with the open marker
    [InlineData(new[] { Open, 5, Close, 6, Open, 7 }, true)]   // an earlier turn's reasoning is closed
    [InlineData(new[] { 5, Open, 7, Close, 8 }, false)]        // thinking off: an empty pair
    [InlineData(new[] { 5, 6 }, false)]
    [InlineData(new int[0], false)]
    public void ThePromptTellsWhereTheReplyBegins(int[] prompt, bool open)
    {
        Assert.Equal(open, OpenThinking.AtEndOf(prompt, Open, Close));
        Assert.False(OpenThinking.AtEndOf(prompt, -1, -1));
    }

    [Theory]
    [InlineData(false, "[Thinking...] Hm.\nParis")]
    [InlineData(true, "[Thinking...] \nParis")]
    public void ReasoningOpenedByThePrompt_IsNotTheAnswer(bool hide, string expected)
    {
        var (writer, text) = Reply([7, Open], hide);
        Assert.True(writer.InThinking);
        Write(writer, "Hm."); writer.Write(Close); Write(writer, "Paris"); writer.End();

        Assert.Equal(expected, text.ToString());
        Assert.Equal((9, 5), (writer.Total, writer.Visible));
    }

    [Fact]
    public void ReasoningOpenedByTheModel_AndMarkersThatChangeNothing()
    {
        var (writer, text) = Reply([7]);
        writer.Write(Close); writer.Write(Open); writer.Write(Open); Write(writer, "a"); writer.Write(Close); Write(writer, "b"); writer.End();

        Assert.Equal("[Thinking...] a\nb", text.ToString());
        Assert.Equal((6, 1), (writer.Total, writer.Visible));
    }

    [Fact]
    public void ACharacterOfSeveralTokens_StaysWhole()
    {
        var (writer, text) = Reply([7]);
        Write(writer, "é€"); writer.End();
        Assert.Equal("é€", text.ToString());
    }

    private static (ReplyWriter, StringBuilder) Reply(int[] prompt, bool hide = false)
    {
        var text = new StringBuilder();
        return (new ReplyWriter(new Bytes(), prompt, hide, part => text.Append(part)), text);
    }

    private static void Write(ReplyWriter writer, string text)
    {
        foreach (byte b in Encoding.UTF8.GetBytes(text)) writer.Write(b);
    }

    /// <summary>One token for each byte, and two markers.</summary>
    private sealed class Bytes : ITokenizer
    {
        public (int Open, int Close) ReasoningTokens => (Open, Close);
        public byte[] DecodeBytes(int token) => [(byte)token];
        public int VocabSize => 1003;
        public int BosTokenId => 0;
        public int EosTokenId => 0;
        public int UnknownTokenId => 0;
        public int PadTokenId => 0;
        public bool AddBosToken => false;
        public IReadOnlyList<int> Encode(string text) => [];
        public string Decode(IEnumerable<int> tokens) => "";
    }
}
