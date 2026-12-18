using OpenTail.Stingray.Audio.Kyutai;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>
/// The Kyutai text state machine (tts.py <c>StateMachine.process</c>) on a sequence whose outputs can be traced by hand.
/// </summary>
public sealed class KyutaiStateMachineTests
{
    private const int Card = KyutaiTtsConstants.TokenCard;   // 8001
    private const int New = KyutaiTtsConstants.NewWord;
    private const int Pad = KyutaiTtsConstants.Pad;

    [Fact]
    public void Process_TracesTwoWordsWithInitialPaddingAndLookahead()
    {
        // Two words: A = [10, 11] and B = [12], no padding between them. Initial padding is 2.
        var st = KyutaiStateMachine.NewState(
        [
            new KyutaiEntry([10, 11], "A", 0),
            new KyutaiEntry([12], "B", 0),
        ]);

        // Sampled text tokens, one per step. Expected muxed inputs for the next step, worked out from tts.py:
        int[] sampled = [New, New, New, Pad, New, Pad, New];
        int[] expected = [3, 3, 8011, 11, 8013, 3, 8004];   // 8001 + 10 and 8001 + 12 (second stream = new word)
        var got = new int[sampled.Length];
        for (int step = 0; step < sampled.Length; step++)
            got[step] = KyutaiStateMachine.Process(step, st, sampled[step]);

        Assert.Equal(expected, got);
        Assert.Equal(6, st.EndStep);
        Assert.Equal(new[] { 2, 4 }, st.ConsumptionTimes.ToArray());
        Assert.Equal([("A", 2), ("B", 4)], st.Transcript);
    }

    [Fact]
    public void Process_Stays_OnPadWhileTheQueueHoldsTokens()
    {
        // While tokens are queued the model is forced to pad: the next input is the next queued token.
        var st = KyutaiStateMachine.NewState([new KyutaiEntry([20, 21, 22], "C", 0)]);
        KyutaiStateMachine.Process(0, st, Pad);
        KyutaiStateMachine.Process(1, st, Pad);
        // Step 2: the model asks for a new word, which is consumed; the first token is the output (muxed with second = New).
        int first = KyutaiStateMachine.Process(2, st, New);
        Assert.Equal(Card + 20, first);
        Assert.Equal(21, KyutaiStateMachine.Process(3, st, New));
        Assert.Equal(22, KyutaiStateMachine.Process(4, st, Pad));
    }
}
