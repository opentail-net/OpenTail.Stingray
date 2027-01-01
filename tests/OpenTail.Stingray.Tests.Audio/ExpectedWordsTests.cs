using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class ExpectedWordsTests
{
    private static readonly string[] s_pieces = ["▁", "▁Zy", "ph", "ra", "▁Ze", "yr", "▁zy", "▁New", "▁York", "▁new", "▁york", "<blank>"];
    private static readonly Dictionary<string, int> s_ids = s_pieces.Select((piece, id) => (piece, id)).ToDictionary(x => x.piece, x => x.id);
    private const int Blank = 11;

    private static string Say(ExpectedWords? words, params (string Likeliest, string Second, float Behind)[] steps)
    {
        var state = new ExpectedWords.State();
        string said = "";
        foreach (var (likeliest, second, behind) in steps)
        {
            var logits = new float[s_pieces.Length + 3]; // three more that are not pieces, like the durations
            Array.Fill(logits, -50f);
            (logits[s_ids[likeliest]], logits[s_ids[second]], logits[^1]) = (10f, 10f - behind, 99f);
            int id = words is null ? s_ids[likeliest] : words.Choose(logits, s_pieces.Length, ref state);
            if (id != Blank) said += s_pieces[id];
        }
        return said;
    }

    [Fact]
    public void A_close_call_goes_to_the_expected_spelling()
    {
        var words = new ExpectedWords(["Zyphra", " new   york "], s_ids, Blank);
        Assert.Equal("▁Zyphra", Say(words, ("▁Ze", "▁Zy", 1.5f), ("<blank>", "ph", 3.5f), ("ph", "ra", 9f), ("yr", "ra", 1.9f))); // a blank in between changes nothing
        Assert.Equal("▁Zephyr", Say(words, ("▁Ze", "▁Zy", 3.5f), ("ph", "ra", 9f), ("yr", "ra", 1.9f)));                        // what is clearly heard stays, and "ra" alone is not favoured
        Assert.Equal("▁New▁York", Say(words, ("▁Ze", "▁New", 1f), ("▁Zy", "▁York", 1f)));                                       // two words, and written with capitals too
    }

    [Fact]
    public void A_term_that_the_vocabulary_cannot_spell_changes_nothing()
    {
        var words = new ExpectedWords(["Łódź"], s_ids, Blank);
        Assert.Equal("▁Zephyr", Say(words, ("▁Ze", "▁Zy", 0.1f), ("ph", "ra", 0.1f), ("yr", "ra", 0.1f)));
    }
}
