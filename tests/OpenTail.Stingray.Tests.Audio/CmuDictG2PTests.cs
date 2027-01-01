
namespace OpenTail.Stingray.Tests.Audio;

public sealed class CmuDictG2PTests
{
    [Theory]
    [InlineData("hello")]
    [InlineData("world")]
    [InlineData("running")]
    [InlineData("native")]
    [InlineData("entirely")]
    [InlineData("python")]
    [InlineData("anywhere")]
    public void TryLookup_RealDictionaryWords_Succeed(string word)
    {
        bool found = CmuDictG2P.TryLookup(word, out string ipa);
        Assert.True(found, $"'{word}' should be in the real cmudict dictionary");
        Assert.False(string.IsNullOrEmpty(ipa));
    }

    [Fact]
    public void TryLookup_Hello_ProducesRealisticIpa()
    {
        Assert.True(CmuDictG2P.TryLookup("hello", out string ipa));
        // Real cmudict entry: "hello  HH AH0 L OW1" -> IPA should carry the primary-stress mark
        // on the final syllable and a schwa (unstressed AH0), not the stressed ʌ.
        Assert.Contains("ˈoʊ", ipa);
        Assert.Contains("ə", ipa);
    }

    [Fact]
    public void TryLookup_UnknownWord_ReturnsFalse()
    {
        // "opentail" is a made-up compound not in cmudict.
        Assert.False(CmuDictG2P.TryLookup("zzqxnotaword", out _));
    }

    [Fact]
    public void TryLookup_IsCaseInsensitive()
    {
        Assert.True(CmuDictG2P.TryLookup("HELLO", out string upper));
        Assert.True(CmuDictG2P.TryLookup("hello", out string lower));
        Assert.Equal(lower, upper);
    }

    [Fact]
    public void Dictionary_HasRealisticCoverage()
    {
        // cmudict.dict has ~135k entries; a loose lower bound catches a truncated/corrupt embed.
        int found = 0;
        string[] sample = ["the", "a", "is", "of", "to", "and", "in", "that", "have", "for"];
        foreach (var w in sample)
            if (CmuDictG2P.TryLookup(w, out _)) found++;
        Assert.Equal(sample.Length, found);
    }

    [Fact]
    public void Words_AreCutAtMarks_WithNumbersWrittenOut()
    {
        Assert.Equal(["\"", "It", " ", "costs", " ", "forty", " ", "five", " ", "dollars", "\"", "."], CmuDictG2P.Words("\"It costs $45\".").Where(w => w.Length > 0));
        Assert.Equal(["a", " ", "well-known", " ", "low", " ", "memory", " ", "mode"], CmuDictG2P.Words("a well-known low-memory mode")); // the dictionary has the first as one word
        Assert.Equal(["don't"], CmuDictG2P.Words("don’t"));
    }

    [Theory]
    [InlineData("'hello'", "hello")]
    [InlineData("hello", "hello")]
    public void TryPronounce_FindsAWordInQuotes(string word, string same)
    {
        Assert.True(CmuDictG2P.TryPronounce(word, out string ipa));
        Assert.True(CmuDictG2P.TryLookup(same, out string expected));
        Assert.Equal(expected, ipa);
    }

    [Fact]
    public void TryPronounce_SpellsAbbreviations_AndAddsThePossessive()
    {
        Assert.True(CmuDictG2P.TryPronounce("GPU", out string gpu));
        Assert.Equal("ʤˈipˈijˈu", gpu.Replace("ː", ""));
        Assert.True(CmuDictG2P.TryLookup("lighthouse", out string lighthouse));
        Assert.True(CmuDictG2P.TryPronounce("lighthouse's", out string possessive));
        Assert.Equal(lighthouse + "ɪz", possessive);
        Assert.False(CmuDictG2P.TryPronounce("zzqxnotaword", out _));
    }

    [Fact]
    public void EveryVoiceWithThisDictionary_SaysNumbers()
    {
        const string digits = "The ticket costs 45 dollars at 7:30.", words = "The ticket costs forty five dollars at seven thirty.";
        Assert.Equal(new OpenTail.Stingray.Audio.Kokoro.KokoroPhonemizer().TextToPhonemes(words), new OpenTail.Stingray.Audio.Kokoro.KokoroPhonemizer().TextToPhonemes(digits));
        Assert.Equal(new OpenTail.Stingray.Audio.MeloTTS.MeloPhonemizer().Phonemize(words).Phones, new OpenTail.Stingray.Audio.MeloTTS.MeloPhonemizer().Phonemize(digits).Phones);
    }

    [Fact]
    public void A_remark_in_the_dictionary_is_not_pronounced()
    {
        Assert.True(CmuDictG2P.TryLookupArpabet("aalborg", out string[] phones)); // "AO1 L B AO0 R G # place, danish"
        Assert.Equal(["ao", "l", "b", "ao", "r", "g"], phones);
    }
}
