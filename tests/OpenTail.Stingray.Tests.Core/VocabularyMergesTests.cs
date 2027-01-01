using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Core;

public sealed class VocabularyMergesTests
{
    [Fact]
    public void Merges_ComeBackFromTheOrderOfTheVocabulary()
    {
        // "abab" can be cut in several places; the order of the merges decides. "<x>" was never merged from letters.
        string[] merges = ["a b", "ab c", "b c", "ab ab", "abab e", "a bc", "h e", "l l", "he ll", "hell o"];
        string[] vocabulary = [.. "abcehlo".Select(letter => letter.ToString()), .. merges.Select(merge => merge.Replace(" ", "")).Distinct(), "<x>"];

        // "a bc" gives a token that "ab c" had already given, so that one merge cannot be known.
        Assert.Equal(merges.Where(merge => merge != "a bc"), VocabularyMerges.Recover(vocabulary));
    }

    [Fact]
    public void ATokenizerWithRecoveredMerges_SpellsAsTheOneThatHadThem()
    {
        string[] merges = ["h e", "l l", "he ll", "hell o", "w o", "r l", "wo rl", "worl d"];
        string[] vocabulary = [.. "abcdehlorw".Select(letter => letter.ToString()), .. merges.Select(merge => merge.Replace(" ", ""))];
        GgufTokenizer With(string[] known) => GgufTokenizer.FromSource(new TokenizerSource { Tokens = vocabulary, Merges = known, ModelFamily = "gpt2", TokenizerPre = "qwen2" });

        int[] expected = [.. With(merges).Encode("helloworldhellhe")];

        Assert.Equal(expected, With(VocabularyMerges.Recover(vocabulary)).Encode("helloworldhellhe"));
        Assert.True(expected.Length < 8);
    }
}
