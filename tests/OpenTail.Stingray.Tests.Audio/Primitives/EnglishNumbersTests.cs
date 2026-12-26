using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Primitives;

public sealed class EnglishNumbersTests
{
    [Theory]
    [InlineData("No numbers here.", "No numbers here.")]
    [InlineData("I have 0, 7, 13, 45 and 120 of them.", "I have zero, seven, thirteen, forty five and one hundred twenty of them.")]
    [InlineData("1,234,567 people", "one million two hundred thirty four thousand five hundred sixty seven people")]
    [InlineData("It was 3.14, not 2.05.", "It was three point one four, not two point zero five.")]
    [InlineData("Version 1.2.10 is out", "Version one point two point ten is out")]
    [InlineData("It is -5 outside", "It is minus five outside")]
    [InlineData("007 again", "zero zero seven again")]
    // years, decades and spans
    [InlineData("In 1987, 1905, 1900, 2000, 2007 and 2026.", "In nineteen eighty seven, nineteen oh five, nineteen hundred, two thousand, two thousand seven and twenty twenty six.")]
    [InlineData("the 1980s and the 90s", "the nineteen eighties and the nineties")]
    [InlineData("1987-1992, pages 10-15", "nineteen eighty seven to nineteen ninety two, pages ten to fifteen")]
    [InlineData("on 2026-12-26.", "on December twenty sixth, twenty twenty six.")]
    // times
    [InlineData("at 7:30, 7:05 pm and 7:00", "at seven thirty, seven oh five pm and seven o'clock")]
    [InlineData("from 9:00 am: be there", "from nine am: be there")]
    // money and shares
    [InlineData("$45, $1, $4.50, $0.99 and £2.01", "forty five dollars, one dollar, four dollars and fifty cents, ninety nine cents and two pounds and one penny")]
    [InlineData("$1.5 million, €20k and $1500.", "one point five million dollars, twenty thousand euros and one thousand five hundred dollars.")]
    [InlineData("45% of 1/2", "forty five percent of one half")]
    // order
    [InlineData("the 1st, 2nd, 3rd, 12th, 20th and 101st", "the first, second, third, twelfth, twentieth and one hundred first")]
    [InlineData("He is #1", "He is number one")]
    // a telephone number is read digit by digit
    [InlineData("Call 555 0199 or 020-7946-0958.", "Call five five five, zero one nine nine or zero two zero, seven nine four six, zero nine five eight.")]
    // against letters
    [InlineData("Qwen4 ran 5km with an MP3 of COVID-19", "Qwen four ran five km with an MP three of COVID-nineteen")]
    [InlineData("a 16:9 screen, 24/7", "a sixteen:nine screen, twenty four/seven")]
    [InlineData("12345678901234567890", "one two three four five six seven eight nine zero one two three four five six seven eight nine zero")]
    public void Numbers_AreWrittenOut_AsTheyAreSaid(string text, string words) => Assert.Equal(words, EnglishNumbers.WriteOut(text));
}
