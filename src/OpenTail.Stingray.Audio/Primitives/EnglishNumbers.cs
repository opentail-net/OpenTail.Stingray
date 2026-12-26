using System.Globalization;
using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Writes the numbers of an English text out in words, for voices that were trained on words only and skip digits without a word of warning: "It costs $4.50 at 7:05" becomes
/// "It costs four dollars and fifty cents at seven oh five". American style (no "and" before the tens). Text without digits comes back as it is.
/// </summary>
public static partial class EnglishNumbers
{
    private static readonly string[] Small = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
        "sixteen", "seventeen", "eighteen", "nineteen"];
    private static readonly string[] Tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
    private static readonly string[] Scales = ["", " thousand", " million", " billion", " trillion"];
    private static readonly string[] Months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    private static readonly Dictionary<string, string> Ordinals = new()
    {
        ["one"] = "first", ["two"] = "second", ["three"] = "third", ["five"] = "fifth", ["eight"] = "eighth", ["nine"] = "ninth", ["twelve"] = "twelfth",
    };
    private static readonly Dictionary<string, string> Fractions = new() { ["1/2"] = "one half", ["1/3"] = "one third", ["2/3"] = "two thirds", ["1/4"] = "one quarter", ["3/4"] = "three quarters" };

    public static string WriteOut(string text)
    {
        if (!text.AsSpan().ContainsAnyInRange('0', '9')) return text;
        text = IsoDate().Replace(text, m => int.Parse(m.Groups[2].ValueSpan, CultureInfo.InvariantCulture) is >= 1 and <= 12 and var month
            ? $"{Months[month - 1]} {Ordinal(m.Groups[3].Value)}, {Year(m.Groups[1].Value)}" : m.Value);
        text = Money().Replace(text, WriteMoney);
        text = Time().Replace(text, WriteTime);
        text = Fraction().Replace(text, m => Fractions.GetValueOrDefault(m.Value, m.Value));
        text = Phone().Replace(text, m => m.Value.Count(char.IsAsciiDigit) >= 7 && !YearSpan().IsMatch(m.Value) ? string.Join(", ", m.Value.Split(' ', '-').Select(Digits)) : m.Value);
        text = Span().Replace(text, " to ");
        text = Decade().Replace(text, m => Plural(m.Groups[1].Length == 4 ? Year(m.Groups[1].Value) : Cardinal(m.Groups[1].Value)));
        text = OrdinalNumber().Replace(text, m => Ordinal(m.Groups[1].Value));
        text = Percent().Replace(text, "$1 percent");
        text = NumberSign().Replace(text, "number ");
        string before = text; // a number can stand against a letter ("MP3", "5km")
        return Number().Replace(before, m =>
        {
            int end = m.Index + m.Length;
            return (m.Index > 0 && char.IsLetter(before[m.Index - 1]) ? " " : "") + (m.Groups[1].Length > 0 ? "minus " : "") + Say(m.Groups[2].Value)
                + (end < before.Length && char.IsLetter(before[end]) ? " " : "");
        });
    }

    private static string WriteMoney(Match m)
    {
        var (one, many, small) = m.Groups[1].Value switch { "$" => ("dollar", "dollars", "cent"), "£" => ("pound", "pounds", "penny"), _ => ("euro", "euros", "cent") };
        string amount = m.Groups[2].Value, cents = m.Groups[3].Value, scale = m.Groups[4].Value;
        string times = scale.ToLowerInvariant() switch { "" => "", "k" => " thousand", "m" => " million", "bn" => " billion", _ => $" {scale}" };
        if (times.Length > 0 || cents.Length is not (0 or 2)) return $"{Say(cents.Length > 0 ? $"{amount}.{cents}" : amount, year: false)}{times} {many}";
        string whole = $"{Say(amount, year: false)} {(amount == "1" ? one : many)}";
        if (cents is "" or "00") return whole;
        string rest = $"{Cardinal(cents)} {(cents == "01" ? small : small == "penny" ? "pence" : small + "s")}";
        return amount == "0" ? rest : $"{whole} and {rest}";
    }

    private static string WriteTime(Match m)
    {
        string hour = Cardinal(m.Groups[1].Value), minutes = m.Groups[2].Value, half = m.Groups[3].Value;
        return minutes switch
        {
            "00" when half.Length == 0 => $"{hour} o'clock",
            "00" => hour,
            ['0', _] => $"{hour} oh {Cardinal(minutes)}",
            _ => $"{hour} {Cardinal(minutes)}",
        } + half;
    }

    /// <summary>A number as it is written: whole, with commas, with a decimal point, or with several points as a version has.</summary>
    private static string Say(string number, bool year = true)
    {
        string plain = number.Replace(",", "");
        string[] parts = plain.Split('.');
        if (parts.Length == 2) return $"{Whole(parts[0], year: false)} point {Digits(parts[1])}";
        if (parts.Length > 2) return string.Join(" point ", parts.Select(p => Whole(p, year: false)));
        return Whole(plain, year && plain == number);
    }

    private static string Whole(string digits, bool year) =>
        digits.Length > 1 && digits[0] == '0' || digits.Length > 15 ? Digits(digits)
        : year && digits.Length == 4 && (digits[0] == '1' && digits[1] != '0' || digits[0] == '2' && digits[1] == '0' && digits[2] != '0') ? Year(digits)
        : Cardinal(digits);

    /// <summary>1987 in two halves, 1900 as hundreds, 2005 as a number.</summary>
    private static string Year(string digits) =>
        digits[1] == '0' && digits[2] == '0' || digits.EndsWith("000", StringComparison.Ordinal) ? Cardinal(digits)
        : digits.EndsWith("00", StringComparison.Ordinal) ? $"{Cardinal(digits[..2])} hundred"
        : $"{Cardinal(digits[..2])} {(digits[2] == '0' ? "oh " : "")}{Cardinal(digits[2..])}";

    private static string Digits(string text) => string.Join(' ', text.Where(char.IsAsciiDigit).Select(c => Small[c - '0']));

    private static string Cardinal(string digits)
    {
        long value = long.Parse(digits, CultureInfo.InvariantCulture);
        if (value == 0) return Small[0];
        var words = new List<string>();
        for (int scale = Scales.Length - 1; scale >= 0; scale--)
        {
            int part = (int)(value / (long)Math.Pow(1000, scale) % 1000);
            if (part > 0) words.Add(UnderThousand(part) + Scales[scale]);
        }
        return string.Join(' ', words);
    }

    private static string UnderThousand(int value) =>
        value >= 100 ? $"{Small[value / 100]} hundred{(value % 100 > 0 ? " " + UnderThousand(value % 100) : "")}"
        : value < 20 ? Small[value] : $"{Tens[value / 10]}{(value % 10 > 0 ? " " + Small[value % 10] : "")}";

    private static string Ordinal(string digits)
    {
        string words = Cardinal(digits.Replace(",", ""));
        int last = words.LastIndexOf(' ') + 1;
        string word = words[last..];
        return words[..last] + (Ordinals.TryGetValue(word, out string? known) ? known : word.EndsWith('y') ? word[..^1] + "ieth" : word + "th");
    }

    private static string Plural(string words) => words.EndsWith('y') ? words[..^1] + "ies" : words + "s";

    [GeneratedRegex(@"(?<![0-9-])([0-9]{4})-([0-9]{2})-([0-9]{2})(?![0-9-])")] private static partial Regex IsoDate();
    [GeneratedRegex(@"([$£€])([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.([0-9]+))?(?: ?(thousand|million|billion|trillion|k|m|bn)\b)?", RegexOptions.IgnoreCase)] private static partial Regex Money();
    [GeneratedRegex(@"(?<![0-9:.])([01]?[0-9]|2[0-3]):([0-5][0-9])(?!:?[0-9])( ?[ap]\.?m\b)?", RegexOptions.IgnoreCase)] private static partial Regex Time();
    [GeneratedRegex(@"(?<![0-9/])[1-3]/[2-4](?![0-9/])")] private static partial Regex Fraction();
    [GeneratedRegex(@"(?<![0-9.,])[0-9]{2,5}(?:[ -][0-9]{2,5})+(?![0-9]|[.,][0-9])")] private static partial Regex Phone();
    [GeneratedRegex(@"^(?:1[0-9]|20)[0-9]{2}[ -](?:1[0-9]|20)[0-9]{2}$")] private static partial Regex YearSpan();
    [GeneratedRegex(@"(?<=[0-9])[-–](?=[0-9])")] private static partial Regex Span();
    [GeneratedRegex(@"(\b(?:1[0-9]|20)[0-9]0|(?<=\b[Tt]he |['’])[2-9]0)'?s\b")] private static partial Regex Decade();
    [GeneratedRegex(@"\b([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:st|nd|rd|th)\b", RegexOptions.IgnoreCase)] private static partial Regex OrdinalNumber();
    [GeneratedRegex(@"([0-9]) ?%")] private static partial Regex Percent();
    [GeneratedRegex(@"#(?=[0-9])")] private static partial Regex NumberSign();
    [GeneratedRegex(@"((?<=^|[\s(])[-−])?([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)*)")] private static partial Regex Number();
}
