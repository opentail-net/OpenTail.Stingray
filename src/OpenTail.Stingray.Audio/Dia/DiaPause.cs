using System.Collections.Frozen;

namespace OpenTail.Stingray.Audio.Dia;

/// <summary>
/// The pauses in Dia's speech. At the temperature that keeps a voice steady (<see cref="DiaPipeline.DefaultTemperature"/>) the model cannot leave a pause: after a moment of quiet more quiet is by
/// far the likeliest, and nothing else is left to draw. It then stays silent for good, or drones: one short line in three was drawn again, and a talk of two people stopped after the first word
/// of its second half (2026-12-27). So a pause is drawn at the checkpoint's own temperature, and the next word is steady again.
/// </summary>
internal static class DiaPause
{
    /// <summary>The checkpoint's own temperature (<c>generation_config.json</c>).</summary>
    public const float Temperature = 1.8f;

    /// <summary>So many quiet frames, 0.12 s, are a pause. The closed lips of a p or b are shorter.</summary>
    public const int Shortest = 10;

    /// <summary>So many quiet frames, 2 s, are speech that has gone wrong.</summary>
    public const int Lost = 172;

    /// <summary>The codes of the first codebook that are below -50 dB when the codec plays them alone, 112 of 1024. Speech is at about -20.</summary>
    private static readonly FrozenSet<int> s_quiet = new[]
    {
        35, 44, 55, 64, 70, 73, 90, 92, 93, 97, 99, 105, 110, 114, 121, 134, 141, 147, 150, 172, 177, 197, 205, 215, 219, 221, 229, 232, 234, 235, 241, 283,
        313, 315, 321, 323, 325, 330, 332, 338, 340, 341, 359, 361, 390, 412, 415, 432, 436, 438, 455, 470, 471, 481, 487, 491, 494, 504, 513, 518, 527, 530,
        537, 548, 568, 569, 578, 579, 582, 588, 592, 607, 612, 615, 616, 618, 619, 622, 627, 629, 632, 642, 661, 662, 663, 673, 683, 691, 696, 698, 727, 731,
        743, 747, 757, 762, 764, 776, 783, 799, 800, 801, 803, 818, 869, 890, 930, 933, 973, 995, 997, 999,
    }.ToFrozenSet();

    /// <summary>The number of quiet frames in a row after one more, whose first code is <paramref name="code"/>.</summary>
    public static int Count(int quiet, int code) => s_quiet.Contains(code) ? quiet + 1 : 0;

    /// <summary>The number of quiet frames at the end of <paramref name="speech"/>, [frame][codebook].</summary>
    public static int AtTheEnd(int[][] speech) => speech.Aggregate(0, (quiet, frame) => Count(quiet, frame[0]));

    /// <summary>The temperature for the frame after so many quiet ones.</summary>
    public static float TemperatureAfter(int quiet, float speech) => quiet < Shortest ? speech : MathF.Max(speech, Temperature);
}
