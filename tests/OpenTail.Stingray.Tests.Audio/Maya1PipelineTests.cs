using OpenTail.Stingray.Audio.Orpheus;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>Maya1's prompt and its first twelve groups of sound tokens without chance, against llama.cpp (build of 2026-12) on the same Q4_K_M file.</summary>
public sealed class Maya1PipelineTests : HeavyTestBase
{
    private const string Text = "The meeting starts at nine tomorrow morning. Please bring your notes.";

    private static readonly int[] Prompt =
    [
        128000, 128259, 128000, 27, 4789, 429, 13058, 4633, 8762, 7899, 304, 279, 220, 966, 82, 4325, 449, 39542, 30200, 13, 18944, 9846, 11, 8369, 6935, 21152, 11, 7669, 1697, 83240,
        13, 760, 578, 6574, 8638, 520, 11888, 16986, 6693, 13, 5321, 4546, 701, 8554, 13, 128009, 128260, 128261, 128257,
    ];

    private static readonly int[] Codes =
    [
        2492, 1185, 960, 1576, 2955, 1770, 3359, 290, 3054, 1227, 1844, 3503, 1152, 63, 969, 1310, 138, 2477, 3113, 2300, 4070, 1175, 2526, 3967, 2488, 4007, 142, 799,
        3556, 1031, 230, 3795, 203, 3419, 910, 65, 2586, 511, 184, 1645, 1501, 1417, 3421, 2159, 1644, 2650, 2983, 455, 2979, 2441, 650, 1616, 3223, 3102, 2469, 2023,
        262, 3102, 3291, 201, 1451, 2498, 2377, 2478, 3390, 2947, 3554, 2013, 3602, 3983, 2583, 3549, 1226, 3845, 1396, 1185, 1441, 2801, 2039, 2678, 3211, 1781, 2762, 2893,
    ];

    [Fact]
    public void PromptAndFirstTokens_AreThoseOfLlamaCpp()
    {
        string? file = AudioTestPaths.FindModelFile("maya1-q4_k_m.gguf") ?? AudioTestPaths.FindModelFile("maya1/maya1-q4_k_m.gguf");
        if (file is null) Assert.Skip("maya1-q4_k_m.gguf not found.");
        using var maya = Maya1Pipeline.Load(file);
        Assert.Equal(Prompt, maya.BuildPrompt(Text, Maya1Pipeline.DefaultVoice));

        // llama.cpp's tokens one by one: is each of them ours too, and if not, how close was it?
        int same = 0;
        var behind = new List<float>();
        for (int i = 0; i < Codes.Length; i++)
        {
            int token = 128266 + i % 7 * 4096 + Codes[i];
            var logits = i == 0 ? maya.Talker.Prefill(Prompt) : maya.Talker.Forward(128266 + (i - 1) % 7 * 4096 + Codes[i - 1], Prompt.Length + i - 1);
            float gap = System.Numerics.Tensors.TensorPrimitives.Max(logits) - logits[token];
            if (gap == 0) same++; else behind.Add(gap);
        }
        TestContext.Current.TestOutputHelper!.WriteLine($"{same} of {Codes.Length} the same, the others behind by {string.Join(", ", behind.Select(gap => gap.ToString("F2")))}");
        Assert.True(same >= Codes.Length * 3 / 4, $"only {same} of {Codes.Length} are the same");
        Assert.All(behind, static gap => Assert.InRange(gap, 0, 0.3f));
    }
}
