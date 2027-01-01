namespace OpenTail.Stingray.Core;

/// <summary>
/// Whether a reply begins inside the reasoning. Many chat templates (Qwen, Ling, Spark-X) end the prompt with an open <c>&lt;think&gt;</c>, so the
/// model never writes that marker itself, and whoever reads the reply must know it from the prompt.
/// </summary>
public static class OpenThinking
{
    /// <summary>True when the last of the two markers in <paramref name="prompt"/> is the opening one. False without markers (ids below zero).</summary>
    public static bool AtEndOf(IReadOnlyList<int> prompt, int open, int close)
    {
        if (open < 0 || close < 0) return false;
        for (int i = prompt.Count - 1; i >= 0; i--)
        {
            if (prompt[i] == close) return false;
            if (prompt[i] == open) return true;
        }
        return false;
    }
}
