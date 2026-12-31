namespace OpenTail.Stingray.Engine;

/// <summary>Reusable routing and bucket buffers for one forward pass's sequential prefill layers.</summary>
internal sealed class Qwen4MoeRoutingWorkspace
{
    internal int[] TopIndices { get; private set; } = [];
    internal float[] TopWeights { get; private set; } = [];
    internal int[] Counts { get; private set; } = [];
    internal int[] Pairs { get; private set; } = [];
    internal int[] Fill { get; private set; } = [];
    internal int[] Places { get; private set; } = [];
    internal int[] Tokens { get; private set; } = [];
    internal List<int> UsedExperts { get; } = [];
    internal int MaxCount { get; private set; }

    // Pointer values are populated and used only while the caller pins its buffers.
    internal nint[] GroupOutputs { get; private set; } = [];
    internal nint[] GroupWeights { get; private set; } = [];
    internal nint[] GroupInputs { get; private set; } = [];
    internal int[] GroupLengths { get; private set; } = [];

    internal void PrepareGroups(int groups)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(groups, 1);
        int size = checked(2 * groups);
        if (GroupOutputs.Length >= size) return;
        GroupOutputs = new nint[size];
        GroupWeights = new nint[size];
        GroupInputs = new nint[size];
        GroupLengths = new int[size];
    }

    internal void Prepare(int tokens, int topK, int experts)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(tokens, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(topK, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(experts, topK);
        int pairs = checked(tokens * topK);
        if (TopIndices.Length != pairs)
        {
            TopIndices = new int[pairs];
            TopWeights = new float[pairs];
            Pairs = new int[pairs];
            Places = new int[pairs];
            Tokens = new int[pairs];
        }
        if (Counts.Length != checked(experts + 1))
        {
            Counts = new int[experts + 1];
            Fill = new int[experts + 1];
        }
    }

    internal void Bucketize(int topK)
    {
        Array.Clear(Counts);
        UsedExperts.Clear();
        MaxCount = 0;
        for (int p = 0; p < TopIndices.Length; p++) Counts[TopIndices[p] + 1]++;
        for (int x = 0; x < Counts.Length - 1; x++) Counts[x + 1] += Counts[x];
        Counts.CopyTo(Fill, 0);
        for (int p = 0; p < TopIndices.Length; p++) Pairs[Fill[TopIndices[p]]++] = p;
        for (int x = 0; x < Counts.Length - 1; x++)
        {
            int count = Counts[x + 1] - Counts[x];
            if (count == 0) continue;
            UsedExperts.Add(x);
            MaxCount = Math.Max(MaxCount, count);
        }
        for (int q = 0; q < Pairs.Length; q++)
        {
            Places[Pairs[q]] = q;
            Tokens[q] = Pairs[q] / topK;
        }
    }
}
