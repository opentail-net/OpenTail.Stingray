using static OpenTail.Stingray.Audio.Zonos.ZonosWeights;

namespace OpenTail.Stingray.Audio.Zonos;

/// <summary>ZONOS3's feed-forward: for each row the two of 64 experts that its router likes best, each a SwiGLU over 256 values.</summary>
internal static class ZonosExperts
{
    private const int HiddenPieces = 8, OutputPieces = 4;

    public static void Run(Mixture w, float[] x, float[] y, int rows, ZonosBackbone.Room room)
    {
        ZonosBackbone.ForRows(rows, r =>
        {
            Span<float> normed = stackalloc float[Dim], scores = room.Router.AsSpan(r * Experts, Experts);
            ZonosBackbone.Normalise(x.AsSpan(r * Dim, Dim), normed, w.RouterNorm);
            for (int e = 0; e < Experts; e++) scores[e] = TensorPrimitives.Dot(w.Router.AsSpan(e * Dim, Dim), normed);
            Choose(scores, w.RouterBias, room.Chosen.AsSpan(r * ExpertsUsed, ExpertsUsed), room.Shares.AsSpan(r * ExpertsUsed, ExpertsUsed));
        });
        w.Down.ApplyRows(x, room.Latents, rows);
        int jobs = rows * ExpertsUsed;
        SimdKernels.ParallelForCapped(0, jobs * HiddenPieces, i => Hidden(w, room, i));
        SimdKernels.ParallelForCapped(0, jobs * OutputPieces, i => Output(w, room, i));
        for (int j = 0; j < jobs; j++)
        {
            Span<float> thought = room.Thoughts.AsSpan(j * Latent, Latent), row = room.Latents.AsSpan(j / ExpertsUsed * Latent, Latent);
            if (j % ExpertsUsed == 0) TensorPrimitives.Multiply(thought, room.Shares[j], row);
            else TensorPrimitives.MultiplyAdd(thought, room.Shares[j], row, row);
        }
        w.Up.ApplyRows(room.Latents, y, rows);
    }

    /// <summary>The experts are ranked by their score less their bias, which keeps them equally busy in training; their shares come from the scores alone.</summary>
    internal static void Choose(ReadOnlySpan<float> scores, ReadOnlySpan<float> bias, Span<int> experts, Span<float> shares)
    {
        for (int n = 0; n < experts.Length; n++)
        {
            int best = -1;
            for (int e = 0; e < scores.Length; e++)
                if (!experts[..n].Contains(e) && (best < 0 || scores[e] - bias[e] > scores[best] - bias[best])) best = e;
            (experts[n], shares[n]) = (best, scores[best]);
        }
        RowKernels.SoftmaxInPlace(shares);
    }

    private static unsafe void Hidden(Mixture w, ZonosBackbone.Room room, int piece)
    {
        const int rowBytes = Latent / 32 * 18, size = ExpertWidth / HiddenPieces;
        int job = piece / HiddenPieces, from = piece % HiddenPieces * size;
        Span<float> gates = stackalloc float[size], ups = room.Hidden.AsSpan(job * ExpertWidth + from, size);
        long first = ((long)room.Chosen[job] * ExpertWidth + from) * rowBytes;
        fixed (byte* gate = w.ExpertGate.Stored, up = w.ExpertUp.Stored)
        fixed (float* x = &room.Latents[job / ExpertsUsed * Latent])
            for (int i = 0; i < size; i++)
            {
                gates[i] = SimdKernels.DotQ4_0(gate + first + i * rowBytes, x, Latent);
                ups[i] = SimdKernels.DotQ4_0(up + first + i * rowBytes, x, Latent);
            }
        DenseKernels.SiluInPlace(gates);
        TensorPrimitives.Multiply(ups, gates, ups);
    }

    private static unsafe void Output(Mixture w, ZonosBackbone.Room room, int piece)
    {
        const int rowBytes = ExpertWidth / 32 * 18, size = Latent / OutputPieces;
        int job = piece / OutputPieces, from = piece % OutputPieces * size;
        long first = ((long)room.Chosen[job] * Latent + from) * rowBytes;
        fixed (byte* down = w.ExpertDown.Stored)
        fixed (float* x = &room.Hidden[job * ExpertWidth])
            for (int i = 0; i < size; i++) room.Thoughts[job * Latent + from + i] = SimdKernels.DotQ4_0(down + first + i * rowBytes, x, ExpertWidth);
    }
}
