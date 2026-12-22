using System.Linq;
using OpenTail.Stingray.Audio.Dia;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Dia;

/// <summary>
/// Measurements of the real Dia network, printed to the test output, kept as evidence for the open defect (see
/// docs/reference/tts-uncovered-candidates.md). They run only when <c>STINGRAY_RUN_DIA_REAL=1</c> is set and the checkpoint
/// is present; otherwise each one skips visibly.
/// <para>
/// What was measured on 2026-12-18: the text changes the conditional logits; the self-attention cache is used; the
/// EOS logit sits about 12 below the best channel-0 logit on average, and EOS never becomes the argmax over 200 sampled
/// frames. The network matches the reference line by line, so the defect is not yet located.
/// </para>
/// </summary>
public sealed class DiaDiagnosticTests
{
    private static DiaNetwork LoadNetwork()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_DIA_REAL") == "1",
            "set STINGRAY_RUN_DIA_REAL=1 to run the Dia diagnostics against the real checkpoint.");
        string dir = Environment.GetEnvironmentVariable("STINGRAY_TEST_DIA_DIR") ?? @"F:\_models\tts\dia-1.6b-0626";
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "model.safetensors.index.json")), "Dia checkpoint folder not found.");
        var loader = SafetensorsLoader.OpenDirectory(dir);
        // The loader stays open for the test process; the OS releases it on exit.
        return new DiaNetwork(loader.ReadF32, loader.Contains);
    }

    [Fact]
    public void Measure_TextSensitivityAndCacheUse()
    {
        DiaNetwork net = LoadNetwork();
        int[] idsA = DiaTokenizer.Encode("[S1] Hello there, this is a short test of speech synthesis.");
        int[] idsB = DiaTokenizer.Encode("[S1] Qzvk wmp ruy fjt gab nnd lox ihe.");
        var crossA = net.PrecomputeCross(net.EncodeText(idsA), idsA.Length);
        var crossB = net.PrecomputeCross(net.EncodeText(idsB), idsB.Length);

        int[] bos = new int[9];
        Array.Fill(bos, DiaArchitecture.BosToken);
        float[] logitsA = net.DecodeStep(bos, 0, net.NewDecodeState(4, crossA));
        float[] logitsB = net.DecodeStep(bos, 0, net.NewDecodeState(4, crossB));
        float textDiff = 0;
        for (int i = 9252; i < 2 * 9252; i++)
            textDiff = MathF.Max(textDiff, MathF.Abs(logitsA[i] - logitsB[i]));
        Console.WriteLine($"[DIA-DIAG] max |conditional logit difference| between two texts = {textDiff:F4}");

        // Cache use: the same step-1 frame after two different step-0 frames must give different logits.
        int[] other = new int[9];
        Array.Fill(other, 300);
        var s1 = net.NewDecodeState(4, crossA);
        var s2 = net.NewDecodeState(4, crossA);
        net.DecodeStep(bos, 0, s1);
        net.DecodeStep(other, 0, s2);
        float[] h1 = net.DecodeStep(bos, 1, s1);
        float[] h2 = net.DecodeStep(bos, 1, s2);
        float historyDiff = 0;
        for (int i = 0; i < h1.Length; i++)
            historyDiff = MathF.Max(historyDiff, MathF.Abs(h1[i] - h2[i]));
        Console.WriteLine($"[DIA-DIAG] max |logit difference| from a different step-0 frame = {historyDiff:F4}");

        Assert.True(textDiff > 0f, "text does not change the conditional logits");
        Assert.True(historyDiff > 0f, "step-1 logits ignore the step-0 history");
    }

    [Fact]
    public void Measure_SampledTrajectoryAndEosRank()
    {
        DiaNetwork net = LoadNetwork();
        int[] ids = DiaTokenizer.Encode("[S1] Hello there, this is a short test of speech synthesis.");
        var cross = net.PrecomputeCross(net.EncodeText(ids), ids.Length);
        const int frames = 200;
        var state = net.NewDecodeState(frames + 1, cross);
        var rng = new Random(1);
        int[] frame = new int[9];
        Array.Fill(frame, DiaArchitecture.BosToken);

        var ch0 = new List<int>();
        double eosGap = 0;
        int eosTop = 0;
        for (int step = 0; step < frames; step++)
        {
            float[] lg = net.DecodeStep(frame, step, state);
            float best = float.NegativeInfinity;
            for (int v = 0; v < DiaArchitecture.EosToken; v++)
                best = MathF.Max(best, lg[9252 + v]);
            float eos = lg[9252 + DiaArchitecture.EosToken];
            eosGap += eos - best;
            if (eos > best) eosTop++;

            frame = DiaSampler.SampleFrame(lg, rng, 3f, 1.2f, 0.95f, 45);
            ch0.Add(frame[0]);
        }
        Console.WriteLine($"[DIA-DIAG] channel 0: EOS logit minus best audio logit, mean over {frames} frames = {eosGap / frames:F2}; EOS was the argmax in {eosTop} frames");
        Console.WriteLine($"[DIA-DIAG] channel 0: {ch0.Distinct().Count()} distinct tokens in {frames} frames; first 40: {string.Join(" ", ch0.Take(40))}");
    }
}
