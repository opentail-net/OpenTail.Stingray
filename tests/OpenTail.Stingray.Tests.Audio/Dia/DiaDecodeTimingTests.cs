using System.Diagnostics;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Dia;

namespace OpenTail.Stingray.Tests.Audio.Dia;

/// <summary>
/// Opt-in decode timing on the real Dia checkpoint: the float32 decoder against the Q8_0 decoder, in interleaved rounds
/// (F32, Q8, F32, Q8, ...). Each side is loaded on its own, so only one decoder is resident at a time. A round encodes the
/// model-card dialogue, then times <see cref="Steps"/> calls of <see cref="DiaNetwork.DecodeStep"/> with a fixed, seeded token
/// sequence. The first step is reported apart: the float32 path packs each weight array on first use. Skips unless
/// <c>STINGRAY_RUN_DIA_REAL=1</c>, and skips visibly when the checkpoint is absent. Prints one <c>DIA_TIMING</c> line per run.
/// </summary>
public sealed class DiaDecodeTimingTests
{
    private const int Steps = 300;
    private const int Rounds = 3;
    private const string Dialogue = "[S1] Dia is an open weights text to dialogue model. [S2] You get full control over scripts and voices. " +
                                    "[S1] Wow. Amazing. (laughs) [S2] Try it now on Git hub or Hugging Face.";

    [Fact]
    public void DecodeStep_Q8AndF32_InterleavedRounds()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_DIA_REAL") == "1", "set STINGRAY_RUN_DIA_REAL=1 to time the real Dia decoder (several minutes).");
        string dir = Environment.GetEnvironmentVariable("STINGRAY_TEST_DIA_DIR") ?? @"F:\_models\tts\dia-1.6b-0626";
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "model.safetensors.index.json")), $"Dia checkpoint folder not found: {dir}");

        int[] ids = DiaTokenizer.Encode(Dialogue);
        var rng = new Random(1);
        int[][] tokens = new int[Steps][];
        for (int s = 0; s < Steps; s++)
        {
            tokens[s] = new int[DiaArchitecture.Channels];
            for (int c = 0; c < tokens[s].Length; c++) tokens[s][c] = rng.Next(DiaArchitecture.AudioVocab - 4);
        }

        for (int round = 1; round <= Rounds; round++)
        {
            RunOnce(dir, ids, tokens, quantizeDecoderQ8: false, round);
            RunOnce(dir, ids, tokens, quantizeDecoderQ8: true, round);
        }
    }

    private static void RunOnce(string dir, int[] ids, int[][] tokens, bool quantizeDecoderQ8, int round)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();

        long t0 = Stopwatch.GetTimestamp();
        using SafetensorsLoader loader = SafetensorsLoader.OpenDirectory(dir);
        var net = new DiaNetwork(loader.ReadF32, loader.Contains, quantizeDecoderQ8);
        double loadMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;

        float[][] enc = net.EncodeText(ids);
        DiaNetwork.CrossCache cross = net.PrecomputeCross(enc, ids.Length);
        DiaNetwork.DecodeState state = net.NewDecodeState(Steps, cross);

        var stepMs = new double[Steps];
        for (int s = 0; s < Steps; s++)
        {
            long ts = Stopwatch.GetTimestamp();
            float[] logits = net.DecodeStep(tokens[s], s, state);
            stepMs[s] = Stopwatch.GetElapsedTime(ts).TotalMilliseconds;
            if (!float.IsFinite(logits[0]) || !float.IsFinite(logits[^1]))
                throw new InvalidOperationException($"non-finite logits at step {s}");
        }

        double steady = 0;
        for (int s = 1; s < Steps; s++) steady += stepMs[s];
        steady /= Steps - 1;
        Console.WriteLine($"DIA_TIMING round={round} decoder={(quantizeDecoderQ8 ? "Q8" : "F32")} load_ms={loadMs:F0} " +
                          $"first_step_ms={stepMs[0]:F1} steady_ms_per_frame={steady:F2} steps={Steps}");
    }
}
