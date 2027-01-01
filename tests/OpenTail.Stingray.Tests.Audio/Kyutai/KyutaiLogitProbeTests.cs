using OpenTail.Stingray.Audio.Kyutai;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>Logit-distribution probe on the real LM and depformer (prints only; needs STINGRAY_RUN_KYUTAI_E2E=1).</summary>
public sealed class KyutaiLogitProbeTests
{
    private static (double Entropy, int Top, float TopP) Stats(float[] logits, float temp)
    {
        float max = logits.Max();
        double sum = 0; var p = new double[logits.Length];
        for (int i = 0; i < logits.Length; i++) { p[i] = Math.Exp((logits[i] - max) / temp); sum += p[i]; }
        double ent = 0; int top = 0;
        for (int i = 0; i < p.Length; i++) { p[i] /= sum; if (p[i] > 0) ent -= p[i] * Math.Log(p[i]); if (p[i] > p[top]) top = i; }
        return (ent, top, (float)p[top]);
    }

    [Fact]
    public void Probe_FirstSteps()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_KYUTAI_E2E") == "1", "set STINGRAY_RUN_KYUTAI_E2E=1.");
        string dir = Environment.GetEnvironmentVariable("STINGRAY_KYUTAI_DIR") ?? @"F:\_models\tts\kyutai-tts-1.6b-en_fr";
        using var loader = SafetensorsLoader.Open(Path.Combine(dir, "dsm_tts_1e68beda@240.safetensors"));
        var lm = KyutaiLm.Load(loader.ReadF32, loader.Contains);
        var dep = KyutaiDepformer.Load(loader.ReadF32, loader.Contains);
        string voice = Path.Combine(dir, "voices", "ex01-ex02_default_001_channel1_168s.wav.1e68beda@240.safetensors");
        float[] vf = KyutaiTtsPipeline.LoadVoiceFrames(voice, out int n);
        var cross = lm.PrepareCrossSource(vf, n);
        float[] cond = lm.ConditionSum(2);
        var st = lm.NewState(64);
        int[] audio = new int[32]; Array.Fill(audio, -1);
        for (int s = 0; s < 3; s++)
        {
            int text = s == 0 ? 8000 : 0;   // step 0: initial text token; then a new-word token
            var (hidden, logits) = lm.Step(text, audio, cond, cross, st);
            var (e, top, pTop) = Stats(logits, 0.6f);
            Console.WriteLine($"[KY-PROBE] LM step {s}: text entropy={e:F3} (uniform {Math.Log(8000):F3}) argmax={top} p(argmax)={pTop:F3}; hidden rms={Math.Sqrt(hidden.Sum(h => (double)h * h) / hidden.Length):F3}");
            var fs = dep.NewFrame();
            float[] dl = dep.Logits(0, text, hidden, fs);
            var (de, dtop, dp) = Stats(dl, 0.6f);
            Console.WriteLine($"[KY-PROBE] depformer cb0: entropy={de:F3} (uniform {Math.Log(2048):F3}) argmax={dtop} p={dp:F3}");
        }
        {
            var (h0, _) = lm.Step(8000, audio, cond, cross, lm.NewState(4));
            float[] logitsA = dep.Logits(0, 0, h0, dep.NewFrame());
            float[] h2 = h0.Select(v => v * 5f).ToArray();
            float[] logitsB = dep.Logits(0, 0, h2, dep.NewFrame());
            float spreadA = (float)Math.Sqrt(logitsA.Select(v => (double)(v - logitsA.Average())).Sum(d => d * d) / logitsA.Length);
            float diff = 0; for (int i = 0; i < logitsA.Length; i++) diff = MathF.Max(diff, MathF.Abs(logitsA[i] - logitsB[i]));
            Console.WriteLine($"[KY-PROBE] depformer logits std={spreadA:E3} max|A-B| when hidden x5 = {diff:E3}; max logit={logitsA.Max():F4} min={logitsA.Min():F4}");
        }
        {
            var (hs, _) = lm.Step(8000, audio, cond, cross, lm.NewState(4));
            foreach (float scale in new[] { 1f, 25f, 100f })
            {
                float[] hsc = hs.Select(v => v * scale).ToArray();
                float[] lgs = dep.Logits(0, 0, hsc, dep.NewFrame());
                var (ent, top, p) = Stats(lgs, 0.6f);
                double sd = Math.Sqrt(lgs.Sum(v => (double)(v - lgs.Average()) * (v - lgs.Average())) / lgs.Length);
                Console.WriteLine($"[KY-PROBE] hidden x{scale}: logits std={sd:F3} entropy={ent:F3} (uniform {Math.Log(2048):F3}) argmax={top} p={p:F3}");
            }
        }
        float[] sumCond = cond;
        Console.WriteLine($"[KY-PROBE] condition sum rms={Math.Sqrt(sumCond.Sum(c => (double)c * c) / sumCond.Length):F3}; cross src frames={cross.Layers[0].Count}");
    }
}
