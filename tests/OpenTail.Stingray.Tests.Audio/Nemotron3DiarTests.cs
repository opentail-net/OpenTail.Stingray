using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Nemotron3Diar;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Nemotron 3 Diarization against the audio.cpp reference, one stage at a time (spectrogram, first layer, the network on the
/// reference's own packed windows, the speaker memory fed with the reference's own chances), then the whole recording.
/// Needs <c>STINGRAY_RUN_HEAVY_TESTS=1</c>, the GGUF (<c>NEMOTRON_DIAR_GGUF</c>, or a file under <c>models/</c>) and the
/// reference folder (<c>NEMOTRON_DIAR_REF</c>: the stage dumps, windows.i64, turns.json, READY) and the recording (<c>NEMOTRON_DIAR_WAV</c>, default meeting.wav in the reference folder). Without them
/// each test is skipped and reports it. <c>NEMOTRON_DIAR_OUT</c>, when set, receives this port's turns as JSON.
/// </summary>
public sealed class Nemotron3DiarTests : HeavyTestBase
{
    private const int Bins = 128;
    private const int Factor = 8;
    private const int Hidden = 512;
    private const int Speakers = 8;
    private const int Upsample = 8;
    private const int Window = 9;
    private const float MinCosine = 0.999F;

    private static (string Gguf, string Reference) Inputs()
    {
        string gguf = Environment.GetEnvironmentVariable("NEMOTRON_DIAR_GGUF")
            ?? AudioTestPaths.FindRepoOrModel("models/_models/stt/nemotron-3-diarization/nemotron-3-diarization-bf16.gguf")
            ?? "";
        string reference = Environment.GetEnvironmentVariable("NEMOTRON_DIAR_REF") ?? "";
        Assert.SkipUnless(
            File.Exists(gguf) && File.Exists(Path.Combine(reference, "READY")),
            "Set NEMOTRON_DIAR_GGUF and NEMOTRON_DIAR_REF (the reference folder with READY).");
        return (gguf, reference);
    }

    /// <summary>The 644 s recording: NEMOTRON_DIAR_WAV, or meeting.wav in the reference folder.</summary>
    private static string Recording(string reference)
    {
        string path = Environment.GetEnvironmentVariable("NEMOTRON_DIAR_WAV") ?? Path.Combine(reference, "meeting.wav");
        Assert.SkipUnless(File.Exists(path), "Set NEMOTRON_DIAR_WAV to the meeting.wav recording.");
        return path;
    }

    private static float[] ReadFloats(string dir, string name) =>
        MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(dir, name))).ToArray();

    private static long[] ReadWindows(string dir)
    {
        var bytes = File.ReadAllBytes(Path.Combine(dir, "windows.i64"));
        return MemoryMarshal.Cast<byte, long>(bytes).ToArray();
    }

    /// <summary>Cosine, relative error and largest difference, printed with the stage name.</summary>
    private static (double Cosine, double Relative, float MaxAbs) Report(string stage, ReadOnlySpan<float> ours, ReadOnlySpan<float> reference)
    {
        Assert.Equal(reference.Length, ours.Length);
        double dot = 0, normOurs = 0, normRef = 0, diff = 0;
        float maxAbs = 0F;
        int maxAt = 0;
        float refMin = float.MaxValue, refMax = float.MinValue;
        double refSum = 0;
        for (int i = 0; i < ours.Length; i++)
        {
            double a = ours[i], b = reference[i], d = a - b;
            dot += a * b;
            normOurs += a * a;
            normRef += b * b;
            diff += d * d;
            refSum += b;
            refMin = Math.Min(refMin, reference[i]);
            refMax = Math.Max(refMax, reference[i]);
            if (MathF.Abs(ours[i] - reference[i]) > maxAbs) { maxAbs = MathF.Abs(ours[i] - reference[i]); maxAt = i; }
        }
        double cosine = dot / (Math.Sqrt(normOurs) * Math.Sqrt(normRef));
        double relative = Math.Sqrt(diff) / Math.Sqrt(normRef);
        Console.WriteLine(
            $"[{stage}] n={ours.Length} cosine={cosine:F6} relative={relative:E3} maxAbs={maxAbs:E3} at={maxAt} " +
            $"ref min={refMin:F4} max={refMax:F4} mean={refSum / ours.Length:F4}");
        return (cosine, relative, maxAbs);
    }

    private static void AssertStage(string stage, ReadOnlySpan<float> ours, ReadOnlySpan<float> reference)
    {
        var (cosine, _, _) = Report(stage, ours, reference);
        Assert.True(cosine >= MinCosine, $"{stage}: cosine {cosine:F6} is below {MinCosine}");
    }

    [Fact]
    public void Stage1_StackedSpectrogramMatchesReference()
    {
        var (gguf, reference) = Inputs();
        using var pipeline = Nemotron3DiarPipeline.Load(gguf);
        var (samples, rate, channels) = WavReader.ReadWav(Recording(reference));
        Assert.Equal(16000, rate);
        Assert.Equal(1, channels);

        AssertStage("stacked", pipeline.Stacked(samples), ReadFloats(reference, "stacked.f32"));
    }

    [Fact]
    public void Stage2_FirstLayerMatchesReference()
    {
        var (gguf, reference) = Inputs();
        using var weights = Nemotron3DiarWeights.Load(gguf);
        var network = new Nemotron3DiarNetwork(weights);
        float[] stacked = ReadFloats(reference, "stacked.f32");
        float[] embeddings = network.Embed(stacked, stacked.Length / (Bins * Factor));
        AssertStage("embeddings", embeddings, ReadFloats(reference, "embeddings.f32"));
    }

    [Fact]
    public void Stage3_NetworkMatchesReferenceWindowByWindow()
    {
        var (gguf, reference) = Inputs();
        using var weights = Nemotron3DiarWeights.Load(gguf);
        var network = new Nemotron3DiarNetwork(weights);
        float[] packed = ReadFloats(reference, "packed.f32");
        float[] probabilities = ReadFloats(reference, "probabilities.f32");
        long[] windows = ReadWindows(reference);
        int count = windows.Length / Window;

        int packedOffset = 0, probabilityOffset = 0;
        double worst = 1.0;
        for (int w = 0; w < count; w++)
        {
            int length = (int)windows[w * Window + 6];
            int packedCount = length * Hidden;
            int probabilityCount = length * Upsample * Speakers;
            float[] ours = network.Probabilities(packed[packedOffset..(packedOffset + packedCount)], length);
            var (cosine, _, _) = Report($"probabilities window {w}", ours, probabilities.AsSpan(probabilityOffset, probabilityCount));
            worst = Math.Min(worst, cosine);
            packedOffset += packedCount;
            probabilityOffset += probabilityCount;
        }
        Console.WriteLine($"[probabilities] {count} windows, worst cosine {worst:F6}");
        Assert.True(worst >= MinCosine, $"worst window cosine {worst:F6} is below {MinCosine}");
    }

    [Fact]
    public void Stage4_SpeakerMemoryMatchesReferenceCacheGivenRecordedChances()
    {
        var (gguf, reference) = Inputs();
        using var weights = Nemotron3DiarWeights.Load(gguf);
        float[] packed = ReadFloats(reference, "packed.f32");
        float[] probabilities = ReadFloats(reference, "probabilities.f32");
        float[] cache = ReadFloats(reference, "cache.f32");
        long[] windows = ReadWindows(reference);
        int count = windows.Length / Window;

        var memory = new Nemotron3DiarSpeakerMemory(
            weights.Config.Streaming.ForVeryHighProfile(), Speakers, Hidden, weights.SilenceEmbedding);
        int packedOffset = 0, probabilityOffset = 0, cacheOffset = 0;
        for (int w = 0; w < count; w++)
        {
            int oldCache = (int)windows[w * Window];
            int oldFifo = (int)windows[w * Window + 1];
            int chunk = (int)windows[w * Window + 2];
            int left = (int)windows[w * Window + 3];
            int right = (int)windows[w * Window + 5];
            int length = (int)windows[w * Window + 6];
            int cacheAfter = (int)windows[w * Window + 7];
            int fifoAfter = (int)windows[w * Window + 8];

            // The reference's activity per encoder frame is the mean of the eight 10 ms rows under it.
            var probs = probabilities.AsSpan(probabilityOffset, length * Upsample * Speakers);
            var perFrame = new float[length * Speakers];
            for (int frame = 0; frame < length; frame++)
                for (int sub = 0; sub < Upsample; sub++)
                    for (int s = 0; s < Speakers; s++)
                        perFrame[frame * Speakers + s] += probs[(frame * Upsample + sub) * Speakers + s] / Upsample;

            var chunkEmbeddings = packed.AsSpan(packedOffset + (oldCache + oldFifo) * Hidden, chunk * Hidden);
            memory.Update(chunkEmbeddings, chunk, perFrame, left, right);

            Assert.Equal(cacheAfter, memory.CacheFrames);
            Assert.Equal(fifoAfter, memory.FifoFrames);
            var expected = cache.AsSpan(cacheOffset, cacheAfter * Hidden);
            var actual = memory.CacheEmbeddings;
            int mismatches = 0, firstRow = -1;
            for (int i = 0; i < expected.Length; i++)
                if (actual[i] != expected[i])
                {
                    mismatches++;
                    if (firstRow < 0) firstRow = i / Hidden;
                }
            Assert.True(mismatches == 0, $"window {w}: {mismatches} cache values differ, first in cache row {firstRow}");

            packedOffset += length * Hidden;
            probabilityOffset += length * Upsample * Speakers;
            cacheOffset += cacheAfter * Hidden;
        }
        Console.WriteLine($"[speaker memory] {count} windows, cache identical to the reference after every window");
    }

    [Fact]
    public void Stage5_WholeRecordingActivityMatchesReference()
    {
        var (gguf, reference) = Inputs();
        using var pipeline = Nemotron3DiarPipeline.Load(gguf);
        var (samples, _, _) = WavReader.ReadWav(Recording(reference));
        float[] activity = pipeline.Activity(samples);

        // The reference's own timeline: the central 10 ms rows of every window, in order.
        float[] probabilities = ReadFloats(reference, "probabilities.f32");
        long[] windows = ReadWindows(reference);
        var timeline = new List<float>();
        int offset = 0;
        for (int w = 0; w < windows.Length / Window; w++)
        {
            int oldCache = (int)windows[w * Window], oldFifo = (int)windows[w * Window + 1];
            int left = (int)windows[w * Window + 3], central = (int)windows[w * Window + 4];
            int length = (int)windows[w * Window + 6];
            int start = offset + (oldCache + oldFifo + left) * Upsample * Speakers;
            timeline.AddRange(probabilities.AsSpan(start, central * Upsample * Speakers).ToArray());
            offset += length * Upsample * Speakers;
        }
        float[] referenceTimeline = timeline.ToArray();
        AssertStage("activity", activity, referenceTimeline.AsSpan(0, activity.Length));
    }

    [Fact]
    public void Stage6_WholeRecordingTurnsMatchReference()
    {
        var (gguf, reference) = Inputs();
        using var pipeline = Nemotron3DiarPipeline.Load(gguf);
        var (samples, _, _) = WavReader.ReadWav(Recording(reference));
        var turns = pipeline.Diarize(samples, 16000);

        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(reference, "turns.json")));
        var expected = document.RootElement.EnumerateArray().Select(turn => (
            Speaker: turn.GetProperty("speaker_id").GetString()!,
            Start: turn.GetProperty("start_sample").GetInt64(),
            End: turn.GetProperty("end_sample").GetInt64())).ToList();
        var ours = turns.Select(turn => (
            Speaker: "speaker_" + turn.Speaker,
            Start: turn.Start.Ticks / 100_000 * 160,
            End: turn.End.Ticks / 100_000 * 160)).ToList();

        string outPath = Environment.GetEnvironmentVariable("NEMOTRON_DIAR_OUT") ?? "";
        if (outPath.Length > 0) File.WriteAllText(outPath, TurnsJson(ours));

        // A chance close to one half falls on either side with the last bits, so the turns are compared by the time they cover.
        HashSet<(string, long)> a = Covered(ours), b = Covered(expected);
        int both = a.Count(b.Contains);
        double overlap = 2.0 * both / (a.Count + b.Count);
        Console.WriteLine($"[turns] ours {ours.Count}, reference {expected.Count}, time in common {overlap:P2}");
        Assert.True(overlap >= 0.98, $"only {overlap:P2} of the speaking time is the same");
    }

    /// <summary>Every 10 ms in which someone speaks, with who.</summary>
    private static HashSet<(string, long)> Covered(List<(string Speaker, long Start, long End)> turns) =>
        [.. turns.SelectMany(turn => Enumerable.Range(0, (int)((turn.End - turn.Start) / 160)).Select(i => (turn.Speaker, turn.Start / 160 + i)))];

    private static string TurnsJson(List<(string Speaker, long Start, long End)> turns)
    {
        var text = new StringBuilder("[");
        for (int i = 0; i < turns.Count; i++)
        {
            if (i > 0) text.Append(',');
            text.Append($"{{\"start_sample\":{turns[i].Start},\"end_sample\":{turns[i].End},\"speaker_id\":\"{turns[i].Speaker}\"}}");
        }
        return text.Append(']').ToString();
    }
}
