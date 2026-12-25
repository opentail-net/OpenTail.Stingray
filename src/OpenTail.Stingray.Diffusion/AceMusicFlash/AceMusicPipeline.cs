using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Songs;

namespace OpenTail.Stingray.Diffusion.AceMusicFlash;

/// <summary>
/// ACE-Music V1 Flash: a whole song with a voice from a style and lyrics. A language model writes a plan, a score and then a word for every 25th of a second;
/// a second model makes sound from these in a few steps, and a converter turns it into samples. Everything is in one file as audio.cpp packs it.
/// </summary>
public sealed class AceMusicPipeline : ISongPipeline
{
    public const int DefaultSteps = 15;

    private const int MostPlan = 1024, MostScore = 8192, Attempts = 5;

    private readonly GgufModel _file;
    private readonly PackedAudioWeights _weights;
    private readonly AceMusicWords _words;

    private readonly IComputeBackend? _device;

    private AceMusicPipeline(GgufModel file, IComputeBackend? device) => (_file, _device, _weights, _words) = (file, device, new PackedAudioWeights(file, ""), new AceMusicWords(file));

    /// <summary>Whether this is ACE-Music's packed file, by what it says about itself.</summary>
    public static bool IsAceMusicFile(string path)
    {
        if (!path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || !File.Exists(path)) return false;
        try
        {
            using var file = GgufModel.Open(path);
            return IsAceMusic(file);
        }
        catch { return false; }   // empty, damaged or in use
    }

    private static bool IsAceMusic(GgufModel file) => file.Metadata.TryGetValue("audiocpp.model_spec.family", out var family) && family is "ace_music";

    /// <param name="device">Converts to sound there; the rest runs on the processor.</param>
    public static AceMusicPipeline Load(string path, IComputeBackend? device = null)
    {
        var file = GgufModel.Open(path);
        try
        {
            return IsAceMusic(file) ? new AceMusicPipeline(file, device) : throw new InvalidDataException($"{Path.GetFileName(path)} is not ACE-Music's packed file.");
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    public Song Generate(SongRequest request, CancellationToken cancel = default)
    {
        int seed = request.Seed >= 0 ? request.Seed : Random.Shared.Next();
        int most = Math.Max(1, (int)(request.MostSeconds * AceMusicWords.FramesPerSecond));
        var (plan, score, music) = Write(request, most, seed, cancel);
        if (music.Count == 0) throw new InvalidOperationException("ACE-Music wrote no music for this prompt. Try another seed.");
        var frames = MakeSound(request, plan, music, seed, cancel);

        request.Status?.Invoke("Converting to sound");
        using var decoder = new AceMusicDecoder(_weights, _device);
        var sound = decoder.Decode(frames, (_, _) => cancel.ThrowIfCancellationRequested());
        return Song.FromSides(sound, score, music.Count < most);
    }

    private (Dictionary<string, string> Plan, string? Score, List<int> Music) Write(SongRequest request, int most, int seed, CancellationToken cancel)
    {
        bool given = !string.IsNullOrWhiteSpace(request.GivenScore), scored = given || request.Score != SongScore.None;
        string chat = AceMusicWords.Chat(request.Style, request.Lyrics, scored);
        using var model = new AceMusicLanguageModel(_weights);

        request.Status?.Invoke("Writing the plan");
        string plan = "";
        Dictionary<string, string>? entries = null;
        for (int attempt = 0; entries is null && attempt < Attempts; attempt++)
        {
            string Planned(string text) => text + _words.Decode(model.Write(_words.Encode(chat + text), AceMusicLanguageModel.PlanSampling, 0, AceMusicWords.MusicStart, MostPlan,
                seed + attempt * 1_000_003, made => made[^1] == AceMusicWords.PlanEnd, Written));
            plan = Planned("");
            // The model guesses a length. It writes again from there, after the one that was asked for.
            if (AceMusicWords.Entries(plan) is not null && AceMusicWords.UpToDuration(plan, request.MostSeconds) is { } start) plan = Planned(start);
            entries = AceMusicWords.Entries(plan);
        }
        if (entries is null) throw new InvalidOperationException("ACE-Music did not finish its plan. Try another seed.");

        string before = chat + plan;
        string? score = given ? request.GivenScore : null;
        if (scored && !given)
        {
            request.Status?.Invoke("Writing the score");
            score = _words.Decode(model.Write(_words.Encode(before + AceMusicWords.ScoreStart), AceMusicLanguageModel.ScoreSampling, 0, AceMusicWords.TextWords, MostScore, seed,
                made => _words.Decode(made.TakeLast(8)).Contains(AceMusicWords.ScoreEnd, StringComparison.Ordinal), Written));
            score = AceMusicWords.WholeBars(score);
        }
        if (score is { Length: > 0 }) before += AceMusicWords.ScoreStart + score + AceMusicWords.ScoreEnd;
        else if (scored) before = AceMusicWords.Chat(request.Style, request.Lyrics, withScore: false) + plan;

        request.Status?.Invoke("Writing the music");
        var music = model.Write(_words.Encode(before + "\n\n"), AceMusicLanguageModel.MusicSampling, AceMusicWords.MusicStart, AceMusicWords.Codes, most, seed + 1, written: Written);
        return (entries, score is { Length: > 0 } ? score : null, music);

        void Written(int count)
        {
            cancel.ThrowIfCancellationRequested();
            if (count % 100 == 0) request.Status?.Invoke($"{count} words");
        }
    }

    /// <summary>The song's frames [channels, frames].</summary>
    private float[] MakeSound(SongRequest request, Dictionary<string, string> plan, List<int> music, int seed, CancellationToken cancel)
    {
        request.Status?.Invoke("Making the sound on the processor");
        using var model = new AceMusicSoundModel(_weights);
        var song = model.Prepare(_words.EncodeForSound(AceMusicWords.Description(plan, request.Style, request.MostSeconds)), _words.EncodeForSound(AceMusicWords.Lyrics(plan, request.Lyrics)),
            [.. music.Select(word => word - AceMusicWords.MusicStart)]);
        return EulerFlowScheduler.FromLevels(Levels(request.Steps ?? DefaultSteps)).Denoise(EulerFlowScheduler.SampleNoise(AceMusicSoundModel.Channels * music.Count, seed), (x, level) =>
        {
            cancel.ThrowIfCancellationRequested();
            return model.Forward(x, level, song);
        }, request.Progress, steps: FlowSteps.Adams);
    }

    /// <summary>The noise level at the start of each step, from all noise on, in thousandths, and 0 at the end.</summary>
    internal static float[] Levels(int steps) => [.. Enumerable.Range(0, steps + 1).Select(i => (1000 - i * 1000 / steps) / 1000f)];

    public void Dispose()
    {
        _weights.Dispose();
        _file.Dispose();
    }
}
