using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.AceStep.Vae;
using OpenTail.Stingray.Diffusion.Songs;

namespace OpenTail.Stingray.Diffusion.YuE2;

/// <summary>
/// YuE2 3B: a whole song with a voice from a style and lyrics. A language model writes a score and then a word for every 25th of a second of music;
/// a second model makes sound from these words in steps, and a converter turns it into samples. Everything is in one file.
/// </summary>
public sealed class YuE2Pipeline : ISongPipeline
{
    public const int DefaultSteps = 32;

    /// <summary>The most words of a score that the model writes itself.</summary>
    private const int MostScore = 8192;

    private const string ConverterPrefix = "vae.decoder.";

    private readonly SafetensorsLoader _file;
    private readonly YuE2Tokens _words;
    private readonly IComputeBackend? _device;

    private YuE2Pipeline(SafetensorsLoader file, IComputeBackend? device) => (_file, _words, _device) = (file, YuE2Tokens.Read(file), device);

    /// <summary>Whether this is YuE2's file, by the names in it.</summary>
    public static bool IsYuE2File(string path)
    {
        if (!path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || !File.Exists(path)) return false;
        try
        {
            using var file = SafetensorsLoader.Open(path);
            return IsYuE2(file);
        }
        catch { return false; }   // empty, damaged or in use
    }

    private static bool IsYuE2(SafetensorsLoader file) =>
        file.Contains("model.diffusion_model.vae2llm.weight") && file.Contains("text_encoders.model.lm_head.weight") && file.Contains(ConverterPrefix + "layers.0.weight_v");

    /// <param name="device">Makes the sound there; the words are written on the processor.</param>
    public static YuE2Pipeline Load(string path, IComputeBackend? device = null)
    {
        var file = SafetensorsLoader.Open(path);
        try
        {
            return IsYuE2(file) ? new YuE2Pipeline(file, device) : throw new InvalidDataException($"{Path.GetFileName(path)} is not YuE2's file with everything in it.");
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
        var (before, music, score, ended) = Write(request, seed, cancel);
        if (music.Count == 0) throw new InvalidOperationException("YuE2 wrote no music for this prompt. Try another seed.");
        var latent = MakeSound(before, music, request, seed, cancel);

        request.Status?.Invoke("Converting to sound");
        var sound = AceStepOobleckDecoder.DecodeInStretches(AceStepOobleckDecoderWeights.LoadNumbered(_file, ConverterPrefix), latent, music.Count);
        return Song.FromSides(sound, score, ended);
    }

    /// <summary>The words that stand before the music, those of the music, and the score as text.</summary>
    private (int[] Before, List<int> Music, string? Score, bool Ended) Write(SongRequest request, int seed, CancellationToken cancel)
    {
        bool given = !string.IsNullOrWhiteSpace(request.GivenScore);
        // A given score has its chords in it or not; the model is told to expect them.
        var kind = given && request.Score == SongScore.None ? SongScore.Full : request.Score;
        int[] prompt = _words.Prompt(request.Style, request.Lyrics, kind);
        int[] notes = given ? _words.Encode(request.GivenScore!) : [];
        bool writes = kind != SongScore.None && !given;
        int most = Math.Max(1, (int)MathF.Round(request.MostSeconds * YuE2Tokens.FramesPerSecond));
        int room = YuE2Tokens.Context - prompt.Length - notes.Length - 2;
        if (room < 5) throw new ArgumentException("YuE2: the style, lyrics and score leave no room for music.");

        request.Status?.Invoke("Loading the language model");
        using var model = new YuE2LanguageModel(_file, Math.Min(YuE2Tokens.Context, prompt.Length + notes.Length + 2 + (writes ? MostScore : 0) + most));

        float[] scores;
        if (writes)
        {
            request.Status?.Invoke("Writing the score");
            model.Read(prompt, out scores);
            notes = [.. model.WriteScore(scores, YuE2LanguageModel.ScoreSampling, Math.Min(MostScore, room / 2), seed, Written)];
            room -= notes.Length;
            model.Read([YuE2Tokens.ScoreEnd, YuE2Tokens.MusicStart], out scores);
        }
        else
        {
            model.Read([.. prompt, .. notes, YuE2Tokens.ScoreEnd, YuE2Tokens.MusicStart], out scores);
        }

        request.Status?.Invoke("Writing the music");
        most = Math.Min(most, room);
        var music = model.WriteMusic(scores, YuE2LanguageModel.MusicSampling with { AtLeast = Math.Min(YuE2LanguageModel.MusicSampling.AtLeast, most) }, most, seed, Written);
        return ([.. prompt, .. notes, YuE2Tokens.ScoreEnd, YuE2Tokens.MusicStart], music, notes.Length > 0 ? _words.Decode(notes) : null, music.Count < most);

        void Written(int count)
        {
            cancel.ThrowIfCancellationRequested();
            if (count % 100 == 0) request.Status?.Invoke($"{count} words");
        }
    }

    /// <summary>The song's frames [channels, frames], a stretch at a time if it is long.</summary>
    private float[] MakeSound(int[] before, List<int> music, SongRequest request, int seed, CancellationToken cancel)
    {
        using var model = new YuE2SoundModel(_file, _device);
        request.Status?.Invoke(model.RunsOnDevice ? $"Making the sound on {_device!.Name}" : "Making the sound on the processor");
        const int channels = YuE2SoundModel.Channels;
        int frames = music.Count, steps = request.Steps ?? DefaultSteps;
        var noise = EulerFlowScheduler.SampleNoise(channels * frames, seed);
        var latent = new float[channels * frames];
        var stretches = YuE2Tokens.Stretches(frames, before.Length);
        for (int s = 0; s < stretches.Length; s++)
        {
            var (from, to) = stretches[s];
            int count = to - from, done = s * steps;
            var words = model.Remember([.. before, .. music.Skip(from).Take(count), YuE2Tokens.MusicEnd], count);
            var made = EulerFlowScheduler.FromLevels(Levels(steps)).Denoise(Frames(noise, frames, from, count), (x, level) =>
            {
                cancel.ThrowIfCancellationRequested();
                return model.Forward(x, count, level, words);
            }, (step, _) => request.Progress?.Invoke(done + step, stretches.Length * steps), steps: FlowSteps.Midpoint);
            for (int c = 0; c < channels; c++) made.AsSpan(c * count, count).CopyTo(latent.AsSpan(c * frames + from));
        }
        return latent;
    }

    private static float[] Frames(float[] all, int frames, int from, int count)
    {
        int channels = all.Length / frames;
        var part = new float[channels * count];
        for (int c = 0; c < channels; c++) all.AsSpan(c * frames + from, count).CopyTo(part.AsSpan(c * count));
        return part;
    }

    /// <summary>The noise level at the start of each step, equally far apart from all noise to nearly none, then 0.</summary>
    internal static float[] Levels(int steps) => [.. Enumerable.Range(0, steps).Select(i => 1f - 0.999f * i / steps), 0f];

    public void Dispose() => _file.Dispose();
}
