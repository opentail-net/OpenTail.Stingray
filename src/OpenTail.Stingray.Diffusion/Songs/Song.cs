using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.AceMusicFlash;
using OpenTail.Stingray.Diffusion.YuE2;

namespace OpenTail.Stingray.Diffusion.Songs;

/// <summary>What a song model writes before the music: nothing, or a score as text (ABC notation) that the music then follows.</summary>
public enum SongScore
{
    /// <summary>The music straight away.</summary>
    None,

    /// <summary>The melody first. Only YuE2; ACE-Music writes the full score.</summary>
    Melody,

    /// <summary>The melody with its chords first.</summary>
    Full,
}

/// <summary>What a song is made from.</summary>
public sealed record SongRequest
{
    /// <summary>The style in a few words: genre, mood, instruments, voice.</summary>
    public required string Style { get; init; }

    /// <summary>The words that are sung, with marks such as [verse] and [chorus]. Empty for music without a voice.</summary>
    public string Lyrics { get; init; } = "";

    public SongScore Score { get; init; } = SongScore.Full;

    /// <summary>A score in ABC notation to follow, instead of one that the model writes.</summary>
    public string? GivenScore { get; init; }

    /// <summary>The music stops here if the model has not ended it before.</summary>
    public float MostSeconds { get; init; } = 120;

    /// <summary>Steps from noise to sound, or null for the model's own number.</summary>
    public int? Steps { get; init; }

    public int Seed { get; init; } = -1;

    public Action<string>? Status { get; init; }

    public Action<int, int>? Progress { get; init; }
}

/// <param name="Samples">Left and right in turn, <see cref="SampleRate"/> of each a second.</param>
/// <param name="Score">The score that the music follows, if there is one.</param>
/// <param name="Ended">Whether the model ended the music itself.</param>
public sealed record Song(float[] Samples, string? Score, bool Ended)
{
    public const int SampleRate = 48000;

    public float Seconds => Samples.Length / 2f / SampleRate;

    public void Save(string path) => WavWriter.WriteWav(path, Samples, SampleRate, channels: 2);

    /// <param name="sides">All of the left side, then all of the right one.</param>
    internal static Song FromSides(float[] sides, string? score, bool ended)
    {
        int samples = sides.Length / 2;
        var both = new float[sides.Length];
        for (int i = 0; i < samples; i++) (both[2 * i], both[2 * i + 1]) = (sides[i], sides[samples + i]);
        return new Song(both, score, ended);
    }
}

/// <summary>A model that makes a whole song from a style and lyrics.</summary>
public interface ISongPipeline : IDisposable
{
    Song Generate(SongRequest request, CancellationToken cancel = default);
}

public static class SongPipelines
{
    /// <summary>Whether this file is one of the song models, by the names in it.</summary>
    public static bool IsSongModel(string path) => YuE2Pipeline.IsYuE2File(path) || AceMusicPipeline.IsAceMusicFile(path);

    /// <param name="device">Makes YuE2's sound there, and converts ACE-Music's; everything else runs on the processor.</param>
    public static ISongPipeline Load(string path, IComputeBackend? device = null) =>
        AceMusicPipeline.IsAceMusicFile(path) ? AceMusicPipeline.Load(path, device) : YuE2Pipeline.Load(path, device);
}
