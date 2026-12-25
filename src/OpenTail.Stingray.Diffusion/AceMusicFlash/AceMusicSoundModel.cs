using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.AceMusicFlash;

/// <summary>
/// Finds the way from noise to sound for the music's words, on the processor. The rows are the description, the lyrics, an empty place for a voice to copy, the
/// noise level and the song's frames; all see each other. Every fourth layer goes through them backwards, and the last six add something of their own to the frames.
/// Reference: ComfyUI comfy/ldm/ace/music_flash.py.
/// </summary>
internal sealed class AceMusicSoundModel : IDisposable
{
    /// <summary>Numbers in one frame, of which there are 25 a second.</summary>
    public const int Channels = 128;

    private const string Prefix = "dit/model.", Layers = Prefix + "transformer.", Silence = "dit/silence_latents";
    private const int ReaderHidden = 1024, WordWidth = 512, SilentFrames = 10000, TimeMarks = 4096, FramesPerMark = 5, TimeFrequencies = 256, Extra = 16;
    private const int MostDescription = 512, MostLyrics = 2048;

    private readonly IWeightLoader _weights;
    private readonly CachedWeightReader _small;
    private readonly QuantizedWeightCache _products;
    private readonly HybridLayers _layers;
    private readonly HybridLayers.FromQueries?[] _refiners;
    private readonly float[] _norm;
    private int _firstFrame;

    /// <param name="weights">Not owned.</param>
    public AceMusicSoundModel(IWeightLoader weights)
    {
        _weights = weights;
        _small = new CachedWeightReader(weights, "");
        _products = new QuantizedWeightCache(weights, budgetBytes: 0);
        _layers = new HybridLayers(weights, Layers);
        _norm = Array.ConvertAll(weights.ReadF32(Prefix + "final_norm.weight"), w => 1 + w);
        _refiners = [.. Enumerable.Range(0, _layers.Count).Select(Refiner)];
    }

    private int Hidden => _layers.Hidden;

    /// <summary>What stays the same in every step of a song.</summary>
    /// <param name="Text">Rows that stand before the frames.</param>
    /// <param name="Fixed">What each frame has beside its noise: silence, whether it belongs to the song, and marks of time.</param>
    /// <param name="Music">What each frame gets from its word.</param>
    public sealed record Song(int Frames, float[] Text, float[] Fixed, float[] Music);

    /// <param name="description">Words of <see cref="AceMusicWords.Description"/>.</param>
    /// <param name="lyrics">Words of <see cref="AceMusicWords.Lyrics"/>.</param>
    /// <param name="codes">The music's words, counted from 0.</param>
    public Song Prepare(int[] description, int[] lyrics, int[] codes) =>
        Prepare(Read("dit/prompt_encoder.", description, MostDescription), Read("dit/lyrics_encoder.", lyrics, MostLyrics), codes);

    internal Song Prepare(float[] description, float[] lyrics, int[] codes)
    {
        int d = Hidden, frames = codes.Length, rows = frames + frames % 2;   // an odd song gets one more frame of silence
        var silence = SilentRows(0, rows);
        float[] source = Product("src_proj", silence, rows), marks = new float[rows * d], belongs = new float[rows * d], music = new float[rows * WordWidth];
        DiffusionParallel.For(0, rows, row =>
        {
            WeightRows.Read(_weights, Prefix + "embeddings.mask_embed.weight", row < frames ? 1 : 0, belongs.AsSpan(row * d, d));
            WeightRows.Read(_weights, Prefix + "embeddings.time_embed.weight", row % FramesPerMark == 0 ? Math.Min(row / FramesPerMark + 1, TimeMarks - 1) : 0, marks.AsSpan(row * d, d));
            WeightRows.Read(_weights, Prefix + "embeddings.ace_music_token_embed.weight", codes[Math.Min(row, frames - 1)], music.AsSpan(row * WordWidth, WordWidth));
        });
        float[] text = [.. Product("prompt_proj", description, description.Length / ReaderHidden), .. Product("lyric_proj", lyrics, lyrics.Length / ReaderHidden), .. _small.Get(Prefix + "vocal_ref_encoder.null_token")];
        return new Song(frames, text, SideBySide(rows, source, belongs, marks), Product("embeddings.ace_music_token_proj", music, rows, bias: false));
    }

    /// <summary>One of the two readers: the states after its last layer.</summary>
    internal float[] Read(string reader, int[] words, int most)
    {
        if (words.Length > most) words = words[..most];
        using var layers = new HybridLayers(_weights, reader);
        var x = WeightRows.Read(_weights, reader + "embed_tokens.weight", words, layers.Hidden);
        for (int l = 0; l < layers.Count; l++) layers.Run(l, x, words.Length);
        RowKernels.RmsNormRows(x, x, words.Length, layers.Hidden, layers.Norm("norm.weight"), HybridLayers.Eps);
        return x;
    }

    /// <summary>The direction from the noise to the sound.</summary>
    /// <param name="frames">[Channels, frames]</param>
    /// <param name="level">1 is all noise.</param>
    public float[] Forward(float[] frames, float level, Song song)
    {
        int d = Hidden, rows = song.Music.Length / d, before = song.Text.Length / d + 1;
        var given = DiffusionOps.Transpose(frames, Channels, song.Frames);
        if (rows > song.Frames) given = [.. given, .. SilentRows(song.Frames, 1)];
        var audio = Product("proj_in", SideBySide(rows, Product("target_proj", given, rows), song.Fixed), rows);
        TensorPrimitives.Add(audio, song.Music, audio);

        var time = Product("t_embed.mlp.0", DiffusionOps.SinusoidalTimestepEmbedding(level, TimeFrequencies, flipSinToCos: true), 1);
        DiffusionOps.SiluInPlace(time);
        float[] x = [.. song.Text, .. Product("t_embed.mlp.2", time, 1), .. audio];
        _firstFrame = before;
        for (int l = 0; l < _layers.Count; l++) _layers.Run(l, x, before + rows, causal: false, backwards: l % 4 == 1, also: _refiners[l]);

        var made = x.AsSpan(before * d, song.Frames * d).ToArray();
        RowKernels.RmsNormRows(made, made, song.Frames, d, _norm, HybridLayers.Eps);
        return DiffusionOps.Transpose(Product("flow_head", Product("proj_out", made, song.Frames), song.Frames), song.Frames, Channels);
    }

    /// <summary>What a late layer adds to the frames: each looks, with the queries it has anyway, at sixteen learned rows.</summary>
    private HybridLayers.FromQueries? Refiner(int layer)
    {
        string name = $"{Layers}layers.{layer}.refiner_";
        if (!_weights.Contains(name + "key")) return null;
        float[] keys = _weights.ReadF32(name + "key"), values = _weights.ReadF32(name + "value");
        float scale = _weights.ReadF32(name + "scale")[0];
        return (queries, heads, output) =>
        {
            int d = Hidden, rows = output.Length / d - _firstFrame;
            var seen = new float[rows * d];
            PackedAttention.Run(queries[(_firstFrame * d)..], keys, values, seen, rows, Extra, heads, d / heads, parallel: DiffusionParallel.Options());
            var frames = output[(_firstFrame * d)..];
            TensorPrimitives.MultiplyAdd(seen, scale, frames, frames);
        };
    }

    private float[] SilentRows(int first, int rows)
    {
        var silence = _small.Get(Silence);
        var result = new float[rows * Channels];
        for (int i = 0; i < rows; i++) silence.AsSpan((first + i) % SilentFrames * Channels, Channels).CopyTo(result.AsSpan(i * Channels));
        return result;
    }

    private static float[] SideBySide(int rows, params float[][] parts)
    {
        int width = parts.Sum(part => part.Length / rows);
        var result = new float[rows * width];
        int at = 0;
        foreach (var part in parts)
        {
            int size = part.Length / rows;
            for (int row = 0; row < rows; row++) part.AsSpan(row * size, size).CopyTo(result.AsSpan(row * width + at));
            at += size;
        }
        return result;
    }

    private float[] Product(string layer, float[] x, int rows, bool bias = true)
    {
        string weight = Prefix + layer + ".weight";
        int made = _weights.TryGetRaw(weight, out _, out _, out _, out int height, out _) ? height : throw new InvalidDataException($"{weight} is not in the file.");
        return _products.Linear(weight, x, bias ? _small.Get(Prefix + layer + ".bias") : default, rows, x.Length / rows, made, allowQ8: false);
    }

    public void Dispose()
    {
        _layers.Dispose();
        _products.Dispose();
    }
}
