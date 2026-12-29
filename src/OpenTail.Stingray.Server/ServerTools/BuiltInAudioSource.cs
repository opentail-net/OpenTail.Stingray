using System.Text.Json;
using System.Text.Json.Serialization;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.AudioGen;
using OpenTail.Stingray.Audio.MusicGen;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Server;

/// <summary>Loads configured MusicGen and AudioGen checkpoints on first use.</summary>
internal sealed class ServerAudioGenerator(string? musicDirectory, string? soundDirectory)
{
    private MusicGenGenerator? _music;
    private AudioGenGenerator? _sound;
    private readonly SemaphoreSlim _gate = new(1, 1);

    public byte[] Generate(string kind, string prompt, float seconds, int seed, CancellationToken cancellationToken)
    {
        _gate.Wait(cancellationToken);
        try
        {
            if (kind == BuiltInAudioSource.MusicTool)
            {
                if (string.IsNullOrWhiteSpace(musicDirectory)) throw new InvalidOperationException("MusicGen is not configured.");
                if (_music is null)
                {
                    using var weights = SafetensorsLoader.Open(Path.Combine(musicDirectory, "musicgen-small.safetensors"));
                    _music = new MusicGenGenerator(MusicGenTextEncoderWeights.Load(weights),
                        T5Tokenizer.FromFile(Path.Combine(musicDirectory, "t5-base-tokenizer.json")),
                        new MusicGenTransformerWeights(weights), MusicGenEncodecDecoderWeights.Load(weights));
                }
                return WavWriter.ToWavBytes(_music.Generate(prompt, seconds, seed, cancellationToken: cancellationToken), 32000);
            }
            if (kind == BuiltInAudioSource.SoundTool)
            {
                if (string.IsNullOrWhiteSpace(soundDirectory)) throw new InvalidOperationException("AudioGen is not configured.");
                if (_sound is null)
                {
                    using var lm = SafetensorsLoader.Open(Path.Combine(soundDirectory, "audiogen-medium-lm.safetensors"));
                    using var codec = SafetensorsLoader.Open(Path.Combine(soundDirectory, "audiogen-medium-encodec16k.safetensors"));
                    using var t5 = SafetensorsLoader.Open(Path.Combine(soundDirectory, "t5-large.safetensors"));
                    _sound = new AudioGenGenerator(AudioGenTextEncoderWeights.Load(t5),
                        T5Tokenizer.FromFile(Path.Combine(soundDirectory, "t5-large-tokenizer.json")),
                        new AudioGenTransformerWeights(lm), AudioGenEncodecDecoderWeights.Load(codec));
                }
                return WavWriter.ToWavBytes(_sound.Generate(prompt, seconds, seed, cancellationToken: cancellationToken), 16000);
            }
            throw new ArgumentException("Unknown audio tool.", nameof(kind));
        }
        finally { _gate.Release(); }
    }
}

/// <summary>Opt-in chat tools for generating music and environmental sound.</summary>
internal sealed class BuiltInAudioSource : IServerToolSource
{
    public const string MusicTool = "generate_music", SoundTool = "generate_sound";
    private readonly Func<string, string, float, int, CancellationToken, byte[]> _generate;
    private readonly bool _music, _sound;
    private static readonly JsonElement Schema = JsonDocument.Parse("""
        {"type":"object","properties":{
          "prompt":{"type":"string","description":"Describe the audio to generate."},
          "seconds":{"type":"number","minimum":1,"maximum":10,"description":"Duration in seconds, default 3."},
          "seed":{"type":"integer","description":"Optional random seed."}},"required":["prompt"]}
        """).RootElement.Clone();

    public BuiltInAudioSource(ServerAudioGenerator generator, bool music, bool sound)
        : this(generator.Generate, music, sound) { }

    internal BuiltInAudioSource(Func<string, string, float, int, CancellationToken, byte[]> generate, bool music, bool sound)
    { _generate = generate; _music = music; _sound = sound; }

    public string Name => "audio";
    public TimeSpan LongestCall => TimeSpan.FromMinutes(30);

    public Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct)
    {
        List<ServerToolDefinition> tools = [];
        if (_music) tools.Add(new(MusicTool, "Generates music for the user from a text description.", Schema));
        if (_sound) tools.Add(new(SoundTool, "Generates an environmental sound effect for the user.", Schema));
        return Task.FromResult<IReadOnlyList<ServerToolDefinition>>(tools);
    }

    public async Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct)
    {
        if (!(tool == MusicTool && _music || tool == SoundTool && _sound)) return "Error: unknown audio tool.";
        string prompt = arguments.TryGetProperty("prompt", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() ?? "" : "";
        if (string.IsNullOrWhiteSpace(prompt) || prompt.Length > 1000) return "Error: prompt must contain 1 to 1000 characters.";
        float seconds = 3;
        if (arguments.TryGetProperty("seconds", out var d) && (d.ValueKind != JsonValueKind.Number || !d.TryGetSingle(out seconds) || seconds < 1 || seconds > 10))
            return "Error: seconds must be between 1 and 10.";
        int seed = 0;
        if (arguments.TryGetProperty("seed", out var s) && (s.ValueKind != JsonValueKind.Number || !s.TryGetInt32(out seed))) return "Error: seed must be an integer.";
        if (AudioAttachments.Current is not { } clips) return "Error: no audio response collector is active.";
        ct.ThrowIfCancellationRequested();
        byte[] wav = await Task.Run(() => _generate(tool, prompt, seconds, seed, ct), ct);
        ct.ThrowIfCancellationRequested();
        lock (clips)
        {
            clips.Add(wav);
            return $"Audio {clips.Count} generated ({seconds:G} seconds). The user can hear it.";
        }
    }
}

/// <summary>Request-local generated WAV attachments.</summary>
internal static class AudioAttachments
{
    private static readonly AsyncLocal<List<byte[]>?> Slot = new();
    public static List<byte[]>? Current => Slot.Value;
    public static IDisposable Begin()
    {
        var previous = Slot.Value;
        Slot.Value = [];
        return new Scope(previous);
    }
    private sealed class Scope(List<byte[]>? previous) : IDisposable
    {
        public void Dispose() => Slot.Value = previous;
    }
}

public sealed record ChatAudioResponse(
    [property: JsonPropertyName("mime_type")] string MimeType,
    [property: JsonPropertyName("base64")] string Base64);
public sealed record ChatAudioEvent(
    [property: JsonPropertyName("index")] int Index,
    [property: JsonPropertyName("mime_type")] string MimeType,
    [property: JsonPropertyName("base64")] string Base64);
