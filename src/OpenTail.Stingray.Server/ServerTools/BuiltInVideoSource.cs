using System.Text.Json;
using System.Text.Json.Serialization;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.LTXVideo;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Server;

/// <summary>Loads a configured LTX video checkpoint on first use.</summary>
internal sealed class ServerVideoGenerator(string model, string encoder, string tokenizer, string? vae)
{
    private readonly SemaphoreSlim _gate = new(1, 1);
    private LtxVideoPipeline? _pipeline;

    public byte[] Generate(string prompt, int seed, CancellationToken cancellationToken)
    {
        _gate.Wait(cancellationToken);
        try
        {
            if (_pipeline is null)
            {
                if (!File.Exists(model) || !Directory.Exists(encoder) || !File.Exists(tokenizer))
                    throw new InvalidOperationException("LTX model, text encoder directory and tokenizer must exist.");
                if (string.IsNullOrWhiteSpace(vae))
                {
                    using IWeightLoader weights = model.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                        ? GgufWeightLoader.Open(model) : SafetensorsLoader.Open(model);
                    if (!weights.Contains("vae.decoder.conv_in.conv.weight"))
                        throw new InvalidOperationException("Configure a separate LTX VAE checkpoint.");
                }
                else if (!File.Exists(vae)) throw new InvalidOperationException("The LTX VAE checkpoint does not exist.");
                _pipeline = LtxVideoPipeline.Load(model, vae, textEncoderDir: encoder, tokenizerJsonPath: tokenizer);
            }
            var frames = _pipeline.GenerateVideo(prompt, BuiltInVideoSource.Width, BuiltInVideoSource.Height,
                numFrames: BuiltInVideoSource.Frames, seed: seed, cancellationToken: cancellationToken);
            var writer = new Mp4Writer(BuiltInVideoSource.Width, BuiltInVideoSource.Height, BuiltInVideoSource.Fps);
            foreach (var frame in frames)
            {
                cancellationToken.ThrowIfCancellationRequested();
                writer.Add(frame);
            }
            using var output = new MemoryStream();
            writer.Save(output);
            return output.ToArray();
        }
        finally { _gate.Release(); }
    }
}

/// <summary>Opt-in text-to-video tool with a bounded clip size.</summary>
internal sealed class BuiltInVideoSource : IServerToolSource
{
    internal const int Width = 384, Height = 256, Frames = 25, Fps = 24;
    private readonly Func<string, int, CancellationToken, byte[]> _generate;
    private static readonly JsonElement Schema = JsonDocument.Parse("""
        {"type":"object","properties":{
          "prompt":{"type":"string","description":"Describe the video to generate."},
          "seed":{"type":"integer","description":"Optional random seed."}},"required":["prompt"]}
        """).RootElement.Clone();

    public BuiltInVideoSource(ServerVideoGenerator generator) : this(generator.Generate) { }
    internal BuiltInVideoSource(Func<string, int, CancellationToken, byte[]> generate) => _generate = generate;
    public string Name => "video";
    public TimeSpan LongestCall => TimeSpan.FromMinutes(30);
    public Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct) =>
        Task.FromResult<IReadOnlyList<ServerToolDefinition>>([new("generate_video", "Generates a short video for the user.", Schema)]);

    public async Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct)
    {
        if (tool != "generate_video") return "Error: unknown video tool.";
        string prompt = arguments.TryGetProperty("prompt", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() ?? "" : "";
        if (string.IsNullOrWhiteSpace(prompt) || prompt.Length > 1000) return "Error: prompt must contain 1 to 1000 characters.";
        int seed = -1;
        if (arguments.TryGetProperty("seed", out var s) && (s.ValueKind != JsonValueKind.Number || !s.TryGetInt32(out seed)))
            return "Error: seed must be an integer.";
        if (VideoAttachments.Current is not { } clips) return "Error: no video response collector is active.";
        ct.ThrowIfCancellationRequested();
        byte[] mp4 = await Task.Run(() => _generate(prompt, seed, ct), ct);
        ct.ThrowIfCancellationRequested();
        lock (clips)
        {
            clips.Add(mp4);
            return $"Video {clips.Count} generated. The user can watch it.";
        }
    }
}

internal static class VideoAttachments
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

public sealed record ChatVideoResponse(
    [property: JsonPropertyName("mime_type")] string MimeType,
    [property: JsonPropertyName("base64")] string Base64);
public sealed record ChatVideoEvent(
    [property: JsonPropertyName("index")] int Index,
    [property: JsonPropertyName("mime_type")] string MimeType,
    [property: JsonPropertyName("base64")] string Base64);
