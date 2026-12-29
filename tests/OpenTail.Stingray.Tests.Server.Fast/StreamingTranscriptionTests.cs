using System.Net.WebSockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Nodes;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Server.Voice;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class StreamingTranscriptionTests
{
    private sealed class Detector : VoiceDetectors
    {
        public override Func<float[], float>? Open() => frame => frame.Any(x => Math.Abs(x) > 0.05f) ? 0.9f : 0.0f;
    }

    private sealed class Provider : IWhisperPipelineProvider
    {
        public ISpeechToTextPipeline Create(string? model) => new Pipeline();
    }

    private sealed class Pipeline : ISpeechToTextPipeline
    {
        public string Architecture => "test";
        public int SampleRate => 24000;
        public SpeechToTextResult Transcribe(SpeechToTextRequest request) => throw new NotSupportedException();
        public void Dispose() { }

        public async IAsyncEnumerable<SpeechSegment> TranscribeStreamAsync(IAsyncEnumerable<ReadOnlyMemory<float>> stream,
            SpeechToTextRequest request, [EnumeratorCancellation] CancellationToken ct = default)
        {
            Assert.Equal(24000, request.SampleRate);
            bool first = true;
            await foreach (var chunk in stream.WithCancellation(ct))
            {
                if (first && !chunk.IsEmpty)
                {
                    first = false;
                    yield return new SpeechSegment { Text = "hello", End = TimeSpan.FromMilliseconds(100) };
                }
            }
        }
    }

    [Fact]
    public async Task EmitsPartialTranscriptBeforeTheTurnEnds()
    {
        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.AddSingleton<IInferenceEngine>(new FakeInferenceEngine("test-model"));
            s.AddSingleton<VoiceDetectors>(new Detector());
            s.AddSingleton<IWhisperPipelineProvider>(new Provider());
        }));
        using var socket = await factory.Server.CreateWebSocketClient().ConnectAsync(new Uri("ws://localhost/v1/audio/transcriptions/stream"), default);
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(15));
        var ct = timeout.Token;
        async Task<JsonObject> ReadAsync()
        {
            byte[] buffer = new byte[4096];
            var result = await socket.ReceiveAsync(buffer.AsMemory(), ct);
            Assert.True(result.EndOfMessage);
            return JsonNode.Parse(buffer.AsSpan(0, result.Count))!.AsObject();
        }
        Assert.Equal("session.created", (string?) (await ReadAsync())["type"]);
        byte[] pcm = new byte[4800 * 2];
        for (int i = 0; i < pcm.Length; i += 2) { pcm[i] = 0; pcm[i + 1] = 32; }
        await socket.SendAsync(pcm.AsMemory(), WebSocketMessageType.Binary, true, ct);
        Assert.Equal("speech.started", (string?) (await ReadAsync())["type"]);
        var delta = await ReadAsync();
        Assert.Equal("transcription.delta", (string?)delta["type"]);
        Assert.Equal("hello", (string?)delta["text"]);
        await socket.SendAsync(Encoding.UTF8.GetBytes("finish").AsMemory(), WebSocketMessageType.Text, true, ct);
        Assert.Equal("speech.stopped", (string?) (await ReadAsync())["type"]);
        Assert.Equal("transcription.completed", (string?) (await ReadAsync())["type"]);
        Assert.Equal("session.finished", (string?) (await ReadAsync())["type"]);
    }
}
