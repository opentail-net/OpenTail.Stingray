using System.Buffers.Binary;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3SpeechEndpointRealTests
{
    [Fact]
    public async Task RealLfm3_NativeSpeechReturnsBoundedNonSilentWav()
    {
        // Native generation can be expensive on CPU. Opt in explicitly for this real-weight test.
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_LFM3_SPEECH_TEST") == "1",
            "Set STINGRAY_LFM3_SPEECH_TEST=1 to run native speech inference.");
        string? model = ModelLocator.FindDeep("LFM3-Omni-2B-Q4_K_M.gguf");
        string? projector = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(model is not null && projector is not null, "LFM3 Q4 and Q8 projector required.");

        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b =>
            b.ConfigureServices(s => s.Configure<OpenTailStingrayServerOptions>(o =>
            {
                o.ModelPath = model;
                o.MmprojPath = projector;
                o.Backend = ServerBackend.Cpu;
                o.NGpuLayers = 0;
                o.MaxBatchSize = 1;
                o.ContextSize = 1024;
            })));
        using var client = factory.CreateClient();
        client.Timeout = TimeSpan.FromMinutes(30);
        using var response = await client.PostAsJsonAsync("/v1/audio/speech", new
        {
            model = "lfm3-omni",
            input = "Hello, world.",
            voice = "female",
            language = "en",
            response_format = "wav",
            seed = 42,
        }, TestContext.Current.CancellationToken);
        byte[] wav = await response.Content.ReadAsByteArrayAsync(TestContext.Current.CancellationToken);
        Assert.True(response.IsSuccessStatusCode,
            response.IsSuccessStatusCode ? "" : Encoding.UTF8.GetString(wav));
        Assert.Equal("audio/wav", response.Content.Headers.ContentType?.MediaType);
        float[] samples = AssertSpeechWav(wav);
        if (Environment.GetEnvironmentVariable("STINGRAY_LFM3_SPEECH_WAV") is { Length: > 0 } output)
            await File.WriteAllBytesAsync(output, wav, TestContext.Current.CancellationToken);

        using var streamRequest = new HttpRequestMessage(HttpMethod.Post, "/v1/audio/speech/stream")
        {
            Content = JsonContent.Create(new { model = "lfm3-omni", input = "Hello, world.", voice = "female", language = "en", seed = 42 })
        };
        using var streamResponse = await client.SendAsync(streamRequest, HttpCompletionOption.ResponseHeadersRead, TestContext.Current.CancellationToken);
        Assert.True(streamResponse.IsSuccessStatusCode);
        Assert.Equal("audio/pcm", streamResponse.Content.Headers.ContentType?.MediaType);
        byte[] pcm = await streamResponse.Content.ReadAsByteArrayAsync(TestContext.Current.CancellationToken);
        Assert.Equal(samples.Length * 2, pcm.Length);
        for (int i = 0; i < samples.Length; i++)
            Assert.InRange(Math.Abs(BinaryPrimitives.ReadInt16LittleEndian(pcm.AsSpan(i * 2, 2)) / 32768f - samples[i]), 0, 0.0001f);

        byte[] asrWav = WavWriter.ToWavBytes(AudioResampler.Resample(samples, 24000, 16000), 16000);
        using var transcription = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "lfm3",
            messages = new object[]
            {
                new { role = "system", content = "Perform ASR in English." },
                new { role = "user", content = new object[]
                {
                    new { type = "input_audio", input_audio = new { data = Convert.ToBase64String(asrWav), format = "wav" } }
                } },
            },
            temperature = 0,
            max_tokens = 40,
            stream = false,
        }, TestContext.Current.CancellationToken);
        string body = await transcription.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        Assert.True(transcription.IsSuccessStatusCode, body);
        using var json = JsonDocument.Parse(body);
        string text = json.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
        Assert.Contains("hello", text, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("world", text, StringComparison.OrdinalIgnoreCase);
    }

    private static float[] AssertSpeechWav(byte[] wav)
    {
        Assert.True(wav.Length >= 44);
        Assert.Equal("RIFF", Encoding.ASCII.GetString(wav, 0, 4));
        Assert.Equal("WAVE", Encoding.ASCII.GetString(wav, 8, 4));
        Assert.Equal(wav.Length - 8, BinaryPrimitives.ReadInt32LittleEndian(wav.AsSpan(4, 4)));

        int rate = 0, channels = 0, bits = 0, format = 0;
        ReadOnlySpan<byte> data = default;
        for (int offset = 12; offset + 8 <= wav.Length;)
        {
            string id = Encoding.ASCII.GetString(wav, offset, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(wav.AsSpan(offset + 4, 4));
            Assert.InRange(size, 0, wav.Length - offset - 8);
            var payload = wav.AsSpan(offset + 8, size);
            if (id == "fmt ")
            {
                Assert.True(size >= 16);
                format = BinaryPrimitives.ReadUInt16LittleEndian(payload);
                channels = BinaryPrimitives.ReadUInt16LittleEndian(payload[2..]);
                rate = BinaryPrimitives.ReadInt32LittleEndian(payload[4..]);
                bits = BinaryPrimitives.ReadUInt16LittleEndian(payload[14..]);
            }
            else if (id == "data") data = payload;
            offset = checked(offset + 8 + size + (size & 1));
        }
        Assert.Equal(1, format);
        Assert.Equal(1, channels);
        Assert.Equal(24000, rate);
        Assert.Equal(16, bits);
        Assert.True(data.Length > 0 && data.Length % 2 == 0);
        double duration = data.Length / (2.0 * rate);
        Assert.InRange(duration, 0.1, 41.0); // 512 codec frames, each 80 ms.
        double energy = 0;
        float peak = 0;
        var samples = new float[data.Length / 2];
        for (int i = 0; i < data.Length; i += 2)
        {
            float sample = BinaryPrimitives.ReadInt16LittleEndian(data[i..]) / 32768f;
            samples[i / 2] = sample;
            Assert.True(float.IsFinite(sample));
            energy += sample * sample;
            peak = Math.Max(peak, Math.Abs(sample));
        }
        Assert.True(peak > 0.01f && Math.Sqrt(energy / (data.Length / 2)) > 0.001,
            $"Speech output was silent. Peak {peak}, duration {duration:F2}s.");
        return samples;
    }
}
