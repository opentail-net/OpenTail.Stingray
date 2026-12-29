using System.Buffers.Binary;
using System.Net;
using System.Net.Http.Json;
using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3SpeechStreamTests
{
    [Fact]
    public void PcmIsSignedLittleEndianAndRejectsNonFiniteValues()
    {
        byte[] bytes = Lfm3SpeechStreamEndpoint.EncodePcm16([-2, -1, 0, 1, 2]);
        Assert.Equal(new short[] { short.MinValue, short.MinValue, 0, short.MaxValue, short.MaxValue },
            Enumerable.Range(0, 5).Select(i => BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(i * 2, 2))));
        Assert.Throws<InvalidDataException>(() => Lfm3SpeechStreamEndpoint.EncodePcm16([float.NaN]));
    }

    [Theory]
    [InlineData("tts-1", "pcm")]
    [InlineData("lfm3-omni", "wav")]
    public async Task RejectsUnsupportedModelOrFormatBeforeLoading(string model, string format)
    {
        using var factory = new WebApplicationFactory<Program>();
        using var client = factory.CreateClient();
        using var response = await client.PostAsJsonAsync("/v1/audio/speech/stream",
            new { model, input = "Hello", response_format = format }, TestContext.Current.CancellationToken);
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
    }

    [Theory]
    [InlineData("voice", "unknown")]
    [InlineData("language", "---")]
    [InlineData("speed", "2")]
    public async Task RejectsUnsupportedControlsBeforeLoading(string field, string value)
    {
        using var factory = new WebApplicationFactory<Program>();
        using var client = factory.CreateClient();
        var request = new Dictionary<string, object>
        {
            ["model"] = "lfm3-omni",
            ["input"] = "Hello",
        };
        request[field] = field == "speed" ? float.Parse(value, System.Globalization.CultureInfo.InvariantCulture) : value;
        using var response = await client.PostAsJsonAsync("/v1/audio/speech/stream", request,
            TestContext.Current.CancellationToken);
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal("application/json", response.Content.Headers.ContentType?.MediaType);
    }
}
