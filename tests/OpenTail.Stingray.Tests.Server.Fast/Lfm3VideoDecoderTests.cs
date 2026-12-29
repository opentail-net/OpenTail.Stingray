using System.Text;
using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3VideoDecoderTests
{
    private static Lfm3VideoDecoder.Probe Parse(string json) =>
        Lfm3VideoDecoder.ParseProbe(Encoding.UTF8.GetBytes(json));

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ProbeDistinguishesMissingAudioFromPresentAudio(bool hasAudio)
    {
        string audio = hasAudio ? """,{"codec_type":"audio"}""" : "";
        var probe = Parse("""{"streams":[{"codec_type":"video","width":640,"height":360,"avg_frame_rate":"30000/1001","nb_frames":"60"}""" + audio + "]}");

        Assert.Equal(60, probe.Frames);
        Assert.Equal(30000.0 / 1001, probe.Fps, 8);
        Assert.Equal(640, probe.Width);
        Assert.Equal(360, probe.Height);
        Assert.Equal(hasAudio, probe.HasAudio);
    }

    [Theory]
    [InlineData("""{"streams":[]}""")]
    [InlineData("""{"streams":[{"codec_type":"video","width":640,"height":360,"avg_frame_rate":"30/1"}]}""")]
    [InlineData("""{"streams":[{"codec_type":"video","width":640,"height":360,"avg_frame_rate":"0/0","nb_frames":"60"}]}""")]
    [InlineData("""{"streams":[{"codec_type":"video","width":1921,"height":1080,"avg_frame_rate":"30/1","nb_frames":"60"}]}""")]
    [InlineData("""{"streams":[{"codec_type":"video","width":640,"height":360,"avg_frame_rate":"121/1","nb_frames":"60"}]}""")]
    [InlineData("""{"streams":[{"codec_type":"video","width":640,"height":360,"avg_frame_rate":"30/1","nb_frames":"901"}]}""")]
    public void ProbeRejectsUnboundedOrUnknownVideo(string json) =>
        Assert.Throws<InvalidDataException>(() => Parse(json));
}
