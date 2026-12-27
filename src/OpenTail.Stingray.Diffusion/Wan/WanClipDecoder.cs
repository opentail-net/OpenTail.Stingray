namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>
/// The arithmetic of <see cref="WanClipDecoder{T}"/>, on the processor or a graphics device. A picture is planes [channels, h * w]. Where a method can <c>keep</c> its input, it
/// frees or overwrites it unless told to. A name stands for the weights of a layer in the file.
/// </summary>
internal interface IWanClipLayers<T> : IDisposable where T : class
{
    T Upload(float[] planes);

    /// <summary>Reads a picture back, and frees it.</summary>
    float[] Download(T x);

    void Free(T x);

    /// <summary>The channels of each place divided by their root mean square, times a gamma, with SiLU if asked.</summary>
    T Norm(T x, string name, int channels, int places, bool silu, bool keep = false);

    /// <summary>A convolution that does not look back in time.</summary>
    T Conv(T x, string name, int inCh, int outCh, int h, int w, int kernel, bool keep = false);

    /// <summary>One output picture of a 3x3x3 convolution over a picture and the two before it; null: there was none. Keeps all three.</summary>
    T ConvOverTime(T? older, T? newer, T x, string name, int inCh, int outCh, int h, int w);

    /// <summary>A 3x1x1 convolution to twice the channels, which are two pictures: the first half and the second. Keeps all three.</summary>
    (T First, T Second) Double(T? older, T? newer, T x, string name, int channels, int h, int w);

    /// <summary>One-head attention over the places: queries, keys and values [3 * channels, places] to [channels, places].</summary>
    T Attend(T qkv, int channels, int places);

    /// <summary>Every place becomes four equal ones.</summary>
    T Upsample(T x, int channels, int h, int w);

    void Add(T to, T x);

    /// <summary>Adds the weightless shortcut of an up stage, see <see cref="QwenImage21.QwenImage21VaeDecoder.Shortcut"/>.</summary>
    void AddShortcut(T picture, T input, int inCh, int outCh, int frames, int h, int w);
}

/// <summary>
/// The Wan family's converter from compressed frames to the pictures of a clip, for Wan 2.1 and 2.2: the first compressed frame is one picture, each later one four.
/// It takes one compressed frame at a time and carries one picture at a time through to the end, so that memory does not grow with the length of the clip. Every convolution over
/// time remembers the last two pictures that it saw; that is what makes the pictures follow from each other.
/// Reference: stable-diffusion.cpp wan_vae.hpp (Decoder3d) and diffusers autoencoder_kl_wan.py (WanDecoder3d), which work through a compressed frame's pictures together.
/// </summary>
internal sealed class WanClipDecoder<T>(IWanClipLayers<T> layers, int latentChannels, int firstChannels, WanConverterOnDevice.Stage[] stages, int outChannels) : IDisposable where T : class
{
    private readonly Dictionary<string, (T? Older, T? Newer)> _memory = new(StringComparer.Ordinal);
    private bool _started;

    /// <summary>The next compressed frame [latentChannels, h, w], already scaled for the decoder. Hands on the network's output [outChannels, H, W] for each of its pictures.</summary>
    public void Next(float[] latent, int h, int w, Action<float[]> picture)
    {
        var x = layers.Conv(layers.Upload(latent), "conv2", latentChannels, latentChannels, h, w, 1);
        x = OverTime(x, "decoder.conv1", latentChannels, firstChannels, h, w);
        x = Residual(x, "decoder.middle.0", firstChannels, firstChannels, h, w);
        x = Attention(x, "decoder.middle.1", firstChannels, h, w);
        x = Residual(x, "decoder.middle.2", firstChannels, firstChannels, h, w);
        Up(0, x, firstChannels, h, w, picture);
        _started = true;
    }

    private void Up(int at, T x, int channels, int h, int w, Action<float[]> picture)
    {
        if (at == stages.Length)
        {
            x = OverTime(layers.Norm(x, "decoder.head.0", channels, h * w, silu: true), "decoder.head.2", channels, outChannels, h, w);
            picture(layers.Download(x));
            return;
        }
        var stage = stages[at];
        var input = stage.ShortcutFrames > 0 ? x : null;
        for (int block = 0; block < stage.Blocks.Length; block++)
            x = Residual(x, stage.Blocks[block], block == 0 ? stage.InChannels : stage.Channels, stage.Channels, h, w, keep: block == 0 && input is not null);
        if (stage.Resample is null)
        {
            Up(at + 1, x, stage.Channels, h, w, picture);
            return;
        }

        // The first compressed frame is a single picture: nothing doubles it, and the doubling does not remember it.
        T? second = null;
        if (_started && stage.TimeConv is { } name)
        {
            var (older, newer) = _memory.GetValueOrDefault(name);
            var kept = x;
            (x, second) = layers.Double(older, newer, kept, name, stage.Channels, h, w);
            Remember(name, kept);
        }
        for (var next = x; next is not null; (next, second) = (second, null))
        {
            var y = layers.Conv(layers.Upsample(next, stage.Channels, h, w), stage.Resample, stage.Channels, stage.ResampledChannels, 2 * h, 2 * w, 3);
            if (input is not null) layers.AddShortcut(y, input, stage.InChannels, stage.ResampledChannels, stage.ShortcutFrames, h, w);
            if (second is null && input is not null) layers.Free(input);
            Up(at + 1, y, stage.ResampledChannels, 2 * h, 2 * w, picture);
        }
    }

    private T Residual(T x, string name, int inCh, int outCh, int h, int w, bool keep = false)
    {
        bool same = inCh == outCh;
        var shortcut = same ? x : layers.Conv(x, name + ".shortcut", inCh, outCh, h, w, 1, keep: true);
        var y = OverTime(layers.Norm(x, name + ".residual.0", inCh, h * w, silu: true, keep: same || keep), name + ".residual.2", inCh, outCh, h, w);
        y = OverTime(layers.Norm(y, name + ".residual.3", outCh, h * w, silu: true), name + ".residual.6", outCh, outCh, h, w);
        layers.Add(y, shortcut);
        if (!same || !keep) layers.Free(shortcut);
        return y;
    }

    private T Attention(T x, string name, int channels, int h, int w)
    {
        var qkv = layers.Conv(layers.Norm(x, name + ".norm", channels, h * w, silu: false, keep: true), name + ".to_qkv", channels, 3 * channels, h, w, 1);
        var y = layers.Conv(layers.Attend(qkv, channels, h * w), name + ".proj", channels, channels, h, w, 1);
        layers.Add(y, x);
        layers.Free(x);
        return y;
    }

    private T OverTime(T x, string name, int inCh, int outCh, int h, int w)
    {
        var (older, newer) = _memory.GetValueOrDefault(name);
        var y = layers.ConvOverTime(older, newer, x, name, inCh, outCh, h, w);
        Remember(name, x);
        return y;
    }

    private void Remember(string name, T x)
    {
        var (older, newer) = _memory.GetValueOrDefault(name);
        if (older is not null) layers.Free(older);
        _memory[name] = (newer, x);
    }

    public void Dispose()
    {
        foreach (var (older, newer) in _memory.Values)
        {
            if (older is not null) layers.Free(older);
            if (newer is not null) layers.Free(newer);
        }
        _memory.Clear();
        layers.Dispose();
    }
}
