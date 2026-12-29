using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Threading.Channels;

namespace OpenTail.Stingray.Audio.Phonon;

/// <summary>Phonon 31M, hosted by Gradium's pinned native C ABI runtime.</summary>
public sealed class PhononPipeline : ITextToSpeechPipeline
{
    private const uint Cpu = 0;
    private const string NativeLibrary = "ptts_ffi";
    private static readonly FrameCallback s_callback = CollectFrame;
    /// <summary>The voice of the checkpoint itself (default-voice.safetensors).</summary>
    public const string DefaultVoice = "default";
    private readonly object _gate = new();
    private readonly string _defaultVoice;
    private float? _temperature;
    private bool _normalize = true;
    private nint _handle;

    private PhononPipeline(nint handle, IReadOnlyList<string> voices, string defaultVoice)
    {
        _handle = handle;
        Voices = voices;
        _defaultVoice = defaultVoice;
    }

    public string Architecture => "phonon-31m";
    public int DefaultSampleRate => 24_000;

    /// <summary>The voices this checkpoint can speak with, its own first.</summary>
    public IReadOnlyList<string> Voices { get; private set; }

    public sealed record SpeechTimings(double FirstAudioMilliseconds, double TotalMilliseconds, uint Frames, nuint Samples);
    public SpeechTimings? LastTimings { get; private set; }

    /// <summary>Register a compatible Phonon voice file without reloading the model.</summary>
    public void RegisterVoice(string name, string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (!File.Exists(path)) throw new FileNotFoundException("Voice file does not exist.", path);
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_handle == 0, this);
            if (!Native.ptts_add_voice(_handle, name, Path.GetFullPath(path)))
                throw new ArgumentException($"Could not register Phonon voice '{name}': {LastError(_handle)}");
            Voices = [.. Voices.Where(v => !v.Equals(name, StringComparison.OrdinalIgnoreCase)), name];
        }
    }

    /// <summary>
    /// The voices beside a checkpoint (its folder or a file in it), its own first: the native runtime takes every <c>voices/NAME.safetensors</c> as the voice NAME.
    /// Read without loading the model.
    /// </summary>
    public static IReadOnlyList<string> VoicesBeside(string modelPath)
    {
        string directory = File.Exists(modelPath) ? Path.GetDirectoryName(Path.GetFullPath(modelPath))! : modelPath;
        string voices = Path.Combine(directory, "voices");
        return !Directory.Exists(voices) ? [DefaultVoice]
            : [DefaultVoice, .. Directory.EnumerateFiles(voices, "*.safetensors").Select(file => Path.GetFileNameWithoutExtension(file))
                .Where(name => name != DefaultVoice).Order(StringComparer.OrdinalIgnoreCase)];
    }

    /// <summary>The voice as the checkpoint spells it, whatever the case it was asked for in.</summary>
    internal static string FindVoice(string voice, IReadOnlyList<string> voices) =>
        voices.FirstOrDefault(name => name.Equals(voice, StringComparison.OrdinalIgnoreCase))
        ?? throw new ArgumentException($"Phonon has no voice '{voice}'. Its voices: {string.Join(", ", voices)}.", nameof(voice));

    /// <summary>Loads the English checkpoint directory once and keeps its native model handle alive.</summary>
    public static PhononPipeline Load(string modelDirectory, string voice = DefaultVoice)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);
        if (File.Exists(modelDirectory)) modelDirectory = Path.GetDirectoryName(Path.GetFullPath(modelDirectory))!;
        if (!Directory.Exists(modelDirectory)) throw new DirectoryNotFoundException($"Phonon model directory does not exist: {modelDirectory}");
        modelDirectory = Path.GetFullPath(modelDirectory);

        if (!PhononCpuSupport.IsSupported)
            throw new PlatformNotSupportedException("Phonon requires a 64-bit x86 CPU and operating system supporting x86-64-v3 (including AVX2, FMA and F16C).");

        nint handle = Native.ptts_new(modelDirectory, Cpu, "en");
        if (handle == 0) throw new InvalidOperationException($"Phonon could not load '{modelDirectory}': {LastError(0)}");
        try
        {
            var voices = VoicesBeside(modelDirectory);
            voice = FindVoice(voice, voices);
            if (!Native.ptts_set_voice(handle, voice))
                throw new InvalidOperationException($"Phonon could not select voice '{voice}': {LastError(handle)}");
            return new PhononPipeline(handle, voices, voice);
        }
        catch
        {
            Native.ptts_free(handle);
            throw;
        }
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.Text)) return new AudioGenerationResult([], DefaultSampleRate);
        if (request.ReferenceAudioPath is not null || request.ReferenceText is not null)
            throw new NotSupportedException("This Phonon checkpoint does not provide voice cloning.");
        if (request.Instructions is not null) throw new NotSupportedException("Phonon does not accept free-text voice instructions.");

        lock (_gate)
        {
            Prepare(request);
            var samples = new List<float>();
            Speak(request.Text, frame => { samples.AddRange(frame); return true; });
            var output = samples.ToArray();
            if (request.OutputPath is { Length: > 0 } path) new AudioGenerationResult(output, DefaultSampleRate).SaveWav(path);
            return new AudioGenerationResult(output, DefaultSampleRate);
        }
    }

    private void Prepare(AudioGenerationRequest request)
    {
        ObjectDisposedException.ThrowIf(_handle == 0, this);
        if (request.ReferenceAudioPath is not null || request.ReferenceText is not null || request.Instructions is not null)
            throw new NotSupportedException("Phonon does not support reference audio or free-text instructions with this checkpoint.");
        var options = request.Phonon ?? new PhononOptions();
        options.Validate();
        if (!float.IsFinite(request.Speed) || request.Speed <= 0) throw new ArgumentOutOfRangeException(nameof(request.Speed));
        if (request.Speed != 1 && options.DurationDelta is not null) throw new ArgumentException("Choose speed or duration delta, one at a time.");
        float? duration = options.DurationDelta ?? (request.Speed == 1 ? null : 1f / request.Speed - 1f);
        if (duration is float d && !float.IsFinite(d)) throw new ArgumentOutOfRangeException(nameof(request.Speed));
        string voice = string.IsNullOrWhiteSpace(request.Voice) || request.Voice is "af_heart" or "phonon-default"
            ? _defaultVoice : FindVoice(request.Voice, Voices);
        if (!Native.ptts_set_voice(_handle, voice)) throw new ArgumentException($"Phonon voice '{voice}' is unavailable: {LastError(_handle)}");
        float temperature = options.Sample ? options.Temperature ?? 0.3f : 0f;
        if (_temperature != temperature)
        {
            if (!Native.ptts_set_temperature(_handle, temperature)) throw new ArgumentException(LastError(_handle));
            _temperature = temperature;
        }
        bool normalize = options.NormalizeText ?? true;
        if (_normalize != normalize)
        {
            if (!Native.ptts_set_language(_handle, normalize ? "en" : "none")) throw new ArgumentException(LastError(_handle));
            _normalize = normalize;
        }
        if (!Native.ptts_set_options(_handle, options.Guidance ?? 1f, (nuint)(options.MaxTokensPerChunk ?? 0), duration.HasValue, duration ?? 0,
            options.EosThreshold.HasValue, options.EosThreshold ?? 0, (nuint)(options.FlowSteps ?? 0),
            (nuint)(options.MinFramesBeforeEos ?? 0), (nuint)(options.MaxAudioFrames ?? 0), options.InlineDecode))
            throw new ArgumentException(LastError(_handle));
        ulong seed = request.Seed is int s ? unchecked((ulong)(long)s) : BitConverter.ToUInt64(RandomNumberGenerator.GetBytes(8));
        Native.ptts_set_seed(_handle, seed);
    }

    private sealed class FrameSink(Func<float[], bool> accept)
    {
        public Func<float[], bool> Accept { get; } = accept;
        public Exception? Error { get; set; }
        public nuint Samples { get; set; }
        public bool Stopped { get; set; }
    }

    private void Speak(string text, Func<float[], bool> accept)
    {
        var sink = new FrameSink(accept);
        GCHandle state = GCHandle.Alloc(sink);
        try
        {
            if (!Native.ptts_speak(_handle, text, s_callback, GCHandle.ToIntPtr(state), out PttsResult result))
                throw new InvalidOperationException($"Phonon failed to synthesize speech: {LastError(_handle)}");
            if (sink.Error is not null) throw new InvalidOperationException("Phonon audio callback failed.", sink.Error);
            if (!sink.Stopped && result.Samples != sink.Samples) throw new InvalidDataException("Phonon sample count mismatch.");
            LastTimings = new(result.FirstAudioMilliseconds, result.TotalMilliseconds, result.Frames, result.Samples);
        }
        finally { state.Free(); }
    }

    /// <summary>Deliver native audio pieces on the calling thread. Return false from the callback to stop.</summary>
    public void Speak(AudioGenerationRequest request, Func<float[], bool> accept)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(accept);
        if (string.IsNullOrWhiteSpace(request.Text)) return;
        lock (_gate)
        {
            Prepare(request);
            Speak(request.Text, accept);
        }
    }

    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.Text)) yield break;
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var channel = Channel.CreateBounded<float[]>(new BoundedChannelOptions(4) { SingleReader = true, SingleWriter = true });
        Task worker = Task.Run(() =>
        {
            try
            {
                lock (_gate)
                {
                    stop.Token.ThrowIfCancellationRequested();
                    Prepare(request);
                    Speak(request.Text, frame =>
                    {
                        if (stop.IsCancellationRequested) return false;
                        try { channel.Writer.WriteAsync(frame, stop.Token).AsTask().GetAwaiter().GetResult(); return true; }
                        catch (OperationCanceledException) { return false; }
                    });
                }
                channel.Writer.TryComplete();
            }
            catch (Exception ex) { channel.Writer.TryComplete(ex); }
        });
        try
        {
            await foreach (var frame in channel.Reader.ReadAllAsync(ct)) yield return frame;
        }
        finally
        {
            stop.Cancel();
            await worker.ConfigureAwait(false);
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_handle == 0) return;
            Native.ptts_free(_handle);
            _handle = 0;
        }
    }

    private static bool CollectFrame(nint pcm, nuint count, nint user)
    {
        FrameSink? sink = null;
        try
        {
            if (count == 0) return true;
            sink = (FrameSink?)GCHandle.FromIntPtr(user).Target ?? throw new InvalidOperationException("Missing Phonon sample buffer.");
            var frame = new float[checked((int)count)];
            Marshal.Copy(pcm, frame, 0, frame.Length);
            sink.Samples += count;
            sink.Stopped = !sink.Accept(frame);
            return !sink.Stopped;
        }
        catch (Exception ex)
        {
            if (sink is not null) sink.Error = ex;
            return false;
        }
    }

    private static string LastError(nint handle)
    {
        nint error = Native.ptts_last_error(handle);
        return Marshal.PtrToStringUTF8(error) ?? "unknown native error";
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    [return: MarshalAs(UnmanagedType.I1)]
    private delegate bool FrameCallback(nint pcm, nuint count, nint user);

    [StructLayout(LayoutKind.Sequential)]
    private struct PttsResult
    {
        public uint Frames;
        public nuint Samples;
        public double FirstAudioMilliseconds;
        public double TotalMilliseconds;
    }

    private static class Native
    {
        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ptts_new")]
        internal static extern nint ptts_new([MarshalAs(UnmanagedType.LPUTF8Str)] string directory, uint unit, [MarshalAs(UnmanagedType.LPUTF8Str)] string language);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ptts_speak")]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool ptts_speak(nint handle, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, FrameCallback callback, nint user, out PttsResult result);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ptts_set_voice")]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool ptts_set_voice(nint handle, [MarshalAs(UnmanagedType.LPUTF8Str)] string voice);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ptts_set_seed")]
        internal static extern void ptts_set_seed(nint handle, ulong seed);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool ptts_set_temperature(nint handle, float temperature);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool ptts_set_options(nint handle, float cfg, nuint tokens, [MarshalAs(UnmanagedType.I1)] bool hasDuration, float duration,
            [MarshalAs(UnmanagedType.I1)] bool hasEos, float eos, nuint steps, nuint minFrames, nuint maxFrames, [MarshalAs(UnmanagedType.I1)] bool inline);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool ptts_set_language(nint handle, [MarshalAs(UnmanagedType.LPUTF8Str)] string language);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool ptts_add_voice(nint handle, [MarshalAs(UnmanagedType.LPUTF8Str)] string name, [MarshalAs(UnmanagedType.LPUTF8Str)] string path);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ptts_last_error")]
        internal static extern nint ptts_last_error(nint handle);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ptts_free")]
        internal static extern void ptts_free(nint handle);
    }
}
