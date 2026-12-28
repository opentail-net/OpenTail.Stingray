using System.Runtime.InteropServices;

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
    public IReadOnlyList<string> Voices { get; }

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
        if (request.Speed != 1f) throw new NotSupportedException("Phonon speed control is not exposed by its native C interface yet.");
        if (request.ReferenceAudioPath is not null || request.ReferenceText is not null)
            throw new NotSupportedException("This Phonon checkpoint does not provide voice cloning.");
        if (request.Instructions is not null) throw new NotSupportedException("Phonon does not accept free-text voice instructions.");

        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_handle == 0, this);
            if (request.Seed is int seed) Native.ptts_set_seed(_handle, unchecked((ulong)(long)seed));
            string voice = request.Voice is "af_heart" or "phonon-default" ? _defaultVoice : FindVoice(request.Voice, Voices);
            if (!Native.ptts_set_voice(_handle, voice))
                throw new ArgumentException($"Phonon voice '{voice}' is unavailable: {LastError(_handle)}", nameof(request));

            var samples = new List<float>();
            GCHandle state = GCHandle.Alloc(samples);
            try
            {
                if (!Native.ptts_speak(_handle, request.Text, s_callback, GCHandle.ToIntPtr(state), out PttsResult result))
                    throw new InvalidOperationException($"Phonon failed to synthesize speech: {LastError(_handle)}");
                if (result.Samples != (nuint)samples.Count)
                    throw new InvalidDataException($"Phonon reported {result.Samples} samples but delivered {samples.Count}.");
                var output = samples.ToArray();
                if (request.OutputPath is { Length: > 0 } path) new AudioGenerationResult(output, DefaultSampleRate).SaveWav(path);
                return new AudioGenerationResult(output, DefaultSampleRate);
            }
            finally
            {
                state.Free();
            }
        }
    }

    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default) =>
        TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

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
        try
        {
            if (count == 0) return true;
            var samples = (List<float>?)GCHandle.FromIntPtr(user).Target ?? throw new InvalidOperationException("Missing Phonon sample buffer.");
            var frame = new float[checked((int)count)];
            Marshal.Copy(pcm, frame, 0, frame.Length);
            samples.AddRange(frame);
            return true;
        }
        catch
        {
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

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ptts_last_error")]
        internal static extern nint ptts_last_error(nint handle);

        [DllImport(NativeLibrary, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ptts_free")]
        internal static extern void ptts_free(nint handle);
    }
}
