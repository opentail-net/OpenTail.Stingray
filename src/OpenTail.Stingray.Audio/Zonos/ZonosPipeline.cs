using static OpenTail.Stingray.Audio.Zonos.ZonosWeights;

namespace OpenTail.Stingray.Audio.Zonos;

/// <summary>
/// ZONOS3 Mini as one <see cref="ITextToSpeechPipeline"/>: <c>backbone-ptq.gguf</c> with <c>zac-keep2.gguf</c> and <c>spk-encoder.gguf</c> beside it (1.2 GB together), and ready voices under
/// <c>voices/</c>. 44.1 kHz. Speaks in a ready voice (<see cref="AudioGenerationRequest.Voice"/>), in one that it makes up, or in that of a clip
/// (<see cref="AudioGenerationRequest.ReferenceAudioPath"/>, no transcript needed). Settings and limits follow audio.cpp's <c>zonos3/session.cpp</c>.
/// </summary>
public sealed class ZonosPipeline : ITextToSpeechPipeline
{
    public const int DefaultSeed = 1234;
    /// <summary>The voice name that lets the model make one up for each seed.</summary>
    public const string RandomVoice = "random";

    /// <summary>Characters said in one go, and the frames (1/15 s each) that a piece may take, 40 s in all. A piece that has not ended by then is said again in two halves.</summary>
    internal const int PieceLength = 300, MaxFrames = 600;
    private const int ShortestPiece = 40, SilentCodes = ZonosPrompt.SilentFrames * Codebooks;
    /// <summary>What later pieces copy of the first one when the model made the voice up: 10 s.</summary>
    private const int VoiceFrames = 150;
    /// <summary>Rows after the first frame that is not said any more: the last codebook of the frame before it comes nine rows after its first.</summary>
    private const int RowsAfterEnd = Codebooks - 2;
    private const string VoiceFile = ".embedding.npy", UsualVoice = "Savannah";
    private static readonly float Gain = MathF.Pow(10, -3 / 20f), Knee = MathF.Pow(10, -1 / 20f);

    private readonly GgufModel _backbone, _decoderFile;
    private readonly string _folder;
    private readonly GgufTokenizer _tokenizer;
    private readonly ZonosWeights _weights;
    private readonly ZonosDecoder _decoder;
    private readonly Dictionary<string, string> _voices;
    private ZonosSpeakerEncoder? _listener;

    public string Architecture => "ZONOS3-Mini";
    public int DefaultSampleRate => ZonosDecoder.SampleRate;

    /// <summary>The ready voices, such as <c>Savannah_en-American_F_1</c>. The name alone is enough to ask for one.</summary>
    public IReadOnlyCollection<string> Voices => _voices.Keys;

    private ZonosPipeline(GgufModel backbone, GgufModel decoder, string folder)
    {
        (_backbone, _decoderFile, _folder) = (backbone, decoder, folder);
        _weights = new ZonosWeights(backbone);
        _decoder = new ZonosDecoder(decoder);
        var tokenizer = HuggingFaceTokenizerSource.FromJson(Encoding.UTF8.GetBytes(backbone.GetMetadata("zonos3.tokenizer.json", "")));
        _tokenizer = GgufTokenizer.FromSource(tokenizer.Source ?? throw new InvalidDataException("ZONOS3: the file's tokenizer cannot be read: " + string.Join("; ", tokenizer.Rejections.Select(r => r.Detail))));
        string voices = Path.Combine(folder, "voices");
        _voices = !Directory.Exists(voices) ? [] : Directory.EnumerateFiles(voices, "*" + VoiceFile, SearchOption.AllDirectories).Order(StringComparer.Ordinal)
            .GroupBy(file => Path.GetFileName(file)[..^VoiceFile.Length], StringComparer.OrdinalIgnoreCase).ToDictionary(files => files.Key, files => files.First(), StringComparer.OrdinalIgnoreCase);
    }

    /// <summary>Loads the folder of ZONOS3 Mini's GGUF files, or its <c>backbone-ptq.gguf</c>.</summary>
    public static ZonosPipeline Load(string modelPath)
    {
        string backbonePath = Directory.Exists(modelPath) ? Path.Combine(modelPath, "backbone-ptq.gguf") : modelPath, folder = Path.GetDirectoryName(Path.GetFullPath(backbonePath))!;
        string decoderPath = Path.Combine(folder, "zac-keep2.gguf");
        foreach (string path in (string[])[backbonePath, decoderPath])
            if (!File.Exists(path)) throw new FileNotFoundException($"ZONOS3 Mini needs {Path.GetFileName(path)}.", path);
        GgufModel? backbone = null, decoder = null;
        try
        {
            backbone = GgufModel.Open(backbonePath);
            decoder = GgufModel.Open(decoderPath);
            return new ZonosPipeline(backbone, decoder, folder);
        }
        catch
        {
            backbone?.Dispose();
            decoder?.Dispose();
            throw;
        }
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var pieces = TtsStreamingHelper.SplitToFit(Clean(request), piece => piece.Length <= PieceLength);
        var result = new AudioGenerationResult([.. Say(request, pieces, default).SelectMany(s => s)], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    /// <summary>One sentence at a time, all in one voice.</summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        var pieces = TtsStreamingHelper.Sentences(Clean(request)).SelectMany(sentence => TtsStreamingHelper.SplitToFit(sentence, piece => piece.Length <= PieceLength));
        foreach (float[] samples in Say(request, pieces, ct))
        {
            yield return samples;
            await Task.Yield();
        }
    }

    /// <summary>One line, with English numbers written out, as the model was taught.</summary>
    private static string Clean(AudioGenerationRequest request)
    {
        string line = string.Join(' ', request.Text.Split((char[])['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
        return request.Language is { Length: > 0 } language && !language.StartsWith("en", StringComparison.OrdinalIgnoreCase) ? line : EnglishNumbers.WriteOut(line);
    }

    private IEnumerable<float[]> Say(AudioGenerationRequest request, IEnumerable<string> pieces, CancellationToken ct)
    {
        var rng = new Random(request.Seed ?? DefaultSeed);
        float[]? speaker = string.IsNullOrEmpty(request.ReferenceAudioPath) ? ReadyVoice(request.Voice) : Listen(request.ReferenceAudioPath);
        int[]? voice = null;
        foreach (string piece in pieces.Where(p => !string.IsNullOrWhiteSpace(p)))
            foreach (int[] codes in TtsStreamingHelper.SayWhole(piece, ShortestPiece, text => Speak(text, speaker, voice, rng, ct)))
            {
                if (codes.Length <= SilentCodes) continue;
                if (speaker is null) voice ??= codes[SilentCodes..Math.Min(codes.Length, SilentCodes + VoiceFrames * Codebooks)];
                yield return Sound(codes);
            }
    }

    /// <summary>The speech of one piece as codes, [frame, codebook], after the silence that the prompt began, and whether it ended.</summary>
    private (int[] Codes, bool Ended) Speak(string piece, float[]? speaker, int[]? voice, Random rng, CancellationToken ct)
    {
        var prompt = ZonosPrompt.Build(_weights, _tokenizer.Encode(piece), speaker, voice);
        var network = new ZonosBackbone(_weights, prompt.Rows + MaxFrames + RowsAfterEnd);
        var sampler = new ZonosSampler(rng);
        float[] scores = network.Read(prompt.Ids, prompt.Replaced);
        List<int[]> rows = [.. prompt.Ids.Chunk(Codebooks + 1).TakeLast(ZonosPrompt.SilentFrames)];
        int end = -1, last = rows.Count + MaxFrames - 1;
        using var writing = SimdKernels.ForWriting(); // the threads stay awake between the rows
        while (true)
        {
            ct.ThrowIfCancellationRequested();
            int row = rows.Count;
            int[] codes = sampler.Next(scores, started: row + 1);
            rows.Add(codes);
            if (end < 0 && Array.LastIndexOf(codes, EndId) is >= 0 and var book) end = row - book;
            if (row >= (end >= 0 ? end + RowsAfterEnd : last)) break;
            scores = network.Read([.. codes, TextPad]);
        }
        return (Align(rows, end), end >= 0);
    }

    /// <summary>Frames from rows in which codebook c runs c rows behind: frame f is whole once row f + 9 is there.</summary>
    private static int[] Align(List<int[]> rows, int end)
    {
        int frames = Math.Min(end < 0 ? int.MaxValue : end, rows.Count - (Codebooks - 1));
        var codes = new int[Math.Max(0, frames) * Codebooks];
        for (int i = 0; i < codes.Length; i++) codes[i] = Math.Min(rows[i / Codebooks + i % Codebooks][i % Codebooks], CodebookSize - 1);
        return codes;
    }

    /// <summary>The sound of a piece. The decoder hears the silence first, which is then cut off.</summary>
    private float[] Sound(int[] codes)
    {
        float[] sound = _decoder.Decode(codes)[(ZonosPrompt.SilentFrames * ZonosDecoder.SamplesPerFrame)..];
        for (int i = 0; i < sound.Length; i++)
        {
            float value = sound[i] * Gain, size = Math.Abs(value);
            sound[i] = size <= Knee ? value : MathF.CopySign(Knee + (1 - Knee) * MathF.Tanh((size - Knee) / (1 - Knee)), value);
        }
        return sound;
    }

    /// <summary>The numbers of a ready voice, or null for one that the model makes up. <c>af_heart</c> is what a request without a voice carries.</summary>
    private float[]? ReadyVoice(string? name)
    {
        bool usual = string.IsNullOrWhiteSpace(name) || name == "af_heart";
        if (RandomVoice.Equals(name, StringComparison.OrdinalIgnoreCase) || (usual && _voices.Count == 0)) return null;
        string wanted = usual ? UsualVoice : name!.Trim();
        string? file = _voices.TryGetValue(wanted, out string? exact) ? exact : _voices.FirstOrDefault(v => v.Key.StartsWith(wanted + "_", StringComparison.OrdinalIgnoreCase)).Value;
        if (file is null && usual) file = _voices.First().Value;
        return file is not null ? NumpyFile.ReadFloats(file, SpeakerDim) : throw new ArgumentException(_voices.Count == 0
            ? $"ZONOS3 has no voice '{wanted}': there is no folder 'voices' beside its files. Leave the voice out for one that the model makes up."
            : $"ZONOS3 has no voice '{wanted}'. Its voices: {string.Join(", ", _voices.Keys)}, or {RandomVoice} for one that the model makes up.");
    }

    private float[] Listen(string path)
    {
        var (samples, rate, channels) = WavReader.ReadWav(path);
        if (channels > 1) samples = [.. samples.Chunk(channels).Select(frame => frame.Average())];
        if (_listener is null)
        {
            string file = Path.Combine(_folder, "spk-encoder.gguf");
            if (!File.Exists(file)) throw new FileNotFoundException("ZONOS3 needs spk-encoder.gguf beside its other files to copy the voice of a clip.", file);
            using var model = GgufModel.Open(file);
            _listener = new ZonosSpeakerEncoder(model);
        }
        return _listener.Embed(samples, rate);
    }

    public void Dispose()
    {
        _backbone.Dispose();
        _decoderFile.Dispose();
    }
}
