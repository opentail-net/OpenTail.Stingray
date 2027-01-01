using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// VoxCPM2 as one <see cref="ITextToSpeechPipeline"/>, from the one packed GGUF file. 48 kHz, 30 languages. The voice is the model's own choice, or follows a description
/// (<see cref="AudioGenerationRequest.Instructions"/>, written in brackets before the text as its makers do), or copies a clip (<see cref="AudioGenerationRequest.ReferenceAudioPath"/>);
/// with the clip's transcript the model goes on from the clip, which its makers call the closest copy. Limits, retries and long texts follow audio.cpp's <c>voxcpm2/session.cpp</c> and
/// <c>generator.cpp</c>. The noise comes from .NET's own generator, so a seed does not give the reference's voice.
/// </summary>
public sealed partial class VoxCpm2Pipeline : ITextToSpeechPipeline
{
    /// <summary>The reference's defaults: steps for each patch, and the seed.</summary>
    public const int DefaultSteps = 10, DefaultSeed = 1234;

    /// <summary>Characters said in one go. A longer text goes on from the piece before it.</summary>
    internal const int PieceLength = 2048;
    /// <summary>A sound that has this many patches (0.16 s each) for every word piece of the text has gone wrong, and is made again, three tries in all.</summary>
    internal const int PatchesPerToken = 6;
    private const int Tries = 3, MinPatches = 2, MaxRows = 8192;
    /// <summary>Patches of what was said before that the converter needs to go on without a click.</summary>
    private const int ContextPatches = 3;
    private const float Guidance = 2.0f;
    private const int ClipSampleRate = 16000;

    /// <summary>A stretch of sound and its words: what the next piece goes on from.</summary>
    private sealed record Spoken(string Text, float[][][] Patches);

    private readonly GgufModel _model;
    private readonly CpuBackend _backend = new();
    private readonly ForwardPass _language;
    private readonly VoxCpm2ResidualLm _residual;
    private readonly VoxCpm2StepProjectionWeights _projection;
    private readonly VoxCpm2DiTEstimatorWeights _estimator;
    private readonly VoxCpm2LocalEncoderWeights _patchEncoder;
    private readonly VoxCpm2AudioVaeConfig _vaeConfig = VoxCpm2AudioVaeConfig.VoxCpm2;
    private readonly VoxCpm2AudioVaeDecoderWeights _vae;
    private readonly VoxCpm2TextTokenizer _tokenizer;

    public string Architecture => "VoxCPM2";
    public int DefaultSampleRate => _vaeConfig.OutputSampleRate;

    private VoxCpm2Pipeline(GgufModel model)
    {
        _model = model;
        var source = new AudioCppPackedTensorSource(model);
        _tokenizer = VoxCpm2TextTokenizer.LoadFromPackedGguf(model);
        var language = new VoxCpm2LlmTensorSource(source, numLayers: 28, hiddenDim: VoxCpm2Generator.HiddenDim, numHeads: 16, numKvHeads: 2, headDim: 128, ffDim: 6144,
            vocabSize: 73448, ropeTheta: 10000f, rmsNormEps: 1e-5f, embeddingScale: 1f, residualScale: 1f, logitScale: 1f);
        _language = new ForwardPass(language, _backend, ArchitectureModelResolver.ResolveHyperparams(language.Metadata)) { SkipOutputProjection = true }; // only its states are read
        _residual = VoxCpm2ResidualLm.Load(source);
        _projection = VoxCpm2StepProjectionWeights.Load(source.GetTensor);
        _estimator = VoxCpm2DiTEstimatorWeights.Load(numLayers: 12, source);
        _patchEncoder = VoxCpm2LocalEncoderWeights.Load(numLayers: 12, source);
        _vae = VoxCpm2AudioVaeDecoderWeights.Load(_vaeConfig, name => source.GetTensor($"audiovae_weights/{name}"));
    }

    /// <summary>Loads the packed GGUF (audio.cpp's <c>voxcpm2-q8_0.gguf</c>).</summary>
    public static VoxCpm2Pipeline Load(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException("VoxCPM2 checkpoint not found.", modelPath);
        var model = GgufModel.Open(modelPath);
        try { return new VoxCpm2Pipeline(model); }
        catch { model.Dispose(); throw; }
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var pieces = TtsStreamingHelper.SplitToFit(request.Text, piece => piece.Length <= PieceLength);
        var result = new AudioGenerationResult([.. Say(request, pieces, default).SelectMany(s => s)], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    /// <summary>One sentence at a time, each going on from the one before.</summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        foreach (float[] samples in Say(request, TtsStreamingHelper.Sentences(request.Text), ct))
        {
            yield return samples;
            await Task.Yield();
        }
    }

    private IEnumerable<float[]> Say(AudioGenerationRequest request, IEnumerable<string> pieces, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(request.Text)) yield break;
        var rng = new Random(request.Seed ?? DefaultSeed);
        var (clip, before) = ReadClip(request);
        string description = Description(request.Instructions);
        foreach (string piece in pieces)
        {
            ct.ThrowIfCancellationRequested();
            string text = Spaces().Replace(description + piece, " ");
            description = ""; // the voice goes on by itself
            var said = new Spoken(text, MakePatches(text, clip, before, request.Steps ?? DefaultSteps, rng));
            yield return Decode(before?.Patches ?? [], said.Patches);
            before = said;
        }
    }

    /// <summary>The voice description in the form the model was trained on: in brackets, before the text.</summary>
    internal static string Description(string? instructions)
    {
        string text = (instructions ?? "").Trim();
        return text.Length == 0 ? "" : text.StartsWith('(') && text.EndsWith(')') ? text : $"({text})";
    }

    /// <summary>The clip to copy: always as the speaker, and with a transcript also as the start of what is being said.</summary>
    private (float[][][] Speaker, Spoken? Before) ReadClip(AudioGenerationRequest request)
    {
        if (string.IsNullOrEmpty(request.ReferenceAudioPath)) return ([], null);
        var (samples, rate, channels) = WavReader.ReadWav(request.ReferenceAudioPath);
        float[] mono = AudioResampler.Resample(channels == 1 ? samples : AudioDownmixer.DownmixToMono(samples, channels), rate, ClipSampleRate);
        if (mono.Length == 0) throw new ArgumentException("The reference clip holds no sound.");
        return (EncodeClip(mono, padLeft: false), string.IsNullOrWhiteSpace(request.ReferenceText) ? null : new Spoken(request.ReferenceText, EncodeClip(mono, padLeft: true)));
    }

    /// <summary>A clip as patches. It is filled up with silence to whole patches: after it as the speaker, before it when the speech goes on from its end.</summary>
    private float[][][] EncodeClip(float[] mono, bool padLeft)
    {
        int patch = _vaeConfig.EncoderRates.Aggregate(VoxCpm2Generator.PatchSize, (a, b) => a * b);
        var padded = new float[(mono.Length + patch - 1) / patch * patch];
        mono.CopyTo(padded, padLeft ? padded.Length - mono.Length : 0);
        return ToPatches(VoxCpm2AudioVaeDecoder.Encode(_vaeConfig, _vae, padded), _vaeConfig.LatentDim);
    }

    private float[][][] MakePatches(string text, float[][][] clip, Spoken? before, int steps, Random rng)
    {
        var rows = new List<VoxCpm2Generator.PrefillRow>();
        void AddSound(float[][][] patches)
        {
            foreach (float[][] patch in patches)
                rows.Add(VoxCpm2Generator.PrefillRow.Audio(patch, VoxCpm2LocalEncoder.EncodePatch(_patchEncoder, patch, VoxCpm2Generator.HiddenDim)));
        }
        if (clip.Length > 0)
        {
            rows.Add(VoxCpm2Generator.PrefillRow.Text(_tokenizer.ReferenceAudioStartTokenId));
            AddSound(clip);
            rows.Add(VoxCpm2Generator.PrefillRow.Text(_tokenizer.ReferenceAudioEndTokenId));
        }
        foreach (int id in _tokenizer.Encode(before?.Text + text)) rows.Add(VoxCpm2Generator.PrefillRow.Text(id));
        rows.Add(VoxCpm2Generator.PrefillRow.Text(_tokenizer.AudioStartTokenId));
        AddSound(before?.Patches ?? []);

        int tokens = _tokenizer.Encode(text).Count, most = tokens * PatchesPerToken + 10;
        if (rows.Count + most > MaxRows)
            throw new ArgumentException($"The text and the reference clip are too long together for VoxCPM2 ({rows.Count} rows and up to {most} of speech; it takes {MaxRows}).");
        for (int attempt = 1; ; attempt++)
        {
            _language.ResetCache();
            _residual.Reset();
            var patches = VoxCpm2Generator.GenerateWithPrompt(_language, _residual, _projection, _estimator, _patchEncoder, rows, most, steps, Guidance, MinPatches, rng).Patches;
            if (patches.Length < tokens * PatchesPerToken || attempt == Tries) return patches;
        }
    }

    /// <summary>The sound of the new patches. The end of what came before goes through the converter too, and is cut off again.</summary>
    private float[] Decode(float[][][] before, float[][][] patches)
    {
        float[][][] context = before.Length <= ContextPatches ? before : before[^ContextPatches..];
        var sound = VoxCpm2AudioVaeDecoder.Decode(_vaeConfig, _vae, ToChannels([.. context, .. patches], _vaeConfig.LatentDim), (context.Length + patches.Length) * VoxCpm2Generator.PatchSize);
        return sound[(context.Length * _vaeConfig.DecoderRates.Aggregate(VoxCpm2Generator.PatchSize, (a, b) => a * b))..];
    }

    /// <summary>[channel, frame] to patches of [frame][channel].</summary>
    internal static float[][][] ToPatches(float[] channels, int dim)
    {
        int frames = channels.Length / dim, size = VoxCpm2Generator.PatchSize;
        return [.. Enumerable.Range(0, frames / size).Select(p => Enumerable.Range(p * size, size).Select(f => Enumerable.Range(0, dim).Select(c => channels[c * frames + f]).ToArray()).ToArray())];
    }

    /// <summary>Patches of [frame][channel] to [channel, frame].</summary>
    internal static float[] ToChannels(float[][][] patches, int dim)
    {
        float[][] frames = [.. patches.SelectMany(patch => patch)];
        var channels = new float[dim * frames.Length];
        for (int f = 0; f < frames.Length; f++)
            for (int c = 0; c < dim; c++) channels[c * frames.Length + f] = frames[f][c];
        return channels;
    }

    [GeneratedRegex(@"\s+")]
    private static partial Regex Spaces();

    public void Dispose()
    {
        _language.Dispose();
        _backend.Dispose();
        _model.Dispose();
    }
}
