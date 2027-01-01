using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// VoxCPM2 as one <see cref="ITextToSpeechPipeline"/>, from the one packed GGUF file. 48 kHz, 30 languages. The first VoxCPM (0.5B, 16 kHz, English and Chinese) runs here too: the file says which it is, and it
/// takes no description and no clip without its words. The voice is the model's own choice, or follows a description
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
    /// <summary>A sound that has this many patches (0.16 s each, 0.08 s in the first VoxCPM) for every word piece of the text has gone wrong, and is made again, three tries in all.</summary>
    internal const int PatchesPerToken = 6;
    private const int Tries = 3, MinPatches = 2;
    /// <summary>Frames of what was said before that the converter needs to go on without a click.</summary>
    private const int ContextFrames = 12;
    private const float Guidance = 2.0f;
    private const int ClipSampleRate = 16000;

    /// <summary>A stretch of sound and its words: what the next piece goes on from.</summary>
    private sealed record Spoken(string Text, float[][][] Patches);

    private readonly GgufModel _model;
    private readonly VoxCpm2Config _config;
    private readonly CpuBackend _backend = new();
    private readonly ForwardPass _language;
    private readonly VoxCpm2ResidualLm _residual;
    private readonly VoxCpm2StepProjectionWeights _projection;
    private readonly VoxCpm2DiTEstimatorWeights _estimator;
    private readonly VoxCpm2LocalEncoderWeights _patchEncoder;
    private readonly VoxCpm2AudioVaeDecoderWeights _vae;
    private readonly VoxCpm2TextTokenizer _tokenizer;

    public string Architecture => _config.IsFirst ? "VoxCPM" : "VoxCPM2";
    public int DefaultSampleRate => _config.Vae.OutputSampleRate;

    private VoxCpm2Pipeline(GgufModel model)
    {
        _model = model;
        _config = VoxCpm2Config.Read(model);
        var source = new AudioCppPackedTensorSource(model, _config.IsFirst ? VoxCpm2Config.NameAsInVoxCpm2 : null);
        _tokenizer = VoxCpm2TextTokenizer.LoadFromPackedGguf(model);
        float[] factors = _config.RopeFactors;
        var language = new VoxCpm2LlmTensorSource(source, _config.NumLayers, _config.HiddenDim, _config.NumHeads, _config.NumKvHeads, headDim: 2 * factors.Length, _config.FfnDim, _config.VocabSize,
            ropeTheta: 10000f, rmsNormEps: 1e-5f, embeddingScale: 1f, residualScale: 1f, logitScale: 1f, factors);
        _language = new ForwardPass(language, _backend, ArchitectureModelResolver.ResolveHyperparams(language.Metadata)) { SkipOutputProjection = true }; // only its states are read
        _residual = VoxCpm2ResidualLm.Load(source);
        _projection = VoxCpm2StepProjectionWeights.Load(source.GetTensor, _config.RoundingLevels, _config.Joins);
        _estimator = VoxCpm2DiTEstimatorWeights.Load(_config.EstimatorLayers, source, factors);
        _patchEncoder = VoxCpm2LocalEncoderWeights.Load(_config.PatchEncoderLayers, source, factors);
        _vae = VoxCpm2AudioVaeDecoderWeights.Load(_config.Vae, name => source.GetTensor($"audiovae_weights/{name}"), folded: _config.IsFirst);
    }

    /// <summary>Loads the packed GGUF (audio.cpp's <c>voxcpm2-q8_0.gguf</c>, or its <c>voxcpm-0.5b-q8_0-audiovae-f16.gguf</c>).</summary>
    public static VoxCpm2Pipeline Load(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException("VoxCPM checkpoint not found.", modelPath);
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
        if (_config.IsFirst && !string.IsNullOrWhiteSpace(request.Instructions)) throw new ArgumentException("The first VoxCPM takes no description of the voice; VoxCPM2 does.");
        if (_config.IsFirst && !string.IsNullOrEmpty(request.ReferenceAudioPath) && string.IsNullOrWhiteSpace(request.ReferenceText))
            throw new ArgumentException("The first VoxCPM copies a voice only with the words of its clip (the reference text); VoxCPM2 also does without.");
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
        if (_config.IsFirst) return ([], new Spoken(request.ReferenceText!, EncodeClip(WithoutSilence(mono), padLeft: true)));
        return (EncodeClip(mono, padLeft: false), string.IsNullOrWhiteSpace(request.ReferenceText) ? null : new Spoken(request.ReferenceText, EncodeClip(mono, padLeft: true)));
    }

    /// <summary>A clip without the silence around it, 0.1 s of which stays, as the makers of the first VoxCPM cut it: a stretch counts as silent 30 dB below the loudest value.</summary>
    internal static float[] WithoutSilence(float[] clip)
    {
        const int frame = 2048, hop = 512, kept = ClipSampleRate / 10;
        float least = clip.Max(MathF.Abs) * MathF.Pow(10, -30f / 20);
        int first = -1, last = -1;
        for (int at = 0, index = 0; at < clip.Length; at += hop, index++)
        {
            var part = clip.AsSpan(at, Math.Min(frame, clip.Length - at));
            if (MathF.Sqrt(TensorPrimitives.SumOfSquares<float>(part) / part.Length) >= least)
            {
                if (first < 0) first = index;
                last = index;
            }
            if (at + frame >= clip.Length) break;
        }
        return first < 0 || least == 0 ? clip : clip[Math.Max(0, first * hop - kept)..Math.Min(clip.Length, last * hop + frame + kept)];
    }

    /// <summary>A clip as patches. It is filled up with silence to whole patches: after it as the speaker, before it when the speech goes on from its end.</summary>
    private float[][][] EncodeClip(float[] mono, bool padLeft)
    {
        int patch = _config.Vae.EncoderRates.Aggregate(_config.PatchSize, (a, b) => a * b);
        var padded = new float[(mono.Length + patch - 1) / patch * patch];
        mono.CopyTo(padded, padLeft ? padded.Length - mono.Length : 0);
        return ToPatches(VoxCpm2AudioVaeDecoder.Encode(_config.Vae, _vae, padded), _config.Vae.LatentDim, _config.PatchSize);
    }

    private float[][][] MakePatches(string text, float[][][] clip, Spoken? before, int steps, Random rng)
    {
        var rows = new List<VoxCpm2Generator.PrefillRow>();
        void AddSound(float[][][] patches)
        {
            foreach (float[][] patch in patches)
                rows.Add(VoxCpm2Generator.PrefillRow.Audio(patch, VoxCpm2LocalEncoder.EncodePatch(_patchEncoder, patch, _config.HiddenDim)));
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
        if (rows.Count + most > _config.MaxRows)
            throw new ArgumentException($"The text and the reference clip are too long together for {Architecture} ({rows.Count} rows and up to {most} of speech; it takes {_config.MaxRows}).");
        for (int attempt = 1; ; attempt++)
        {
            _language.ResetCache();
            _residual.Reset();
            var patches = VoxCpm2Generator.GenerateWithPrompt(_language, _residual, _projection, _estimator, _patchEncoder, rows, most, steps, Guidance, MinPatches, rng, _config.PatchSize).Patches;
            if (patches.Length < tokens * PatchesPerToken || attempt == Tries) return patches;
        }
    }

    /// <summary>The sound of the new patches. The end of what came before goes through the converter too, and is cut off again.</summary>
    private float[] Decode(float[][][] before, float[][][] patches)
    {
        int most = ContextFrames / _config.PatchSize;
        float[][][] context = before.Length <= most ? before : before[^most..];
        var sound = VoxCpm2AudioVaeDecoder.Decode(_config.Vae, _vae, ToChannels([.. context, .. patches], _config.Vae.LatentDim), (context.Length + patches.Length) * _config.PatchSize);
        return sound[(context.Length * _config.Vae.DecoderRates.Aggregate(_config.PatchSize, (a, b) => a * b))..];
    }

    /// <summary>[channel, frame] to patches of [frame][channel].</summary>
    internal static float[][][] ToPatches(float[] channels, int dim, int size = VoxCpm2Generator.PatchSize)
    {
        int frames = channels.Length / dim;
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
