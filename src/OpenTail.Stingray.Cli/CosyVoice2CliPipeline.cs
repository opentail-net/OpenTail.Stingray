using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.CosyVoice;

namespace OpenTail.Stingray.Cli;

/// <summary>Connects the native CosyVoice 2 stages to the TTS command.</summary>
internal sealed class CosyVoice2CliPipeline(CosyVoice2Pipeline pipeline) : ITextToSpeechPipeline
{
    public string Architecture => "CosyVoice 2";
    public int DefaultSampleRate => pipeline.SampleRate;

    public static CosyVoice2CliPipeline Load(string llm, string? tokenizer, string? flow, string? hift,
        string? campplus, string? speechTokenizer)
    {
        if (tokenizer is null || flow is null || hift is null)
            throw new ArgumentException("CosyVoice 2 requires --tokenizer, --cosy-flow and --cosy-hift.");
        return new(CosyVoice2Pipeline.Load(llm, tokenizer, flow, hift, campplus, speechTokenizer));
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        var samples = new List<float>();
        foreach (string piece in TtsStreamingHelper.SplitToFit(request.Text, text => text.Length <= 400))
        {
            if (samples.Count > 0) samples.AddRange(new float[DefaultSampleRate / 5]);
            samples.AddRange(pipeline.Generate(piece, odeSteps: request.Steps ?? 10, seed: request.Seed,
                referenceAudioPath: request.ReferenceAudioPath, referenceText: request.ReferenceText));
        }
        var result = new AudioGenerationResult([.. samples], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default) =>
        TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

    public void Dispose() => pipeline.Dispose();
}
