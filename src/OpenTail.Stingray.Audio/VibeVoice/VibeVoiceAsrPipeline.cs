using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.VibeVoice;

/// <summary>
/// The VibeVoice recognisers as one <see cref="ISpeechToTextPipeline"/>; which one it is stands in the file.
/// <para><b>VibeVoice ASR Streaming</b> (1.5B or 7B, audio.cpp's packed GGUF) writes speech down while it is spoken. Every 2.9 s it hears a piece of 3.5 s: 22 new frames of 0.13 s and 4 to
/// look ahead. A language model reads them after all that it has heard and written so far, and adds the words and who says them (audio.cpp's <c>vibevoice_asr/session.cpp</c>, <c>run_streaming_model</c>).</para>
/// <para><b>VibeVoice ASR</b> (7B, audio.cpp's packed GGUF) and <b>VibeVoice ASR BitNet</b> (1.5B with weights of three values, CrispASR's GGUF) hear up to 20 minutes, and up to one,
/// before they write anything (<c>run_single</c>; audio.cpp's <c>vibeasr/session.cpp</c>). The 7B gives every sentence its times and its speaker; BitNet gives the words alone, also when it is asked for more.</para>
/// </summary>
public sealed partial class VibeVoiceAsrPipeline : ISpeechToTextPipeline
{
    /// <summary>The most tokens that a piece may become: more is a model that does not end.</summary>
    private const int MostTokens = 256;
    /// <summary>About 40 minutes of speech. After those the model starts afresh, and with it the order of the speakers.</summary>
    private const int Context = 32768;
    private const int Seed = 1234;
    /// <summary>What a model that hears everything first is given at once. BitNet loses the thread of a long recording: of eleven minutes in one piece it wrote seven sentences and
    /// ended, so it gets a minute at a time. Words off in our runs of the leaderboard's two recordings: 25 and 76 at 60 s, 39 and 109 at 30 s (where CrispASR cuts); 1,264 on the
    /// second at 120 s.</summary>
    private int LongestPiece => (_bitNet ? 60 : 1200) * SampleRate;
    private const int ImStart = 151644, ImEnd = 151645, EndOfText = 151643, SpeechStart = 151646, SpeechEnd = 151647, Assistant = 77091, NewLine = 198;
    private const string Instruction = "You are a helpful assistant that transcribes audio input into text output. Please transcribe the following audios streamingly with these keys: speaker, content";

    private readonly GgufModel _model;
    private readonly CpuBackend _backend = new();
    private readonly GgufTokenizer _tokenizer;
    private readonly VibeVoiceAsrWeights _weights;
    private readonly ForwardPass _language;
    private readonly int _pieceEnd;
    /// <summary>Samples of a piece of a model that writes while it hears, and how far it looks ahead. 0 for a model that hears everything first.</summary>
    private readonly int _newSamples, _aheadSamples;
    private readonly bool _bitNet;

    public string Architecture => _bitNet ? "VibeVoice-ASR-BitNet" : _newSamples > 0 ? "VibeVoice-ASR-Streaming" : "VibeVoice-ASR";
    public int SampleRate => VibeVoiceTtsWeights.SampleRate;

    private VibeVoiceAsrPipeline(GgufModel model)
    {
        _model = model;
        TokenizerSource tokens;
        _bitNet = model.Metadata.TryGetValue("general.architecture", out var architecture) && architecture is "vibevoice-asr";
        if (_bitNet)
        {
            string[] words = [.. ((object[])model.Metadata["tokenizer.ggml.tokens"]).Cast<string>()];
            tokens = new TokenizerSource
            {
                Tokens = words,
                Merges = VocabularyMerges.Recover(words.AsSpan(0, EndOfText)),
                ModelFamily = "gpt2",
                TokenizerPre = "qwen2",
                AdditionalSpecialTokens = new Dictionary<string, int> { ["<|endoftext|>"] = EndOfText, ["<|im_start|>"] = ImStart, ["<|im_end|>"] = ImEnd },
            };
            _weights = VibeVoiceAsrWeights.FromCrispAsr(model);
        }
        else
        {
            var read = HuggingFaceTokenizerSource.FromJson(AudioCppEmbeddedFiles.Get(model, "tokenizer.json"));
            tokens = read.Source ?? throw new InvalidDataException($"VibeVoice ASR's tokenizer cannot be read: {string.Join("; ", read.Rejections)}");
            // Only a model that writes while it hears has this file.
            using var processor = JsonDocument.Parse(AudioCppEmbeddedFiles.TryGet(model, "preprocessor_config.json", out var settings) ? settings : "{}"u8.ToArray());
            if (processor.RootElement.TryGetProperty("chunk_frames", out var frames) && processor.RootElement.TryGetProperty("lookahead_frames", out var ahead))
            {
                _newSamples = frames.GetInt32() * VibeVoiceTtsWeights.SamplesPerFrame;
                _aheadSamples = ahead.GetInt32() * VibeVoiceTtsWeights.SamplesPerFrame;
                _pieceEnd = tokens.AdditionalSpecialTokens.TryGetValue("<|text_chunk_end|>", out int id) ? id : throw new InvalidDataException("VibeVoice ASR's tokenizer has no <|text_chunk_end|>.");
            }
            _weights = VibeVoiceAsrWeights.FromAudioCpp(model);
        }
        _tokenizer = GgufTokenizer.FromSource(tokens);
        _language = new ForwardPass(_weights.Language, _backend, ArchitectureModelResolver.ResolveHyperparams(_weights.Language.Metadata), Context) { PromptsInFloat = true };
    }

    /// <summary>Loads audio.cpp's <c>vibevoice-asr-streaming-1.5b-q8_0.gguf</c> or <c>vibevoice-asr-q8_0.gguf</c>, or CrispASR's <c>vibevoice-asr-bitnet-both-q5.gguf</c>.</summary>
    public static VibeVoiceAsrPipeline Load(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException("VibeVoice ASR model not found.", modelPath);
        var model = GgufModel.Open(modelPath);
        try { return new VibeVoiceAsrPipeline(model); }
        catch { model.Dispose(); throw; }
    }

    public SpeechToTextResult Transcribe(SpeechToTextRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        string language = request.Language is null or "auto" ? string.Empty : request.Language; // the model finds the language itself, and does not say which
        if (request.AudioSamples is not { Length: > 0 } samples) return new SpeechToTextResult(string.Empty, language, TimeSpan.Zero, []);
        float[] sound = request.SampleRate == SampleRate ? samples : AudioResampler.Resample(samples, request.SampleRate, SampleRate);
        if (_newSamples == 0) return new SpeechToTextResult(string.Join(' ', Whole(sound, request, out var found)), language, TimeSpan.FromSeconds((double)sound.Length / SampleRate), found);
        var listener = new Listener(this, request);
        var segments = new List<SpeechSegment>();
        int pieces = (sound.Length + _newSamples - 1) / _newSamples;
        for (int i = 0; i < pieces; i++)
        {
            request.Cancellation.ThrowIfCancellationRequested();
            segments.AddRange(listener.Hear(sound.AsSpan(i * _newSamples)));
            if (pieces > 1) request.Progress?.Invoke(i + 1, pieces);
            SpentMemory.Release();
        }
        return new SpeechToTextResult(string.Join(' ', segments.Select(segment => segment.Text)), language, TimeSpan.FromSeconds((double)sound.Length / SampleRate), segments);
    }

    /// <summary>A recording for a model that hears before it writes, in as few pieces as it can take, cut at quiet places.</summary>
    private List<string> Whole(float[] sound, SpeechToTextRequest request, out List<SpeechSegment> segments)
    {
        var texts = new List<string>();
        segments = [];
        var pieces = CohereTranscribe.CohereTranscribeChunking.Plan(sound, LongestPiece, 5 * SampleRate, SampleRate / 10);
        for (int i = 0; i < pieces.Count; i++)
        {
            request.Cancellation.ThrowIfCancellationRequested();
            var (first, last) = pieces[i];
            float[] part = VibeVoiceAudioNormalizer.Normalize(sound[first..last]);
            double start = (double)first / SampleRate, seconds = (double)part.Length / SampleRate;
            var said = VibeVoicePostprocessor.Decode(Answer(part, seconds, request));
            if (said.Text.Length > 0) texts.Add(said.Text);
            foreach (var segment in said.Segments)
                segments.Add(new SpeechSegment
                {
                    Id = segments.Count,
                    Start = TimeSpan.FromSeconds(start + Math.Min(segment.StartTime, seconds)),
                    End = TimeSpan.FromSeconds(start + Math.Min(segment.EndTime, seconds)),
                    Text = segment.Text,
                    Speaker = int.TryParse(segment.SpeakerId, out int speaker) ? new SpeakerTurn(speaker, default, default).Name : null,
                });
            if (said.Segments.Count == 0 && said.Text.Length > 0)
                segments.Add(new SpeechSegment { Id = segments.Count, Start = TimeSpan.FromSeconds(start), End = TimeSpan.FromSeconds(start + seconds), Text = said.Text });
            if (pieces.Count > 1) request.Progress?.Invoke(i + 1, pieces.Count);
            SpentMemory.Release();
        }
        return texts;
    }

    private string Answer(float[] sound, double seconds, SpeechToTextRequest request)
    {
        string length = seconds.ToString("F2", System.Globalization.CultureInfo.InvariantCulture), expected = Expected(request);
        string please = _bitNet ? "lease transcribe it." : "lease transcribe it with these keys: Start time, End time, Speaker ID, Content";
        // "You are a helpful assistant that transcribes audio input into text output in JSON format."
        int[] before = [ImStart, 8948, 198, 2610, 525, 264, 10950, 17847, 429, 1356, 55136, 7699, 1946, 1119, 1467, 2550, 304, 4718, 3561, 13, ImEnd, 198, ImStart, 872, 198, SpeechStart];
        int[] after = [SpeechEnd, .. _tokenizer.Encode($"\nThis is a {length} seconds audio, {(expected.Length > 0 ? $"with extra info: {expected}\n\nP" : "p")}{please}"), ImEnd, NewLine, ImStart, Assistant, NewLine];
        _language.ResetCache();
        int position = 0;
        var written = Write(before, _weights.Hear(sound, _bitNet ? null : new Random(Seed)), after, ref position, most: Math.Min(200 + (int)(20 * seconds), Context - 1), ends: (ImEnd, EndOfText));
        return _tokenizer.Decode(written.Where(token => token < EndOfText));
    }

    private static string Expected(SpeechToTextRequest request) =>
        string.Join(", ", request.ExpectedWords.Prepend(request.InitialPrompt).Where(words => !string.IsNullOrWhiteSpace(words)));

    /// <summary>Reads some tokens, what was heard and more tokens, and gives the likeliest answer up to one of two tokens that end it.</summary>
    private List<int> Write(ReadOnlySpan<int> before, ReadOnlySpan<float> heard, ReadOnlySpan<int> after, ref int position, int most, (int, int) ends)
    {
        int hidden = _weights.HiddenSize, count = before.Length + heard.Length / hidden + after.Length;
        if (position + count > Context) throw new ArgumentException($"VibeVoice ASR reads up to {Context} tokens at a time, and this recording with its words makes {count}.");
        var rows = new float[count * hidden];
        for (int i = 0; i < before.Length; i++) _language.TokenEmbedding(before[i], rows.AsSpan(i * hidden, hidden));
        heard.CopyTo(rows.AsSpan(before.Length * hidden));
        for (int i = 0; i < after.Length; i++) _language.TokenEmbedding(after[i], rows.AsSpan((count - after.Length + i) * hidden, hidden));

        var scores = _language.PrefillEmbeddings(rows, count, position);
        position += count;
        var written = new List<int>();
        while (written.Count < most && position < Context)
        {
            int next = VibeVoiceSampling.ArgmaxToken(scores, compareBf16: false);
            if (next == ends.Item1 || next == ends.Item2) break;
            written.Add(next);
            scores = _language.Forward(next, position++);
        }
        return written;
    }

    /// <summary>The words of a recording that is still going on: each piece as soon as its 3.5 s are there, knowing all that went before.</summary>
    public async IAsyncEnumerable<SpeechSegment> TranscribeStreamAsync(
        IAsyncEnumerable<ReadOnlyMemory<float>> audioStream,
        SpeechToTextRequest baseRequest,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        if (_newSamples == 0)
        {
            await foreach (var segment in SpeechStreamWindows.TranscribeAsync(this, audioStream, baseRequest, windowSeconds: 30, ct)) yield return segment;
            yield break;
        }
        int rate = baseRequest.SampleRate > 0 ? baseRequest.SampleRate : SampleRate;
        var listener = new Listener(this, baseRequest);
        var waiting = new List<float>();
        long taken = 0; // samples of the stream that are done with
        int piece = 0;
        int Until(long samples) => checked((int)(samples * rate / SampleRate - taken));

        List<SpeechSegment> Hear()
        {
            int length = Math.Min(waiting.Count, Until((long)piece * _newSamples + _newSamples + _aheadSamples));
            float[] sound = [.. waiting[..length]];
            var words = listener.Hear(rate == SampleRate ? sound : AudioResampler.Resample(sound, rate, SampleRate));
            int done = Math.Min(waiting.Count, Until(++piece * (long)_newSamples));
            waiting.RemoveRange(0, done);
            taken += done;
            return words;
        }

        await foreach (var chunk in audioStream.WithCancellation(ct))
        {
            waiting.AddRange(chunk.Span);
            while (waiting.Count >= Until((long)piece * _newSamples + _newSamples + _aheadSamples))
            {
                ct.ThrowIfCancellationRequested();
                foreach (var segment in Hear()) yield return segment;
            }
        }
        while (waiting.Count > 0)
        {
            ct.ThrowIfCancellationRequested();
            foreach (var segment in Hear()) yield return segment;
        }
    }

    /// <summary>One recording: what the model has heard and written of it.</summary>
    private sealed class Listener
    {
        private readonly VibeVoiceAsrPipeline _p;
        private readonly int[] _prompt;
        private readonly Random _noise = new(Seed);
        private int _position, _pieces, _segments;
        private string? _speaker;

        public Listener(VibeVoiceAsrPipeline pipeline, SpeechToTextRequest request)
        {
            _p = pipeline;
            string expected = Expected(request);
            _prompt = [.. pipeline._tokenizer.Encode(Instruction + (expected.Length > 0 ? " and extra info: " + expected : "") + "\n")];
        }

        /// <summary>The words of the next piece. <paramref name="sound"/> starts with it; what lies behind the look ahead is not read yet, and what is missing at the end is silence.</summary>
        public List<SpeechSegment> Hear(ReadOnlySpan<float> sound)
        {
            var piece = new float[_p._newSamples + _p._aheadSamples];
            int there = Math.Min(sound.Length, piece.Length);
            sound[..there].CopyTo(piece);
            var start = TimeSpan.FromSeconds((double)_pieces * _p._newSamples / _p.SampleRate);
            var end = start + TimeSpan.FromSeconds((double)Math.Min(there, _p._newSamples) / _p.SampleRate);
            _pieces++;

            var found = new List<SpeechSegment>();
            foreach (var (speaker, text) in BySpeaker(Write(piece)))
            {
                if (speaker is not null) _speaker = speaker;
                if (text.Length > 0) found.Add(new SpeechSegment { Id = _segments++, Start = start, End = end, Text = text, Speaker = _speaker });
            }
            return found;
        }

        private string Write(float[] piece)
        {
            float[] heard = _p._weights.Hear(piece, _noise);
            if (_position + _prompt.Length + heard.Length / _p._weights.HiddenSize + 2 + MostTokens > Context) _position = 0;
            if (_position == 0) _p._language.ResetCache();
            // The mark that ends a piece's words is read together with the next piece.
            int[] before = _position == 0 ? [.. _prompt, SpeechStart] : [_p._pieceEnd, SpeechStart];
            return _p._tokenizer.Decode(_p.Write(before, heard, [SpeechEnd], ref _position, MostTokens, (_p._pieceEnd, EndOfText)).Where(token => token < EndOfText));
        }
    }

    /// <summary>The words that each speaker adds, in order. The model writes "Speaker 0:" when someone starts; words without that go on with whoever spoke last (null).</summary>
    internal static IEnumerable<(string? Speaker, string Text)> BySpeaker(string text)
    {
        int from = 0;
        string? speaker = null;
        foreach (Match label in SpeakerLabel().Matches(text))
        {
            if (speaker is not null || !string.IsNullOrWhiteSpace(text[from..label.Index])) yield return (speaker, text[from..label.Index].Trim());
            speaker = new SpeakerTurn(int.Parse(label.Groups[1].ValueSpan), default, default).Name;
            from = label.Index + label.Length;
        }
        if (speaker is not null || !string.IsNullOrWhiteSpace(text[from..])) yield return (speaker, text[from..].Trim());
    }

    [GeneratedRegex(@"Speaker\s*([0-9]{1,2})\s*:")]
    private static partial Regex SpeakerLabel();

    public void Dispose()
    {
        _language.Dispose();
        _backend.Dispose();
        _weights.Dispose();
        _model.Dispose();
    }
}
