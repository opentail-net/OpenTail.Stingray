using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Audio.Kyutai;

/// <summary>Kyutai TTS generation constants (tts.py <c>TokenIds</c>, <c>TTSModel</c> and <c>StateMachine</c> defaults for this checkpoint).</summary>
public static class KyutaiTtsConstants
{
    public const int TextCard = 8000;                     // text ids; the input card is TextCard + 1
    public const int TokenCard = TextCard + 1;
    public const int NewWord = 0;
    public const int Main = 1;
    public const int Other = 2;
    public const int Pad = 3;
    public const int Zero = -1;
    public const int Ungenerated = -2;
    public const double FrameRate = 12.5;                 // Mimi frames per second
    public const double AudioDelaySeconds = 1.28;         // tts_config.audio_delay
    public const int DelaySteps = 16;                     // int(1.28 * 12.5)
    public const int SecondStreamAhead = 2;               // tts_config.second_stream_ahead
    public const int InitialPadding = 2;                  // from_checkpoint_info default
    public const int MaxPadding = 8;                      // from_checkpoint_info default
    public const int FinalPadding = 4;                    // TTSModel.final_padding
    public const int MaxGenLength = 30000;                // TTSModel.max_gen_length
    public const float Temperature = 0.6f;                // TTSModel.temp (text and audio)
    public const int TopKText = 25;                       // LMGen top_k_text default
    public const int TopKAudio = 250;                     // LMGen top_k default
    public const int MaxDelay = 2;                        // max of the checkpoint's delays list

    /// <summary>config.json "delays": 33 entries, the text channel first, then 32 audio channels.</summary>
    public static readonly int[] Delays = [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2];
}

/// <summary>One word to synthesize (tts.py <c>Entry</c>).</summary>
public sealed record KyutaiEntry(int[] Tokens, string Text, int Padding);

/// <summary>Mutable state of the text state machine (tts.py <c>State</c>).</summary>
public sealed class KyutaiMachineState
{
    public Queue<KyutaiEntry> Entries { get; } = new();
    public int RemainingPadding;
    public int ForcedPadding;
    public Queue<int> Queued { get; } = new();
    public Queue<int> LookaheadQueued { get; } = new();
    public int? EndStep { get; set; }
    public List<int> ConsumptionTimes { get; } = [];
    public List<(string Word, int Step)> Transcript { get; } = [];
}

/// <summary>
/// Turns a script into entries (tts.py <c>script_to_entries</c>, one turn, multi-speaker model: the first word gets the main
/// speaker token). Each word is encoded alone, so the SentencePiece dummy prefix applies to every word.
/// </summary>
public static class KyutaiScript
{
    private static readonly Regex EventRe = new(@"(?:<break\s+time=""([0-9]+(?:\.[0-9]*)?)s""\s*/?>)|(?:\s+)", RegexOptions.CultureInvariant);

    public static List<KyutaiEntry> ToEntries(SentencePieceUnigram tokenizer, string script, bool multiSpeaker = true, int paddingBetween = 1)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(script);
        var entries = new List<KyutaiEntry>();
        bool firstContent = true;
        bool lastSpeakerSet = false;

        void AddWord(string word)
        {
            if (word.Length == 0 || word.Contains(' ')) throw new ArgumentException($"Invalid word '{word}'.");
            int[] tokens = tokenizer.Encode(word);
            if (firstContent)
            {
                // Single turn: the main speaker token once, before the first word.
                if (multiSpeaker && !lastSpeakerSet)
                {
                    lastSpeakerSet = true;
                    tokens = [KyutaiTtsConstants.Main, .. tokens];
                }
                firstContent = false;
            }
            int padding = paddingBetween > 0 ? Math.Max(0, paddingBetween + tokens.Length - 1) : 0;
            entries.Add(new KyutaiEntry(tokens, word, padding));
        }

        string line = script.Replace('’', '\'').Replace(':', ' ').Replace("(", "").Replace(")", "");
        while (line.Length > 0)
        {
            Match match = EventRe.Match(line);
            if (!match.Success) break;
            string word = line[..match.Index];
            line = line[(match.Index + match.Length)..];
            if (word.Length > 0) AddWord(word);
            if (match.Groups[1].Success)
            {
                double seconds = double.Parse(match.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
                int padding = (int)Math.Round(seconds * KyutaiTtsConstants.FrameRate, MidpointRounding.ToEven);
                entries.Add(new KyutaiEntry([], "", padding));
            }
        }
        if (line.Length > 0) AddWord(line);
        return entries;
    }
}

/// <summary>
/// The text state machine (tts.py <c>StateMachine.process</c>, with a second text stream for lookahead). Given the sampled
/// text token of a step, it returns the muxed text input for the next step.
/// </summary>
public static class KyutaiStateMachine
{
    public static KyutaiMachineState NewState(IEnumerable<KyutaiEntry> entries)
    {
        var st = new KyutaiMachineState { RemainingPadding = KyutaiTtsConstants.InitialPadding, ForcedPadding = KyutaiTtsConstants.InitialPadding };
        foreach (KyutaiEntry e in entries) st.Entries.Enqueue(e);
        return st;
    }

    /// <summary>The tokens of the entry that is <paramref name="lookahead"/> non-empty entries ahead of the queue head.</summary>
    private static int[] TokensAhead(KyutaiMachineState st, int lookahead)
    {
        int remaining = lookahead;
        foreach (KyutaiEntry e in st.Entries)
        {
            if (e.Tokens.Length == 0) continue;
            remaining--;
            if (remaining == 0) return e.Tokens;
        }
        return [];
    }

    /// <summary>Processes one sampled text token. Returns the muxed input for the next step: (second + 1) * card + output.</summary>
    public static int Process(int step, KyutaiMachineState st, int token)
    {
        const int New = KyutaiTtsConstants.NewWord;
        const int Pad = KyutaiTtsConstants.Pad;

        if (token != New && token != Pad) token = Pad;
        if (st.Queued.Count > 0) token = Pad;
        else if (st.ForcedPadding > 0) token = Pad;
        else if (st.RemainingPadding <= 0) token = New;

        if (token == New)
        {
            if (st.Entries.Count > 0)
            {
                KyutaiEntry entry = st.Entries.Dequeue();
                st.ConsumptionTimes.Add(step);
                if (entry.Tokens.Length > 0)
                {
                    st.Transcript.Add((entry.Text, step));
                    foreach (int t in entry.Tokens) st.Queued.Enqueue(t);
                    foreach (int t in TokensAhead(st, KyutaiTtsConstants.SecondStreamAhead)) st.LookaheadQueued.Enqueue(t);
                    st.RemainingPadding = KyutaiTtsConstants.MaxPadding;
                }
                else
                {
                    token = Pad;   // a break: pretend the token was a pad
                }
                st.ForcedPadding = entry.Padding;
            }
            else
            {
                // Past the last word: the lookahead stream still needs a word token; this sets the end of the text.
                token = KyutaiTtsConstants.SecondStreamAhead > 0 && st.EndStep is null ? New : Pad;
                st.EndStep ??= step;
            }
        }

        int output;
        if (token == Pad)
        {
            if (st.RemainingPadding > 0) st.RemainingPadding--;
            if (st.ForcedPadding > 0) st.ForcedPadding--;
            output = st.Queued.Count > 0 ? st.Queued.Dequeue() : Pad;
        }
        else if (token == New)
        {
            output = New;
        }
        else
        {
            throw new InvalidOperationException($"Invalid text token {token}.");
        }

        int second = -1;
        if (output == New)
        {
            second = New;
            output = st.Queued.Count > 0 ? st.Queued.Dequeue() : Pad;
        }
        else if (st.LookaheadQueued.Count > 0)
        {
            second = st.LookaheadQueued.Dequeue();
        }
        return (second + 1) * KyutaiTtsConstants.TokenCard + output;
    }
}

/// <summary>What one generation produces: the frames (33 values each: text, then 32 audio ids) and the timing.</summary>
public sealed class KyutaiTtsResult
{
    public required List<int[]> Frames { get; init; }
    public required int? EndStep { get; init; }
    public required List<(string Word, int Step)> Transcript { get; init; }
}

/// <summary>
/// The generation loop (tts.py <c>TTSModel.generate</c> with <c>LMGen</c>): per step, the LM reads the cache (initial tokens
/// until each channel's delay), samples the text token, runs the state machine, samples the 32 audio tokens with the
/// depformer after the 16-step text lead, applies the audio hook (zero before each channel's delay), and writes the cache.
/// Frames are read back with each channel's delay. Verified only by its structure so far; see the plan.
/// </summary>
public sealed class KyutaiTtsGenerator
{
    private readonly KyutaiLm _lm;
    private readonly KyutaiDepformer _depformer;

    /// <summary>Time of the last generation spent in the main model and in the depformer, in milliseconds.</summary>
    public double LmMs { get; private set; }

    /// <inheritdoc cref="LmMs"/>
    public double DepformerMs { get; private set; }

    /// <summary>Called after each step with the step's inputs (33), the processed text token and the sampled audio before the hook (for tests).</summary>
    internal Action<int[], int, int[]>? StepObserver { get; set; }

    public KyutaiTtsGenerator(KyutaiLm lm, KyutaiDepformer depformer)
    {
        _lm = lm ?? throw new ArgumentNullException(nameof(lm));
        _depformer = depformer ?? throw new ArgumentNullException(nameof(depformer));
    }

    public KyutaiTtsResult Generate(IEnumerable<KyutaiEntry> entries, float[] conditionSum, KyutaiLm.CrossSource cross, Random rng, int maxLength = KyutaiTtsConstants.MaxGenLength)
    {
        ArgumentNullException.ThrowIfNull(rng);
        const int Channels = 33;
        int[] delays = KyutaiTtsConstants.Delays;
        int[] initial = new int[Channels];
        initial[0] = KyutaiTtsConstants.TextCard;             // text_initial_token_id
        for (int c = 1; c < Channels; c++) initial[c] = KyutaiArchitecture.AudioCard;   // initial_token_id

        KyutaiMachineState machine = KyutaiStateMachine.NewState(entries);
        var lmState = _lm.NewState(maxLength + 4);
        var cache = new int[maxLength + 4][];
        for (int t = 0; t < cache.Length; t++)
        {
            cache[t] = new int[Channels];
            Array.Fill(cache[t], KyutaiTtsConstants.Ungenerated);
        }
        LmMs = 0;
        DepformerMs = 0;
        var clock = new System.Diagnostics.Stopwatch();
        var frames = new List<int[]>();
        var inputs = new int[Channels];
        var audioIn = new int[KyutaiArchitecture.AudioCodebooks];

        for (int offset = 0; offset < maxLength; offset++)
        {
            if (machine.EndStep is int end && offset >= end + KyutaiTtsConstants.DelaySteps + KyutaiTtsConstants.FinalPadding)
                break;

            // The inputs of this step: the cache at this offset, or the initial token until the channel's delay has passed.
            for (int c = 0; c < Channels; c++)
                inputs[c] = offset <= delays[c] ? initial[c] : cache[offset][c];
            Array.Copy(inputs, 1, audioIn, 0, audioIn.Length);

            clock.Restart();
            var (hidden, textLogits) = _lm.Step(inputs[0], audioIn, conditionSum, cross, lmState);
            LmMs += clock.Elapsed.TotalMilliseconds;
            int sampled = KyutaiDepformer.Sample(textLogits, rng, KyutaiTtsConstants.Temperature, KyutaiTtsConstants.TopKText);
            int processed = KyutaiStateMachine.Process(offset, machine, sampled);

            // The depformer's audio, zero for the first DelaySteps steps.
            int[] audio;
            if (offset < KyutaiTtsConstants.DelaySteps)
            {
                audio = new int[KyutaiArchitecture.AudioCodebooks];
                Array.Fill(audio, KyutaiTtsConstants.Zero);
            }
            else
            {
                clock.Restart();
                audio = _depformer.SampleFrame(processed, hidden, rng, KyutaiTtsConstants.Temperature, KyutaiTtsConstants.TopKAudio);
                DepformerMs += clock.Elapsed.TotalMilliseconds;
            }
            StepObserver?.Invoke((int[])inputs.Clone(), processed, (int[])audio.Clone());
            // The audio hook: zero until each audio channel's delay plus the text lead has passed.
            for (int q = 0; q < audio.Length; q++)
                if (offset < delays[q + 1] + KyutaiTtsConstants.DelaySteps)
                    audio[q] = KyutaiTtsConstants.Zero;

            // Write the cache at the next offset, then read a frame once the largest delay has passed.
            int next = offset + 1;
            cache[next][0] = processed;
            Array.Copy(audio, 0, cache[next], 1, audio.Length);
            if (next > KyutaiTtsConstants.MaxDelay)
            {
                var frame = new int[Channels];
                for (int c = 0; c < Channels; c++)
                    frame[c] = cache[next - KyutaiTtsConstants.MaxDelay + delays[c]][c];
                frames.Add(frame);
            }
        }

        return new KyutaiTtsResult
        {
            Frames = frames,
            EndStep = machine.EndStep,
            Transcript = machine.Transcript,
        };
    }
}
