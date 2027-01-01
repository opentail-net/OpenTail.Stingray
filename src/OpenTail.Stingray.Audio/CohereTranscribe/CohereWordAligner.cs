using System.Globalization;
using System.Text;

namespace OpenTail.Stingray.Audio.CohereTranscribe;

/// <summary>A word with its span, in 16 kHz samples from the start of the piece it was aligned in.</summary>
internal sealed record CohereWord(string Text, long StartSample, long EndSample);

/// <summary>The words that were placed, the words that were not, and a message when anything was left out.</summary>
internal sealed record CohereAlignment(IReadOnlyList<CohereWord> Words, IReadOnlyList<string> Unaligned, string Error);

/// <summary>
/// Word times for a transcript the model has already written. The alignment head gives CTC scores over the alphabet of word
/// pieces and a boundary score per mel frame; a Viterbi search places every piece of the transcript on the CTC frames, and the
/// boundaries pull each word's start and end onto the strongest nearby boundary, each word at least a few frames long.
/// </summary>
internal sealed class CohereWordAligner
{
    private const int MelFramesPerEncoderFrame = 8;
    private const int SamplesPerMelFrame = 160;
    private const int MelKernel = 5;
    private const float NegativeInfinity = float.NegativeInfinity;

    private readonly CohereAlignmentWeights _weights;
    private readonly CohereTranscribeConfig _config;
    private readonly CohereTokenizer _transcript;
    private readonly CohereTokenizer _alignment;
    private readonly PrecompiledCharsmap _charsmap;
    private readonly int _blank;
    private readonly int _window;
    private readonly int _minDuration;
    private readonly double _penalty;

    public CohereWordAligner(CohereTranscribeWeights weights, CohereTokenizer transcript, CohereTokenizer alignment, PrecompiledCharsmap charsmap,
        int window, int minDuration, double penalty)
    {
        _weights = weights.Alignment;
        _config = weights.Config;
        _transcript = transcript;
        _alignment = alignment;
        _charsmap = charsmap;
        _window = window;
        _minDuration = minDuration;
        _penalty = penalty;
        _blank = alignment.IdOf("\u2581");
        if (_blank != _config.AlignmentVocab - 1)
            throw new InvalidDataException("The alignment tokenizer must have the word marker as its last class, which is the CTC blank.");
    }

    /// <summary>Raw CTC scores [frames, alignment vocabulary] from the timestamp layer's states.</summary>
    public float[] CtcLogits(float[] timestampStates, int frames)
    {
        var scores = new float[frames * _config.AlignmentVocab];
        _weights.Ctc.Apply(timestampStates, scores, frames);
        return scores;
    }

    /// <summary>
    /// Boundary scores [valid, 2] (start, end) per frame of the spectrogram. The encoder's boundary states are spread over eight frames each, mixed with the
    /// spectrogram through a convolution, and refined by four dilated blocks.
    /// </summary>
    public float[] BoundaryLogits(float[] boundaryStates, int frames, float[] features, int valid)
    {
        int width = _config.BoundaryWidth, kernel = _config.BoundaryKernel;
        var projected = new float[frames * width];
        _weights.EncoderProjection.Apply(boundaryStates, projected, frames);
        // From here on [channel, frame], as the convolutions take it.
        var x = HifiGanKernels.Conv1dPadded(VitsAttentionKernels.Transpose(features, valid, CohereTranscribeConfig.MelBins), CohereTranscribeConfig.MelBins, valid, _weights.MelProjection,
            _weights.MelProjectionBias, width, MelKernel, dilation: 1, pad: MelKernel / 2);
        for (int c = 0; c < width; c++)
            for (int t = 0; t < valid; t++)
                x[c * valid + t] += projected[t / MelFramesPerEncoderFrame * width + c] + _weights.Subframes[t % MelFramesPerEncoderFrame * width + c];

        for (int b = 0; b < _weights.Blocks.Count; b++)
        {
            var block = _weights.Blocks[b];
            int dilation = _config.BoundaryDilations[b];
            var y = Normalized(x, valid, block.NormWeight, block.NormBias);
            y = HifiGanKernels.Conv1dPadded(y, width, valid, block.Conv, block.ConvBias, width, kernel, dilation, pad: dilation * (kernel / 2));
            SimdKernels.ParallelForCapped(0, width, c => ErfGelu.InPlace(y.AsSpan(c * valid, valid)));
            TensorPrimitives.Add(x, HifiGanKernels.Conv1dPadded(y, width, valid, block.Pointwise, block.PointwiseBias, width, kernel: 1, dilation: 1, pad: 0), x);
        }
        return VitsAttentionKernels.Transpose(HifiGanKernels.Conv1dPadded(x, width, valid, _weights.Classifier, _weights.ClassifierBias, 2, kernel: 1, dilation: 1, pad: 0), 2, valid);
    }

    /// <summary>A group norm with a single group: one mean and one variance over all channels and frames [channel, frame], then each channel's own factor and shift.</summary>
    private static float[] Normalized(float[] x, int frames, float[] weight, float[] bias)
    {
        float mean = TensorPrimitives.Sum(x) / x.Length;
        var y = new float[x.Length];
        TensorPrimitives.Subtract(x, mean, y);
        float factor = 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(y) / y.Length + 1e-5f);
        for (int c = 0; c < weight.Length; c++)
        {
            var row = y.AsSpan(c * frames, frames);
            TensorPrimitives.Multiply(row, factor * weight[c], row);
            TensorPrimitives.Add(row, bias[c], row);
        }
        return y;
    }

    /// <summary>
    /// Places the transcript on the CTC frames. <paramref name="ctcLogits"/> are the raw scores of <paramref name="frames"/> encoder frames;
    /// <paramref name="boundaries"/> the boundary scores of <paramref name="valid"/> mel frames.
    /// </summary>
    public CohereAlignment Align(string text, string language, float[] ctcLogits, int frames, float[] boundaries, int valid)
    {
        var words = Targets(text, language);
        var labels = new List<int>();
        foreach (var word in words) labels.AddRange(word.Labels);
        if (labels.Count == 0) return new CohereAlignment([], [], string.Empty);

        var scores = LogSoftmaxRows(ctcLogits, frames);
        int repeats = 0;
        for (int i = 1; i < labels.Count; i++) repeats += labels[i] == labels[i - 1] ? 1 : 0;
        int needed = labels.Count + repeats;
        int split = frames >= needed ? 1 : 2;
        if ((long)frames * split < needed)
        {
            var unaligned = words.Where(w => w.Labels.Count > 0).Select(w => w.Text).ToList();
            return new CohereAlignment([], unaligned, "Too few CTC frames for the supplied transcript, even with each frame split in two");
        }

        int rows = frames * split;
        int step = MelFramesPerEncoderFrame / split;
        float[] doubled = scores;
        if (split == 2)
        {
            doubled = new float[rows * _config.AlignmentVocab];
            for (int f = 0; f < rows; f++)
                Array.Copy(scores, (f / 2) * _config.AlignmentVocab, doubled, f * _config.AlignmentVocab, _config.AlignmentVocab);
        }
        int[] path = AlignPath(doubled, rows, labels, _config.AlignmentVocab, _blank);

        var spans = new (long First, long Second)[labels.Count];
        Array.Fill(spans, (-1L, -1L));
        for (int f = 0; f < path.Length; f++)
        {
            if (path[f] % 2 != 1) continue;
            int label = path[f] / 2;
            if (spans[label].First < 0) spans[label].First = (long)f * step;
            spans[label].Second = Math.Min((long)(f + 1) * step, valid);
        }

        var placed = new List<CohereWord>();
        var unplaced = new List<string>();
        int index = 0;
        foreach (var word in words)
        {
            if (word.Labels.Count == 0) continue;
            if (index + word.Labels.Count > spans.Length)
            {
                unplaced.Add(word.Text);
                index += word.Labels.Count;
                continue;
            }
            long begin = spans[index].First * SamplesPerMelFrame;
            long end = spans[index + word.Labels.Count - 1].Second * SamplesPerMelFrame;
            placed.Add(new CohereWord(word.Text, begin, end));
            index += word.Labels.Count;
        }

        string error = unplaced.Count > 0
            ? $"The last {unplaced.Count} words could not be aligned; the transcript may not match the audio"
            : string.Empty;
        var refined = placed.Select(w => (Text: w.Text, Start: w.StartSample, End: w.EndSample)).ToArray();
        if (!RefineBoundaries(refined, boundaries, _window, _minDuration, _penalty))
            error = error.Length == 0
                ? "Infeasible word boundary placement; retaining the CTC head's timestamps"
                : error + "; Infeasible word boundary placement; retaining the CTC head's timestamps";
        var result = refined.Select(w => new CohereWord(w.Text, w.Start, w.End)).ToList();
        return new CohereAlignment(result, unplaced, error);
    }

    private sealed record Target(string Text, List<int> Labels);

    /// <summary>The pieces of the transcript with their alignment labels. Words come from the spaces; scripts without spaces from the transcript tokenizer.</summary>
    private List<Target> Targets(string text, string language)
    {
        var pieces = SplitTranscript(text, language);
        var targets = new List<Target>(pieces.Count);
        foreach (string piece in pieces)
        {
            string cleaned = LabelText(piece);
            var labels = new List<int>();
            if (cleaned.Length > 0)
            {
                foreach (int id in _alignment.Encode(Prepare(cleaned)))
                    if (id != _blank) labels.Add(id);
            }
            targets.Add(new Target(piece, labels));
        }
        return targets;
    }

    private List<string> SplitTranscript(string text, string language)
    {
        int letters = 0, cjk = 0;
        if (language.Length == 0 || language == "auto")
            foreach (var rune in text.EnumerateRunes())
            {
                if (!Rune.IsLetter(rune)) continue;
                letters++;
                if (IsCjk(rune.Value)) cjk++;
            }
        bool noSpace = language == "zh" || language == "ja" || 2 * cjk > letters;
        string prepared = Prepare(text);
        var pieces = new List<string>();
        if (noSpace)
        {
            foreach (int id in _transcript.Encode(prepared)) pieces.Add(_transcript.Decode([id]));
            return pieces;
        }
        int begin = 0;
        while (begin < prepared.Length)
        {
            if (prepared[begin] == '\u2581') begin++;
            int next = prepared.IndexOf('\u2581', begin);
            pieces.Add(next < 0 ? prepared[begin..] : prepared[begin..next]);
            begin = next < 0 ? prepared.Length : next;
        }
        return pieces;
    }

    /// <summary>The transcript's normalised form: the charsmap, then every space as the word marker, with a marker in front.</summary>
    private string Prepare(string text) => "\u2581" + _charsmap.Normalize(text).Replace(' ', '\u2581');

    /// <summary>
    /// The piece as letters, digits and single spaces: case folded, punctuation and symbols removed, a point kept between two digits.
    /// The reference also applies NFKC here; the charsmap has already folded the compatibility forms, and
    /// <see cref="string.Normalize(NormalizationForm)"/> does nothing under InvariantGlobalization, so it is not repeated.
    /// </summary>
    private static string LabelText(string piece)
    {
        string folded = piece.ToLowerInvariant();
        var runes = folded.EnumerateRunes().ToArray();
        var sb = new StringBuilder(folded.Length);
        bool space = false;
        for (int i = 0; i < runes.Length; i++)
        {
            var r = runes[i];
            if (Rune.IsWhiteSpace(r))
            {
                if (!space) sb.Append(' ');
                space = true;
                continue;
            }
            space = false;
            bool decimalPoint = (r.Value == '.' || r.Value == 0x066B) && i > 0 && i + 1 < runes.Length && IsDigit(runes[i - 1]) && IsDigit(runes[i + 1]);
            if (decimalPoint) sb.Append('.');
            else if (KeptCategory(Rune.GetUnicodeCategory(r))) sb.Append(r.ToString());
        }
        return sb.ToString().Trim();
    }

    private static bool IsDigit(Rune r) => Rune.GetUnicodeCategory(r) is UnicodeCategory.DecimalDigitNumber or UnicodeCategory.OtherNumber;

    /// <summary>Letters, marks and numbers are kept; punctuation, symbols, separators, controls and unassigned code points are not.</summary>
    private static bool KeptCategory(UnicodeCategory category) => category switch
    {
        UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter or UnicodeCategory.TitlecaseLetter
            or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter
            or UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark
            or UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber => true,
        _ => false,
    };

    private static bool IsCjk(int cp) =>
        (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x20000 && cp <= 0x2EBEF) ||
        (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
        (cp >= 0xFF66 && cp <= 0xFF9F);

    /// <summary>Log-softmax of every row of [rows, classes].</summary>
    private float[] LogSoftmaxRows(float[] logits, int rows)
    {
        int classes = _config.AlignmentVocab;
        var output = new float[rows * classes];
        SimdKernels.ParallelForCapped(0, rows, r =>
        {
            var row = logits.AsSpan(r * classes, classes);
            var scores = output.AsSpan(r * classes, classes);
            float max = TensorPrimitives.Max(row);
            TensorPrimitives.Subtract(row, max, scores);
            TensorPrimitives.Exp(scores, scores);
            float normalizer = max + MathF.Log(TensorPrimitives.Sum(scores));
            TensorPrimitives.Subtract(row, normalizer, scores);
        });
        return output;
    }

    /// <summary>
    /// The best path through the blank-interleaved states of the labels, on the rows of <paramref name="scores"/>. The result holds
    /// one state per row: even states are blanks, odd states are labels (state 2k + 1 is label k).
    /// </summary>
    internal static int[] AlignPath(float[] scores, int rows, IReadOnlyList<int> labels, int classes, int blank)
    {
        var columns = new List<int> { blank };
        var columnOf = new Dictionary<int, int> { [blank] = 0 };
        var stateColumn = new List<int> { 0 };
        foreach (int id in labels)
        {
            if (!columnOf.TryGetValue(id, out int column))
            {
                column = columns.Count;
                columnOf[id] = column;
                columns.Add(id);
            }
            stateColumn.Add(column);
            stateColumn.Add(0);
        }
        int states = stateColumn.Count;
        var canSkip = new bool[states];
        for (int s = 2; s < states; s++) canSkip[s] = stateColumn[s] != 0 && stateColumn[s] != stateColumn[s - 2];

        var previous = new float[states];
        Array.Fill(previous, NegativeInfinity);
        float Emission(int t, int s) => scores[t * classes + columns[stateColumn[s]]];
        for (int s = 0; s < Math.Min(2, states); s++) previous[s] = Emission(0, s);

        var back = new byte[rows * states];
        var current = new float[states];
        for (int t = 1; t < rows; t++)
        {
            for (int s = 0; s < states; s++)
            {
                float best = previous[s];
                byte move = 0;
                float fromPrevious = StateAt(previous, s - 1);
                if (fromPrevious > best)
                {
                    best = fromPrevious;
                    move = 1;
                }
                float fromSkip = StateAt(previous, s - 2);
                if (fromSkip > best && canSkip[s])
                {
                    best = fromSkip;
                    move = 2;
                }
                current[s] = best + Emission(t, s);
                back[t * states + s] = move;
            }
            (previous, current) = (current, previous);
        }

        int end = -1;
        float endScore = NegativeInfinity;
        foreach (int candidate in new[] { states - 1, states - 2 })
        {
            if (candidate < 0) continue;
            if (end < 0 || previous[candidate] > endScore)
            {
                end = candidate;
                endScore = previous[candidate];
            }
        }
        if (end < 0 || !float.IsFinite(endScore))
            throw new InvalidOperationException("The CTC alignment has no valid path for the supplied transcript.");

        var path = new int[rows];
        int state = end;
        for (int t = rows - 1; t >= 0; t--)
        {
            path[t] = state;
            if (t > 0) state -= back[t * states + state];
        }
        return path;
    }

    private static float StateAt(float[] values, int s) => s < 0 || s >= values.Length ? NegativeInfinity : values[s];

    /// <summary>
    /// Moves each word's start and end to the strongest boundary within a window of the CTC anchor, with a penalty for distance and
    /// each word at least the minimum number of mel frames long. Returns false when no placement is feasible; the spans are then left as they were.
    /// </summary>
    internal static bool RefineBoundaries((string Text, long Start, long End)[] words, float[] logits, int window, int minDuration, double penalty)
    {
        if (words.Length == 0) return true;
        double[] previous = [];
        var pointers = new List<int[]>();
        var starts = new List<int>();
        int previousLow = 0;
        int frames = logits.Length / 2;
        var chosen = new long[words.Length * 2];
        for (int b = 0; b < words.Length * 2; b++)
        {
            long samples = b % 2 == 1 ? words[b / 2].End : words[b / 2].Start;
            int anchor = (int)(samples / SamplesPerMelFrame);
            int low = Math.Max(0, anchor - window), high = Math.Min(frames, anchor + window);
            if (low > high) return false;

            var running = new double[previous.Length];
            var bestIndex = new int[previous.Length];
            for (int i = 0; i < previous.Length; i++)
            {
                if (i == 0 || previous[i] >= running[i - 1])
                {
                    running[i] = previous[i];
                    bestIndex[i] = i;
                }
                else
                {
                    running[i] = running[i - 1];
                    bestIndex[i] = bestIndex[i - 1];
                }
            }

            var values = new double[high - low + 1];
            Array.Fill(values, -1e18);
            var back = new int[values.Length];
            for (int pos = low; pos <= high; pos++)
            {
                float v = logits[Math.Min(pos, frames - 1) * 2 + b % 2];
                float logSigmoid = (float)(-Math.Max(-v, 0f) - Math.Log(1.0 + Math.Exp(-Math.Abs(v))));
                double score = logSigmoid - penalty * Math.Abs(pos - anchor);
                int index = pos - low;
                if (b == 0)
                {
                    values[index] = score;
                    continue;
                }
                int latest = Math.Min(pos - (b % 2 == 1 ? minDuration : 0) - previousLow, previous.Length - 1);
                if (latest >= 0 && running[latest] > -5e17)
                {
                    values[index] = score + running[latest];
                    back[index] = previousLow + bestIndex[latest];
                }
            }
            if (values.Max() < -5e17) return false;
            starts.Add(low);
            pointers.Add(back);
            previous = values;
            previousLow = low;
        }

        int position = previousLow + Array.IndexOf(previous, previous.Max());
        for (int b = words.Length * 2 - 1; b >= 0; b--)
        {
            chosen[b] = (long)position * SamplesPerMelFrame;
            if (b > 0) position = pointers[b][position - starts[b]];
        }
        for (int i = 0; i < words.Length; i++)
            words[i] = (words[i].Text, chosen[i * 2], chosen[i * 2 + 1]);
        return true;
    }
}
