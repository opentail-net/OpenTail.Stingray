using System.Text;
using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Diffusion.TextEncoders;

/// <summary>
/// CLIP BPE tokenizer compatible with OpenAI CLIP / Stable Diffusion.
/// Loads vocabulary and merges from a tokenizer.json (HuggingFace format).
///
/// Output tokens are in range [0, 49407] with:
///   BOS = 49406 (start of text)
///   EOS = 49407 (end of text / padding token)
/// Maximum sequence length: 77.
/// </summary>
public sealed class ClipTokenizer
{
    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<(string first, string second), int> _mergeRanks;
    public const int BosToken = 49406;
    public const int EosToken = 49407;
    public const int MaxLen   = 77;

    private ClipTokenizer(Dictionary<string, int> vocab, List<(string, string)> merges)
    {
        _vocab  = vocab;
        _mergeRanks = new Dictionary<(string, string), int>(merges.Count);
        for (int i = 0; i < merges.Count; i++) _mergeRanks.TryAdd(merges[i], i);
    }

    /// <summary>
    /// Where a checkpoint's tokenizer is: beside it, or one folder up, where the models of a collection share one. When it is in neither, the place beside the checkpoint,
    /// for <see cref="FromFile"/> to look further or to name in its error.
    /// </summary>
    public static string FileFor(string modelPath)
    {
        string folder = Path.GetDirectoryName(Path.GetFullPath(modelPath)) ?? ".";
        string beside = Path.Combine(folder, FileName);
        string? shared = Path.GetDirectoryName(folder) is { } parent ? Path.Combine(parent, FileName) : null;
        return !File.Exists(beside) && File.Exists(shared) ? shared : beside;
    }

    private const string FileName = "clip_tokenizer.json";

    /// <summary>Load from a HuggingFace tokenizer.json file.</summary>
    public static ClipTokenizer FromFile(string? path = null)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            string[] candidates =
            {
                path ?? "",
                @"C:\Git-Public\OpenTail.Stingray\models\clip_tokenizer.json",
                Path.Combine(AppContext.BaseDirectory, "models", "clip_tokenizer.json"),
                Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "models", "clip_tokenizer.json"),
                Path.Combine(Directory.GetCurrentDirectory(), "models", "clip_tokenizer.json")
            };
            foreach (var c in candidates)
            {
                if (!string.IsNullOrWhiteSpace(c) && File.Exists(c))
                {
                    path = c;
                    break;
                }
            }
        }

        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            throw new FileNotFoundException($"CLIP tokenizer JSON file not found: {path}. Put clip_tokenizer.json beside the model (docs/guides/download-diffusion-models.md has the link), or name it with --clip-tokenizer.");

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var model  = doc.RootElement.GetProperty("model");
        var vocabEl = model.GetProperty("vocab");
        var mergesEl = model.GetProperty("merges");

        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var kv in vocabEl.EnumerateObject())
            vocab[kv.Name] = kv.Value.GetInt32();

        var merges = new List<(string, string)>(mergesEl.GetArrayLength());
        foreach (var m in mergesEl.EnumerateArray())
        {
            var parts = m.GetString()!.Split(' ', 2);
            merges.Add((parts[0], parts[1]));
        }

        return new ClipTokenizer(vocab, merges);
    }

    /// <summary>
    /// Tokenize a text string. Returns 77 token ids, padded with EosToken (49407) as required by CLIP/SD1.5.
    /// Text past the first 75 tokens is left out; <see cref="TokenizeChunks"/> keeps all of it.
    /// </summary>
    public int[] Tokenize(string text) => TokenizeChunks(text)[0];

    /// <summary>
    /// The whole text in blocks of 77 ids, each 75 tokens between BosToken and EosToken, the last one padded with EosToken. The text encoder
    /// reads the blocks one by one and the picture model attends to all of them (stable-diffusion.cpp <c>Tokenizer::pad_tokens</c>). At least one.
    /// </summary>
    public IReadOnlyList<int[]> TokenizeChunks(string text)
    {
        var ids = new List<int>();
        foreach (var word in SplitWords(text.Normalize(NormalizationForm.FormC).ToLowerInvariant()))
            foreach (var tok in Bpe(word))
                if (_vocab.TryGetValue(tok, out var id))
                    ids.Add(id);

        const int room = MaxLen - 2;
        var chunks = new List<int[]>();
        for (int start = 0; start == 0 || start < ids.Count; start += room)
        {
            var chunk = new int[MaxLen];
            Array.Fill(chunk, EosToken);
            chunk[0] = BosToken;
            ids.CopyTo(start, chunk, 1, Math.Min(room, ids.Count - start));
            chunks.Add(chunk);
        }
        return chunks;
    }

    private static List<string> SplitWords(string text)
    {
        var result = new List<string>();
        // The Split pattern of CLIP's own tokenizer.json: contractions, runs of letters, single digits, runs of anything else.
        foreach (Match m in Regex.Matches(text, @"'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+"))
        {
            var word = new StringBuilder();
            foreach (byte b in Encoding.UTF8.GetBytes(m.Value)) word.Append(s_byteChars[b]);
            result.Add(word.Append("</w>").ToString());
        }
        return result;
    }

    /// <summary>GPT-2's byte alphabet: the vocabulary spells every UTF-8 byte as one printable character.</summary>
    private static readonly char[] s_byteChars = BuildByteChars();

    private static char[] BuildByteChars()
    {
        var map = new char[256];
        int next = 256;
        for (int b = 0; b < 256; b++)
            map[b] = b is (>= '!' and <= '~') or (>= 0xA1 and <= 0xAC) or (>= 0xAE and <= 0xFF) ? (char)b : (char)next++;
        return map;
    }

    private List<string> Bpe(string token)
    {
        // Real bug found and fixed 2026-09-21 (SD3.5 composition-bug investigation): `token`
        // always ends with the literal "</w>" suffix SplitWords appended. Real CLIP/GPT-2-style
        // BPE fuses that end-of-word marker onto the LAST character as a single atomic initial
        // unit (e.g. "red</w>" -> ["r","e","d</w>"], and a single-character word "a</w>" -> just
        // ["a</w>"], already complete) -- confirmed directly against the real vocab/merges file:
        // there is no "a </w>" merge rule anywhere (`_merges.IndexOf(("a","</w>"))` == -1) because
        // the real vocab already seeds "a</w>" as a base unit reachable with zero merges, and
        // "</w>" alone was never even a registered vocab entry. The previous version emitted
        // "</w>" as its OWN separate initial list element, so single-character words like "a"
        // silently fell back to the wrong base token id (64, plain "a") instead of the real
        // "a</w>" (320) -- and longer words had their merge priority skewed by the extra required
        // merge step. Confirmed the fix against the real reference's own token IDs for "a red
        // apple on a wooden table": now matches exactly (320,736,3055,525,320,9057,2175).
        string core = token.Length >= 4 && token.EndsWith("</w>") ? token[..^4] : token;
        var word = new List<string>();
        for (int i = 0; i < core.Length; i++)
            word.Add(core[i].ToString());
        if (word.Count == 0)
            word.Add("</w>");
        else
            word[^1] += "</w>";

        while (word.Count > 1)
        {
            // Find the highest-priority merge in _merges that exists in word
            int bestMergeIdx = int.MaxValue;
            int bestPos = -1;

            for (int i = 0; i < word.Count - 1; i++)
            {
                var pair = (word[i], word[i + 1]);
                if (_mergeRanks.TryGetValue(pair, out int idx) && idx < bestMergeIdx)
                {
                    bestMergeIdx = idx;
                    bestPos = i;
                }
            }

            if (bestPos < 0) break; // No more merges possible

            var merged = word[bestPos] + word[bestPos + 1];
            word[bestPos] = merged;
            word.RemoveAt(bestPos + 1);
        }

        return word;
    }
}
