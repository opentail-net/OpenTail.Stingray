using System.Text;
using System.Text.Json;

namespace OpenTail.Stingray.Audio.CohereTranscribe;

/// <summary>
/// A Hugging Face BPE tokenizer as the Cohere checkpoints ship it: symbols start as characters, the lowest-ranked adjacent pair
/// merges first, and a character the vocabulary lacks falls back to its UTF-8 bytes (<c>&lt;0xXX&gt;</c> pieces). Decoding maps the
/// word marker to a space, joins the pieces and drops one leading space.
/// </summary>
internal sealed class CohereTokenizer
{
    private const char WordMarker = '\u2581';
    private readonly string[] _vocab;
    private readonly Dictionary<string, int> _ids;
    private readonly Dictionary<(string Left, string Right), int> _ranks;

    public CohereTokenizer(string[] vocab, IReadOnlyList<(string Left, string Right)> merges)
    {
        _vocab = vocab;
        _ids = new Dictionary<string, int>(vocab.Length, StringComparer.Ordinal);
        for (int id = 0; id < vocab.Length; id++)
            if (vocab[id].Length > 0) _ids.TryAdd(vocab[id], id);
        _ranks = new Dictionary<(string, string), int>(merges.Count);
        for (int r = 0; r < merges.Count; r++) _ranks.TryAdd(merges[r], r);
    }

    /// <summary>Loads a <c>tokenizer.json</c>: the model's vocabulary and merges, and the added tokens.</summary>
    public static CohereTokenizer Load(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var model = doc.RootElement.GetProperty("model");
        var entries = new List<(string Token, int Id)>();
        foreach (var prop in model.GetProperty("vocab").EnumerateObject()) entries.Add((prop.Name, prop.Value.GetInt32()));
        if (doc.RootElement.TryGetProperty("added_tokens", out var added))
            foreach (var token in added.EnumerateArray()) entries.Add((token.GetProperty("content").GetString()!, token.GetProperty("id").GetInt32()));

        int size = entries.Count == 0 ? 0 : entries.Max(e => e.Id) + 1;
        var vocab = new string[size];
        Array.Fill(vocab, string.Empty);
        foreach (var (token, id) in entries) vocab[id] = token;

        var merges = new List<(string Left, string Right)>();
        foreach (var merge in model.GetProperty("merges").EnumerateArray())
        {
            if (merge.ValueKind == JsonValueKind.String)
            {
                string text = merge.GetString()!;
                int space = text.IndexOf(' ', StringComparison.Ordinal);
                merges.Add((text[..space], text[(space + 1)..]));
            }
            else
            {
                var parts = merge.EnumerateArray().ToArray();
                merges.Add((parts[0].GetString()!, parts[1].GetString()!));
            }
        }
        return new CohereTokenizer(vocab, merges);
    }

    /// <summary>The id of a piece, or -1 when the vocabulary has no such piece.</summary>
    public int IdOf(string piece) => _ids.TryGetValue(piece, out int id) ? id : -1;

    public string Piece(int id) => _vocab[id];

    /// <summary>Token ids of <paramref name="text"/> without special pieces. The text is used as it is: no normalisation.</summary>
    public int[] Encode(string text)
    {
        var symbols = new List<string>();
        foreach (var rune in text.EnumerateRunes()) symbols.Add(rune.ToString());
        while (true)
        {
            int best = int.MaxValue, at = -1;
            for (int i = 0; i + 1 < symbols.Count; i++)
                if (_ranks.TryGetValue((symbols[i], symbols[i + 1]), out int rank) && rank < best)
                {
                    best = rank;
                    at = i;
                }
            if (at < 0) break;
            symbols[at] += symbols[at + 1];
            symbols.RemoveAt(at + 1);
        }

        var ids = new List<int>(symbols.Count);
        foreach (string symbol in symbols)
        {
            int id = IdOf(symbol);
            if (id >= 0)
            {
                ids.Add(id);
                continue;
            }
            foreach (byte b in Encoding.UTF8.GetBytes(symbol))
            {
                int fallback = IdOf($"<0x{b:X2}>");
                if (fallback < 0) throw new InvalidDataException($"The tokenizer has no piece for '{symbol}' or its byte.");
                ids.Add(fallback);
            }
        }
        return [.. ids];
    }

    /// <summary>The text of these pieces, with special pieces as they are named: callers drop the ones they do not want first.</summary>
    public string Decode(IEnumerable<int> ids)
    {
        var bytes = new List<byte>();
        foreach (int id in ids)
        {
            string piece = _vocab[id];
            if (piece.Length == 6 && piece.StartsWith("<0x", StringComparison.Ordinal) && piece[5] == '>' &&
                byte.TryParse(piece.AsSpan(3, 2), System.Globalization.NumberStyles.HexNumber, null, out byte value))
                bytes.Add(value);
            else
                bytes.AddRange(Encoding.UTF8.GetBytes(piece.Replace(WordMarker, ' ')));
        }
        string text = Encoding.UTF8.GetString(bytes.ToArray());
        return text.StartsWith(' ') ? text[1..] : text;
    }

    /// <summary>
    /// The prompt that starts a transcript: the word marker, the context and transcript markers, punctuation on, the transcript mode,
    /// then the language (<c>unklang</c> when the language is not named or is auto).
    /// </summary>
    public int[] Prompt(string language, string mode)
    {
        string lang = language.Length == 0 || language == "auto" ? "unklang" : language;
        string[] pieces = [WordMarker.ToString(), "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", $"<|{mode}|>", $"<|{lang}|>"];
        var ids = new int[pieces.Length];
        for (int i = 0; i < pieces.Length; i++)
        {
            ids[i] = IdOf(pieces[i]);
            if (ids[i] < 0) throw new InvalidDataException($"The Cohere Transcribe tokenizer is missing prompt token {pieces[i]}.");
        }
        return ids;
    }
}
