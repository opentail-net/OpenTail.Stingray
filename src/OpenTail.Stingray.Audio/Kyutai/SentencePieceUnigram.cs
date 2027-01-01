using System.Globalization;
using System.Text;

namespace OpenTail.Stingray.Audio.Kyutai;

/// <summary>
/// SentencePiece Unigram encoder and decoder for a standalone <c>.model</c> file (a <c>ModelProto</c>), inference only.
/// <para>
/// Covers the configuration the Kyutai TTS checkpoint uses, and refuses anything else at load time: <c>model_type</c>
/// UNIGRAM, normaliser <c>identity</c> with no <c>precompiled_charsmap</c>, dummy prefix on, whitespace escaped to U+2581,
/// whitespace not removed. Encoding is the Viterbi best path over the lattice of vocabulary pieces, with one-character
/// unknown edges scored <c>min(NORMAL piece score) - 10</c>, as in SentencePiece's <c>unigram_model.cc</c>. Consecutive
/// unknown characters are fused into one unknown id, or, when the model has all 256 byte pieces (byte fallback), each
/// unknown character becomes its UTF-8 bytes.
/// </para>
/// <para>
/// Golden: <c>KyutaiTokenizerGoldenTests</c> compares the ids with the Python <c>sentencepiece</c> package 0.2.2 on the
/// real file.
/// </para>
/// </summary>
public sealed class SentencePieceUnigram
{
    public const char WhitespaceSymbol = '▁';
    public const int TypeNormal = 1;
    public const int TypeUnknown = 2;
    public const int TypeControl = 3;
    public const int TypeUserDefined = 4;
    public const int TypeByte = 6;
    private const float UnkPenalty = 10f;
    private const string UnknownSurface = " ⁇ "; // SentencePiece's default unk_surface (" ⁇ ")

    private readonly string[] _pieces;
    private readonly float[] _scores;
    private readonly int[] _types;
    private readonly Dictionary<string, int> _ids;
    private readonly int _maxPieceUnits;
    private readonly float _unkScore;
    private readonly int[]? _byteIds;   // id of the piece <0xNN> for each byte; null without a full byte table

    public int VocabSize => _pieces.Length;
    public int UnkId { get; }
    public int BosId { get; }
    public int EosId { get; }
    public int PadId { get; }

    private SentencePieceUnigram(string[] pieces, float[] scores, int[] types, int unkId, int bosId, int eosId, int padId)
    {
        _pieces = pieces;
        _scores = scores;
        _types = types;
        UnkId = unkId;
        BosId = bosId;
        EosId = eosId;
        PadId = padId;

        _ids = new Dictionary<string, int>(StringComparer.Ordinal);
        float minNormal = float.PositiveInfinity;
        int maxUnits = 1;
        var byteIds = new int[256];
        Array.Fill(byteIds, -1);
        for (int i = 0; i < pieces.Length; i++)
        {
            if (types[i] == TypeByte && pieces[i] is ['<', '0', 'x', _, _, '>']
                && byte.TryParse(pieces[i].AsSpan(3, 2), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out byte value))
                byteIds[value] = i;
            if (types[i] == TypeNormal || types[i] == TypeUserDefined)
            {
                _ids.TryAdd(pieces[i], i);
                maxUnits = Math.Max(maxUnits, pieces[i].Length);
            }
            if (types[i] == TypeNormal)
                minNormal = Math.Min(minNormal, scores[i]);
        }
        _byteIds = Array.IndexOf(byteIds, -1) < 0 ? byteIds : null;
        _maxPieceUnits = maxUnits;
        _unkScore = float.IsPositiveInfinity(minNormal) ? -1e6f : minNormal - UnkPenalty;
    }

    /// <summary>A model whose pieces another file holds, without signs for the beginning and the end.</summary>
    internal static SentencePieceUnigram FromPieces(string[] pieces, float[] scores, int[] types, int unkId) => new(pieces, scores, types, unkId, -1, -1, -1);

    /// <summary>Loads a SentencePiece <c>ModelProto</c>. Throws <see cref="NotSupportedException"/> for any configuration outside the supported one.</summary>
    public static SentencePieceUnigram Load(byte[] model)
    {
        ArgumentNullException.ThrowIfNull(model);
        var pieces = new List<(string Text, float Score, int Type)>();
        int modelType = 1, unkId = 0, bosId = 1, eosId = 2, padId = -1;
        bool addDummyPrefix = true, removeExtraWhitespace = true, escapeWhitespace = true;
        int charmapBytes = 0;

        int i = 0;
        while (i < model.Length)
        {
            ulong tag = ReadVarint(model, ref i);
            int field = (int)(tag >> 3);
            int wire = (int)(tag & 7);
            if (wire == 2)
            {
                int len = (int)ReadVarint(model, ref i);
                int start = i;
                if (field == 1)
                {
                    pieces.Add(ParsePiece(model, start, len));
                }
                else if (field == 2)
                {
                    ParseFields(model, start, len, (f, w, p, n) =>
                    {
                        if (w == 0)
                        {
                            long v = (long)ReadVarint(model, ref p);
                            switch (f)
                            {
                                case 3: modelType = (int)v; break;
                                case 40: unkId = (int)v; break;
                                case 41: bosId = (int)v; break;
                                case 42: eosId = (int)v; break;
                                case 43: padId = (int)v; break;
                            }
                        }
                        else
                        {
                            p = SkipField(model, p, w);
                        }
                        return p;
                    });
                }
                else if (field == 3)
                {
                    ParseFields(model, start, len, (f, w, p, n) =>
                    {
                        if (f == 2 && w == 2)
                        {
                            int l = (int)ReadVarint(model, ref p);
                            charmapBytes = l;
                            p += l;
                            return p;
                        }
                        if (w == 0 && (f == 3 || f == 4 || f == 5))
                        {
                            bool value = ReadVarint(model, ref p) != 0;
                            if (f == 3) addDummyPrefix = value;
                            else if (f == 4) removeExtraWhitespace = value;
                            else escapeWhitespace = value;
                            return p;
                        }
                        p = SkipField(model, p, w);
                        return p;
                    });
                }
                i += len;
            }
            else
            {
                i = SkipField(model, i, wire);
            }
        }

        if (pieces.Count == 0) throw new InvalidDataException("SentencePiece model has no pieces.");
        if (modelType != 1) throw new NotSupportedException($"SentencePiece model_type {modelType} is not supported; only UNIGRAM (1).");
        if (charmapBytes != 0) throw new NotSupportedException("SentencePiece precompiled_charsmap is not supported (this model's normaliser is 'identity').");
        if (!addDummyPrefix || !escapeWhitespace || removeExtraWhitespace)
            throw new NotSupportedException("SentencePiece normaliser flags outside (dummy prefix on, escape on, remove-whitespace off) are not supported.");

        var text = new string[pieces.Count];
        var scores = new float[pieces.Count];
        var types = new int[pieces.Count];
        for (int k = 0; k < pieces.Count; k++)
        {
            text[k] = pieces[k].Text;
            scores[k] = pieces[k].Score;
            types[k] = pieces[k].Type;
        }
        return new SentencePieceUnigram(text, scores, types, unkId, bosId, eosId, padId);
    }

    /// <summary>
    /// Encodes text to piece ids: dummy prefix, spaces escaped to U+2581, then the Viterbi best path. No BOS or EOS is added.
    /// </summary>
    public int[] Encode(string text) => Encode(text, newWord: true);

    /// <param name="newWord">Puts the sign for a new word before the text.</param>
    internal int[] Encode(string text, bool newWord)
    {
        ArgumentNullException.ThrowIfNull(text);
        string normalized = newWord ? " " + text : text;
        normalized = normalized.Replace(' ', WhitespaceSymbol);
        int n = normalized.Length;
        if (text.Length == 0) return [];

        // Lattice nodes sit at character boundaries (never inside a surrogate pair).
        var isBoundary = new bool[n + 1];
        for (int p = 0; p < n; p++)
            isBoundary[p] = !char.IsLowSurrogate(normalized[p]);
        isBoundary[n] = true;

        var best = new float[n + 1];
        var backStart = new int[n + 1];
        var backId = new int[n + 1];   // piece id, or -1 for an unknown edge
        Array.Fill(best, float.NegativeInfinity);
        Array.Fill(backStart, -1);
        best[0] = 0f;

        for (int s = 0; s < n; s++)
        {
            if (!isBoundary[s] || float.IsNegativeInfinity(best[s])) continue;
            bool hasSingle = false;
            int firstRuneEnd = char.IsHighSurrogate(normalized[s]) && s + 1 < n ? s + 2 : s + 1;
            int maxEnd = Math.Min(n, s + _maxPieceUnits);
            for (int e = s + 1; e <= maxEnd; e++)
            {
                if (!isBoundary[e]) continue;
                if (_ids.TryGetValue(normalized.Substring(s, e - s), out int id))
                {
                    if (e == firstRuneEnd) hasSingle = true;
                    float cand = best[s] + _scores[id];
                    if (cand > best[e])
                    {
                        best[e] = cand;
                        backStart[e] = s;
                        backId[e] = id;
                    }
                }
            }
            if (!hasSingle)
            {
                float cand = best[s] + _unkScore;
                if (cand > best[firstRuneEnd])
                {
                    best[firstRuneEnd] = cand;
                    backStart[firstRuneEnd] = s;
                    backId[firstRuneEnd] = -1;
                }
            }
        }

        if (float.IsNegativeInfinity(best[n])) throw new InvalidOperationException("No segmentation reaches the end of the input.");

        var reversed = new List<int>();
        for (int e = n; e > 0; e = backStart[e])
        {
            if (backId[e] < 0 && _byteIds is not null)
            {
                // Byte fallback: the character's UTF-8 bytes, last first because the list is reversed below.
                byte[] utf8 = Encoding.UTF8.GetBytes(normalized[backStart[e]..e]);
                for (int b = utf8.Length - 1; b >= 0; b--) reversed.Add(_byteIds[utf8[b]]);
                continue;
            }
            int id = backId[e] < 0 ? UnkId : backId[e];
            // Fuse consecutive unknown characters into one unknown id.
            if (id == UnkId && reversed.Count > 0 && reversed[^1] == UnkId && backId[e] < 0) continue;
            reversed.Add(id);
        }
        reversed.Reverse();
        return reversed.ToArray();
    }

    /// <summary>Decodes ids to text. Control symbols are dropped; unknown ids render as SentencePiece's default surface.</summary>
    public string Decode(IEnumerable<int> ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        var sb = new StringBuilder();
        var pendingBytes = new List<byte>();
        void FlushBytes()
        {
            if (pendingBytes.Count == 0) return;
            sb.Append(Encoding.UTF8.GetString([.. pendingBytes]));
            pendingBytes.Clear();
        }
        foreach (int id in ids)
        {
            if (id < 0 || id >= _pieces.Length) throw new ArgumentOutOfRangeException(nameof(ids), id, "Piece id out of range.");
            int byteValue = _types[id] == TypeByte && _byteIds is not null ? Array.IndexOf(_byteIds, id) : -1;
            if (byteValue >= 0) { pendingBytes.Add((byte)byteValue); continue; }
            FlushBytes();
            if (_types[id] == TypeControl) continue;
            if (id == UnkId || _types[id] == TypeUnknown) { sb.Append(UnknownSurface); continue; }
            sb.Append(_pieces[id].Replace(WhitespaceSymbol, ' '));
        }
        FlushBytes();
        string text = sb.ToString();
        if (text.StartsWith(' ')) text = text[1..];
        return text;
    }

    /// <summary>The text of one piece (for tests and diagnostics).</summary>
    public string Piece(int id) => _pieces[id];

    /// <summary>The type of one piece: NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED or BYTE.</summary>
    public int PieceType(int id) => _types[id];

    private static (string Text, float Score, int Type) ParsePiece(byte[] d, int start, int len)
    {
        string text = "";
        float score = 0f;
        int type = TypeNormal;
        int end = start + len;
        int p = start;
        while (p < end)
        {
            ulong tag = ReadVarint(d, ref p);
            int field = (int)(tag >> 3);
            int wire = (int)(tag & 7);
            if (field == 1 && wire == 2)
            {
                int l = (int)ReadVarint(d, ref p);
                text = Encoding.UTF8.GetString(d, p, l);
                p += l;
            }
            else if (field == 2 && wire == 5)
            {
                score = BitConverter.Int32BitsToSingle(BitConverter.ToInt32(d, p));
                p += 4;
            }
            else if (field == 3 && wire == 0)
            {
                type = (int)ReadVarint(d, ref p);
            }
            else
            {
                p = SkipField(d, p, wire);
            }
        }
        return (text, score, type);
    }

    /// <summary>Walks the fields of a length-delimited message. The handler receives the position just after the tag and returns the position after the field.</summary>
    private static void ParseFields(byte[] d, int start, int len, Func<int, int, int, int, int> handler)
    {
        int end = start + len;
        int p = start;
        while (p < end)
        {
            ulong tag = ReadVarint(d, ref p);
            int field = (int)(tag >> 3);
            int wire = (int)(tag & 7);
            p = handler(field, wire, p, 0);
        }
    }

    private static ulong ReadVarint(byte[] d, ref int p)
    {
        ulong result = 0;
        int shift = 0;
        while (true)
        {
            if (p >= d.Length) throw new InvalidDataException("Truncated varint in SentencePiece model.");
            byte b = d[p++];
            result |= (ulong)(b & 0x7f) << shift;
            if ((b & 0x80) == 0) return result;
            shift += 7;
            if (shift > 63) throw new InvalidDataException("Varint too long in SentencePiece model.");
        }
    }

    private static int SkipField(byte[] d, int p, int wire) => wire switch
    {
        0 => SkipVarint(d, p),
        1 => p + 8,
        2 => p + (int)ReadVarintAt(d, p, out int after) + (after - p),
        5 => p + 4,
        _ => throw new InvalidDataException($"Unsupported protobuf wire type {wire}."),
    };

    private static int SkipVarint(byte[] d, int p)
    {
        while (p < d.Length && (d[p] & 0x80) != 0) p++;
        return p + 1;
    }

    private static ulong ReadVarintAt(byte[] d, int p, out int after)
    {
        int q = p;
        ulong v = ReadVarint(d, ref q);
        after = q;
        return v;
    }
}
