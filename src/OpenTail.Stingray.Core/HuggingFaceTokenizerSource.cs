
namespace OpenTail.Stingray.Core;

/// <summary>
/// Builds a <see cref="TokenizerSource"/> from a Hugging Face package's tokenizer assets.
/// </summary>
/// <remarks>
/// <para>Reads <c>tokenizer.json</c> for the vocabulary and merges, then overlays
/// <c>tokenizer_config.json</c> (special-token names, chat template, add_bos_token) and
/// <c>special_tokens_map.json</c>. The sidecars are optional; the vocabulary is not.</para>
///
/// <para><b>Only the BPE model is accepted.</b> A <c>tokenizer.json</c> can declare Unigram, WordPiece
/// or WordLevel, and each segments text differently. Reading the vocabulary out of one and feeding it
/// to a BPE constructor would produce a tokenizer that encodes without error and disagrees with the
/// model's training — silently wrong output rather than a failure. Anything but BPE is refused.</para>
/// </remarks>
public static class HuggingFaceTokenizerSource
{
    /// <summary>Result of loading a package's tokenizer assets.</summary>
    public sealed record Result(TokenizerSource? Source, IReadOnlyList<ModelPackageRejection> Rejections)
    {
        public bool IsUsable => Source is not null && Rejections.Count == 0;
    }

    /// <summary>Loads the tokenizer assets from <paramref name="packageRoot"/>.</summary>
    public static Result Load(string packageRoot)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(packageRoot);
        var rejections = new List<ModelPackageRejection>();

        string tokenizerPath = Path.Combine(packageRoot, "tokenizer.json");
        if (!File.Exists(tokenizerPath))
        {
            string compatibilityPath = Path.Combine(packageRoot, "tokenizer-compat", "tokenizer.json");
            if (File.Exists(compatibilityPath)) tokenizerPath = compatibilityPath;
        }
        if (!File.Exists(tokenizerPath))
        {
            // A SentencePiece asset is detected and named, but loading one is NOT implemented: the
            // vocabulary lives in a protobuf whose pieces and scores would have to be parsed and
            // normalised before they could reach TokenizerSource. Reporting it distinctly is the
            // honest middle ground — the user learns their package has a tokenizer OpenTail can see
            // but not yet read, rather than being told no tokenizer exists. The published capability
            // profile advertises HuggingFaceJson only, so this refusal is consistent with the claim.
            string spPath = Path.Combine(packageRoot, "tokenizer.model");
            if (!File.Exists(spPath)) spPath = Path.Combine(packageRoot, "spiece.model");

            if (File.Exists(spPath))
            {
                rejections.Add(new ModelPackageRejection(ModelPackageRejectionKind.MissingTokenizer,
                    Path.GetFileName(spPath),
                    "SentencePiece tokenizer assets are recognised but cannot yet be loaded; only a " +
                    "Hugging Face tokenizer.json (BPE) is supported."));
                return new Result(null, rejections);
            }

            rejections.Add(new ModelPackageRejection(ModelPackageRejectionKind.MissingTokenizer,
                "tokenizer.json", $"No tokenizer.json, tokenizer.model or spiece.model in '{packageRoot}'."));
            return new Result(null, rejections);
        }

        return Read(File.ReadAllBytes(tokenizerPath), packageRoot, rejections);
    }

    /// <summary>Reads the text of a <c>tokenizer.json</c> that is not a file of its own, such as one inside a weights file.</summary>
    public static Result FromJson(byte[] tokenizerJson)
    {
        ArgumentNullException.ThrowIfNull(tokenizerJson);
        return Read(tokenizerJson, packageRoot: null, []);
    }

    private static Result Read(byte[] tokenizerJson, string? packageRoot, List<ModelPackageRejection> rejections)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(tokenizerJson);
        }
        catch (JsonException ex)
        {
            rejections.Add(new ModelPackageRejection(ModelPackageRejectionKind.MalformedPackage,
                "tokenizer.json", $"Not valid JSON: {ex.Message}"));
            return new Result(null, rejections);
        }

        using (document)
        {
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object
                || !root.TryGetProperty("model", out var model)
                || model.ValueKind != JsonValueKind.Object)
            {
                rejections.Add(new ModelPackageRejection(ModelPackageRejectionKind.MalformedPackage,
                    "tokenizer.json", "Missing the 'model' object."));
                return new Result(null, rejections);
            }

            // Older tokenizers releases (e.g. openai-community/gpt2) omit model.type; a model with a
            // vocab dict plus a merges list is the BPE shape.
            string? modelType = model.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String
                ? t.GetString()
                : model.TryGetProperty("merges", out var mg) && mg.ValueKind == JsonValueKind.Array
                    && model.TryGetProperty("vocab", out var vc) && vc.ValueKind == JsonValueKind.Object ? "BPE" : null;

            if (!string.Equals(modelType, "BPE", StringComparison.Ordinal))
            {
                rejections.Add(new ModelPackageRejection(ModelPackageRejectionKind.MissingTokenizer,
                    modelType ?? "unknown",
                    "Only the BPE tokenizer model is supported. Other models segment text differently, " +
                    "and reusing their vocabulary through a BPE constructor would encode without error " +
                    "while disagreeing with the model's training."));
                return new Result(null, rejections);
            }

            if (!model.TryGetProperty("vocab", out var vocab) || vocab.ValueKind != JsonValueKind.Object)
            {
                rejections.Add(new ModelPackageRejection(ModelPackageRejectionKind.MalformedPackage,
                    "tokenizer.json", "model.vocab is missing or not an object."));
                return new Result(null, rejections);
            }

            // vocab is {token: id}; rebuild the id-indexed array the construction path expects.
            var byId = new SortedDictionary<int, string>();
            foreach (var entry in vocab.EnumerateObject())
            {
                if (entry.Value.ValueKind != JsonValueKind.Number || !entry.Value.TryGetInt32(out int id)) continue;
                byId[id] = entry.Name;
            }
            if (byId.Count == 0)
            {
                rejections.Add(new ModelPackageRejection(ModelPackageRejectionKind.MalformedPackage,
                    "tokenizer.json", "model.vocab is empty."));
                return new Result(null, rejections);
            }

            // A gap means an id no token claims. Leaving a null there would surface much later as a
            // decode fault, so it is refused here where the cause is still visible.
            int maxId = 0;
            foreach (int id in byId.Keys) if (id > maxId) maxId = id;
            var tokens = new string[maxId + 1];
            foreach (var pair in byId) tokens[pair.Key] = pair.Value;
            var gaps = new List<int>();
            for (int i = 0; i < tokens.Length; i++) if (tokens[i] is null) gaps.Add(i);
            if (gaps.Count > 0)
            {
                rejections.Add(new ModelPackageRejection(ModelPackageRejectionKind.MalformedPackage,
                    "tokenizer.json",
                    $"Vocabulary has {gaps.Count} unassigned id(s) below the maximum (first: {gaps[0]})."));
                return new Result(null, rejections);
            }

            string[] merges = ReadMerges(model);

            // A real "SentencePiece-family vocabulary exported as HF BPE" (Gemma/T5Gemma among
            // them): the tokenizer declares a `normalizer` step that replaces literal spaces with
            // U+2581 ('▁', SentencePiece's metaspace marker) BEFORE BPE merging ever runs, and the
            // vocabulary/merges are themselves written in terms of '▁'. This is architecturally
            // different from GPT-2/Llama3-style byte-level BPE (which uses a `Ġ`-prefixed
            // ByteLevel pre-tokenizer instead) despite both declaring `model.type: "BPE"` --
            // encoding through the plain byte-level path here fragments badly, since the merge
            // table's real candidates never appear without the substitution happening first (found
            // 2026-09-02 porting Stable Audio 3's T5Gemma text conditioner: this loader accepted
            // T5Gemma's real tokenizer.json as BPE and silently produced wrong token ids, confirmed
            // by diffing against real `transformers`-tokenized ids for the same prompt -- see
            // docs/done/057-stable-audio-3-implementation-plan.md's "T5Gemma tokenizer" section).
            // `GgufTokenizer` already implements this exact space<->'▁' substitution correctly for
            // any `ModelFamily` in `{gemma, gemma2, gemma3, gemma4, llama}` (the `_isSpmBpe` path,
            // built for GGUF-sourced Gemma/Llama SPM vocabularies) -- routing a detected HF export
            // through that same family name reuses it instead of reimplementing the substitution.
            bool isSpmStyleBpe = HasSpaceToMetaspaceNormalizer(root);
            bool hasPrependMetaspace = HasPrependMetaspaceNormalizer(root);

            var addedSpecial = new Dictionary<string, int>(StringComparer.Ordinal);
            var addedTypes = new Dictionary<int, int>();
            if (root.TryGetProperty("added_tokens", out var added) && added.ValueKind == JsonValueKind.Array)
            {
                foreach (var token in added.EnumerateArray())
                {
                    if (token.ValueKind != JsonValueKind.Object) continue;
                    if (!token.TryGetProperty("id", out var idElement) || !idElement.TryGetInt32(out int id)) continue;
                    string? content = token.TryGetProperty("content", out var c) && c.ValueKind == JsonValueKind.String
                        ? c.GetString() : null;
                    if (content is null) continue;
                    bool special = token.TryGetProperty("special", out var sp) && sp.ValueKind == JsonValueKind.True;
                    addedTypes[id] = special ? TokenizerSource.ControlTokenType : TokenizerSource.UserDefinedTokenType;
                    // An added word is always one token, special or not. The types reach only the vocabulary's own entries; Qwen3's <think> comes after them.
                    if (special || id >= tokens.Length) addedSpecial[content] = id;
                }
            }

            int[]? tokenTypes = null;
            if (addedTypes.Count > 0)
            {
                tokenTypes = new int[tokens.Length];
                foreach (var pair in addedTypes)
                    if (pair.Key >= 0 && pair.Key < tokenTypes.Length) tokenTypes[pair.Key] = pair.Value;
            }

            string preTokenizerRawRegex = isSpmStyleBpe ? "" : ReadPreTokenizerSplitRegex(root);

            var config = packageRoot is null ? default : ReadTokenizerConfig(packageRoot, tokens);
            return new Result(new TokenizerSource
            {
                Tokens = tokens,
                Merges = merges,
                TokenTypes = tokenTypes,
                AdditionalSpecialTokens = addedSpecial,
                BosTokenId = config.Bos ?? 1,
                EosTokenId = config.Eos ?? 2,
                UnknownTokenId = config.Unk ?? 0,
                PadTokenId = config.Pad ?? config.Eos ?? 2,
                AddBosToken = config.AddBos,
                ModelFamily = isSpmStyleBpe ? "gemma" : "hf-bpe",
                AddSpacePrefix = isSpmStyleBpe && (config.AddPrefixSpace || hasPrependMetaspace),
                MergesAreRankPriority = isSpmStyleBpe,
                TokenizerPreRawRegex = preTokenizerRawRegex,
                IgnoreMerges = model.TryGetProperty("ignore_merges", out var whole) && whole.ValueKind == JsonValueKind.True,
                ChatTemplate = config.ChatTemplate,
            }, rejections);
        }
    }

    /// <summary>
    /// Reads a `tokenizer.json`'s own declared pre-tokenizer split regex verbatim, when present:
    /// either a single `"type": "Split"` pre-tokenizer, or the first `"Split"` stage inside a
    /// `"type": "Sequence"` pre-tokenizer (the real shape a byte-level BPE export like Qwen2's
    /// uses -- `Sequence([Split(pattern), ByteLevel(...)])`). Returns "" when there is no
    /// `pre_tokenizer` field, or its shape doesn't match either of those (a `ByteLevel`-only
    /// pre-tokenizer with no explicit `Split` stage relies on its OWN default GPT-2 behavior,
    /// which <see cref="PreTokenizerPatterns"/>'s GPT-2 fallback already covers correctly).
    /// </summary>
    private static string ReadPreTokenizerSplitRegex(JsonElement root)
    {
        if (!root.TryGetProperty("pre_tokenizer", out var pre) || pre.ValueKind != JsonValueKind.Object)
            return "";

        if (TryGetSplitPattern(pre, out string direct)) return direct;

        if (pre.TryGetProperty("type", out var typeEl) && typeEl.ValueKind == JsonValueKind.String
            && typeEl.GetString() == "Sequence"
            && pre.TryGetProperty("pretokenizers", out var stages) && stages.ValueKind == JsonValueKind.Array)
        {
            foreach (var stage in stages.EnumerateArray())
                if (TryGetSplitPattern(stage, out string nested)) return nested;
        }
        return "";
    }

    private static bool TryGetSplitPattern(JsonElement pretokenizer, out string pattern)
    {
        pattern = "";
        if (pretokenizer.ValueKind != JsonValueKind.Object) return false;
        if (!pretokenizer.TryGetProperty("type", out var typeEl) || typeEl.ValueKind != JsonValueKind.String
            || typeEl.GetString() != "Split") return false;
        if (!pretokenizer.TryGetProperty("pattern", out var patternEl) || patternEl.ValueKind != JsonValueKind.Object) return false;
        if (!patternEl.TryGetProperty("Regex", out var regexEl) || regexEl.ValueKind != JsonValueKind.String) return false;
        string? value = regexEl.GetString();
        if (string.IsNullOrEmpty(value)) return false;
        pattern = value;
        return true;
    }

    /// <summary>
    /// Merges appear either as "a b" strings or as ["a","b"] pairs depending on the tokenizers
    /// version that wrote the file. Both normalise to the space-separated form.
    /// </summary>
    private static string[] ReadMerges(JsonElement model)
    {
        if (!model.TryGetProperty("merges", out var merges) || merges.ValueKind != JsonValueKind.Array)
            return [];

        var result = new List<string>();
        foreach (var merge in merges.EnumerateArray())
        {
            if (merge.ValueKind == JsonValueKind.String)
            {
                string? value = merge.GetString();
                if (!string.IsNullOrEmpty(value)) result.Add(value);
            }
            else if (merge.ValueKind == JsonValueKind.Array)
            {
                var parts = new List<string>(2);
                foreach (var part in merge.EnumerateArray())
                    if (part.ValueKind == JsonValueKind.String && part.GetString() is { } s) parts.Add(s);
                if (parts.Count == 2) result.Add(parts[0] + " " + parts[1]);
            }
        }
        return result.ToArray();
    }

    private readonly record struct TokenizerConfig(
        int? Bos, int? Eos, int? Unk, int? Pad, bool AddBos, bool AddPrefixSpace, string? ChatTemplate);

    private static TokenizerConfig ReadTokenizerConfig(string packageRoot, string[] tokens)
    {
        var byToken = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < tokens.Length; i++) byToken.TryAdd(tokens[i], i);

        int? bos = null, eos = null, unk = null, pad = null;
        bool addBos = false;
        bool addPrefixSpace = false;
        string? chatTemplate = null;

        foreach (string file in (string[])["tokenizer_config.json", "special_tokens_map.json"])
        {
            string path = Path.Combine(packageRoot, file);
            if (!File.Exists(path)) continue;
            try
            {
                using var document = JsonDocument.Parse(File.ReadAllBytes(path));
                var json = document.RootElement;
                if (json.ValueKind != JsonValueKind.Object) continue;

                bos ??= ResolveTokenId(json, "bos_token", byToken);
                eos ??= ResolveTokenId(json, "eos_token", byToken);
                unk ??= ResolveTokenId(json, "unk_token", byToken);
                pad ??= ResolveTokenId(json, "pad_token", byToken);

                if (json.TryGetProperty("add_bos_token", out var abt) && abt.ValueKind == JsonValueKind.True)
                    addBos = true;
                if (json.TryGetProperty("add_prefix_space", out var aps) && aps.ValueKind == JsonValueKind.True)
                    addPrefixSpace = true;
                if (chatTemplate is null
                    && json.TryGetProperty("chat_template", out var ct) && ct.ValueKind == JsonValueKind.String)
                    chatTemplate = ct.GetString();
            }
            catch (JsonException)
            {
                // Sidecars carry names and defaults, not semantics. A malformed one falls back to the
                // TokenizerSource defaults rather than blocking the package.
            }
        }
        string templatePath = Path.Combine(packageRoot, "chat_template.jinja");
        if (!File.Exists(templatePath)) templatePath = Path.Combine(packageRoot, "tokenizer-compat", "chat_template.jinja");
        if (chatTemplate is null && File.Exists(templatePath))
            chatTemplate = File.ReadAllText(templatePath);
        return new TokenizerConfig(bos, eos, unk, pad, addBos, addPrefixSpace, chatTemplate);
    }

    /// <summary>
    /// Detects a real SentencePiece-family vocabulary exported as HF BPE: a `normalizer` step
    /// (directly, or nested inside a `Sequence`) that replaces literal spaces with U+2581 ('▁')
    /// before merging. See the call site's doc comment for why this distinguishes it from
    /// GPT-2/Llama3-style byte-level BPE despite both declaring `model.type: "BPE"`.
    /// </summary>
    private static bool HasSpaceToMetaspaceNormalizer(JsonElement root)
    {
        if (!root.TryGetProperty("normalizer", out var normalizer) || normalizer.ValueKind != JsonValueKind.Object)
            return false;

        if (normalizer.TryGetProperty("type", out var seqType) && seqType.ValueKind == JsonValueKind.String
            && seqType.GetString() == "Sequence"
            && normalizer.TryGetProperty("normalizers", out var sub) && sub.ValueKind == JsonValueKind.Array)
        {
            foreach (var step in sub.EnumerateArray())
                if (IsSpaceToMetaspaceReplace(step)) return true;
            return false;
        }

        return IsSpaceToMetaspaceReplace(normalizer);
    }

    private static bool IsSpaceToMetaspaceReplace(JsonElement normalizer)
    {
        if (normalizer.ValueKind != JsonValueKind.Object) return false;
        if (!normalizer.TryGetProperty("type", out var type) || type.ValueKind != JsonValueKind.String
            || type.GetString() != "Replace")
            return false;
        if (!normalizer.TryGetProperty("content", out var content) || content.ValueKind != JsonValueKind.String
            || content.GetString() != "▁")
            return false;
        return normalizer.TryGetProperty("pattern", out var pattern) && pattern.ValueKind == JsonValueKind.Object
            && pattern.TryGetProperty("String", out var patStr) && patStr.ValueKind == JsonValueKind.String
            && patStr.GetString() == " ";
    }

    /// <summary>
    /// Real, distinct signal from `tokenizer_config.json`'s own `add_prefix_space` field (which
    /// this loader already reads into `config.AddPrefixSpace`): some real SPM-style BPE exports
    /// (confirmed for VoxCPM2's checkpoint -- found via a real first-token tokenization mismatch
    /// against the vendored C++ reference, not guessed) declare an UNCONDITIONAL
    /// `{"type": "Prepend", "prepend": "▁"}` normalizer step ahead of the space-to-metaspace
    /// `Replace` step, rather than (or in addition to) setting `add_prefix_space` in
    /// `tokenizer_config.json`. The real HF `tokenizers` library always runs the FULL declared
    /// normalizer sequence, so this step is authoritative on its own -- checking `AddPrefixSpace`
    /// alone silently drops the leading `▁` this loader's earlier version relied solely on that
    /// field for, producing a real, different first-token id than the reference for any prompt
    /// (confirmed: only the very first token differed, everything after matched exactly).
    /// </summary>
    private static bool HasPrependMetaspaceNormalizer(JsonElement root)
    {
        if (!root.TryGetProperty("normalizer", out var normalizer) || normalizer.ValueKind != JsonValueKind.Object)
            return false;

        if (normalizer.TryGetProperty("type", out var seqType) && seqType.ValueKind == JsonValueKind.String
            && seqType.GetString() == "Sequence"
            && normalizer.TryGetProperty("normalizers", out var sub) && sub.ValueKind == JsonValueKind.Array)
        {
            foreach (var step in sub.EnumerateArray())
                if (IsPrependMetaspace(step)) return true;
            return false;
        }

        return IsPrependMetaspace(normalizer);
    }

    private static bool IsPrependMetaspace(JsonElement normalizer)
    {
        if (normalizer.ValueKind != JsonValueKind.Object) return false;
        if (!normalizer.TryGetProperty("type", out var type) || type.ValueKind != JsonValueKind.String
            || type.GetString() != "Prepend")
            return false;
        return normalizer.TryGetProperty("prepend", out var prepend) && prepend.ValueKind == JsonValueKind.String
            && prepend.GetString() == "▁";
    }

    /// <summary>
    /// A special token is either a bare string or an object with a <c>content</c> field, depending on
    /// which file and which tokenizers version wrote it.
    /// </summary>
    private static int? ResolveTokenId(JsonElement json, string name, Dictionary<string, int> byToken)
    {
        if (!json.TryGetProperty(name, out var element)) return null;
        string? content = element.ValueKind switch
        {
            JsonValueKind.String => element.GetString(),
            JsonValueKind.Object when element.TryGetProperty("content", out var c)
                && c.ValueKind == JsonValueKind.String => c.GetString(),
            _ => null,
        };
        return content is not null && byToken.TryGetValue(content, out int id) ? id : null;
    }
}
