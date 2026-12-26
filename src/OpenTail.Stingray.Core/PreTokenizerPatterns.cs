using System.Diagnostics.CodeAnalysis;

namespace OpenTail.Stingray.Core;

/// <summary>
/// Byte-level BPE pre-tokenizer split patterns, keyed on the GGUF <c>tokenizer.ggml.pre</c> field.
///
/// <para>A byte-level BPE vocabulary does not fully determine its tokenization: the merge table says
/// how pieces combine, and the pre-tokenizer regex says where the text is cut into pieces in the
/// first place. Two models can share a vocabulary and still tokenize the same string differently.
/// GGUF records which pre-tokenizer a model was trained with in <c>tokenizer.ggml.pre</c>, and
/// getting it wrong is silent: the pieces still reassemble, so <c>Decode(Encode(s)) == s</c> holds
/// and only the token IDs — the thing the model actually sees — are wrong.</para>
///
/// <para><b>Patterns are ported from llama.cpp</b> (MIT), <c>src/llama-vocab.cpp</c>, the
/// <c>llm_tokenizer_bpe</c> constructor; local reference copy at
/// <c>examples/llama.cpp/llama.cpp/src/llama-vocab.cpp</c>, binary build <c>b8585-cpu</c>. Each
/// pre-type maps to an ORDERED LIST, not one pattern: llama.cpp's <c>unicode_regex_split</c> applies
/// them as a cascade, each one further splitting the pieces produced by the previous. Several
/// pre-types rely on that (<c>smollm</c> splits digits out first, then applies the GPT-2 pattern to
/// what is left).</para>
///
/// <para><b>Known deviation:</b> llama.cpp splits over Unicode codepoints; .NET <see cref="Regex"/>
/// works over UTF-16 code units, so a character outside the BMP is two chars to a class like
/// <c>\p{L}</c>. This affects astral-plane text (emoji, rare CJK extensions) only, and matches the
/// caveat already carried by the Tekken pattern.</para>
/// </summary>
public static partial class PreTokenizerPatterns
{
    // --- Pattern sources -------------------------------------------------------------------
    // Each [GeneratedRegex] is compiled at build time, which is what keeps this NativeAOT-safe;
    // RegexOptions.Compiled would need runtime codegen and must not be used here.

    /// <summary>
    /// GPT-2's original split. Also the correct pattern for <c>mpt</c>, <c>olmo</c>, <c>jais</c>,
    /// <c>trillion</c> and <c>granite-docling</c>, which llama.cpp maps onto the same case.
    /// </summary>
    [GeneratedRegex("""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)""")]
    private static partial Regex Gpt2();

    /// <summary>Single digit. Used as the first stage of the StarCoder/SmolLM cascade.</summary>
    [GeneratedRegex("""\p{N}""")]
    private static partial Regex SingleDigit();

    // llama.cpp LLAMA_VOCAB_PRE_TYPE_DEFAULT cascade (llm_tokenizer_bpe `default:`).
    [GeneratedRegex("""[\p{P}\$\+<=>\^~\|]+""")]
    private static partial Regex DefaultPunct();

    [GeneratedRegex("""\p{N}+""")]
    private static partial Regex DigitRun();

    [GeneratedRegex("""[0-9][0-9][0-9]""")]
    private static partial Regex Digit3();

    /// <summary>
    /// Llama-3 family. Differs from GPT-2 in three ways that change real text: case-insensitive
    /// contractions, any single non-alphanumeric may attach to a following word (not just a space),
    /// and digit runs are capped at three.
    /// </summary>
    [GeneratedRegex("""(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    private static partial Regex Llama3();

    /// <summary>
    /// k2-horizon (llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_K2_HORIZON, revision 36d818e16). Llama-3 with two changes: the contractions are
    /// matched case-sensitively, and a letter run may contain combining marks (\p{M}) and ZWNJ/ZWJ (U+200C/U+200D).
    /// </summary>
    [GeneratedRegex("""(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|‌|‍)+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    private static partial Regex K2Horizon();

    /// <summary>
    /// bailingmoe / bailingmoe2 / llada-moe (llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_BAILINGMOE, revision 36d818e16). A GPT-style pattern whose
    /// contractions are case-insensitive and whose letter runs and digit runs are split as in the upstream regex. Llama's possessive quantifiers
    /// are written as greedy here, as llama.cpp does (its FIXME notes the same change).
    /// </summary>
    [GeneratedRegex("""'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""")]
    private static partial Regex BailingMoe();

    /// <summary>
    /// JAIS-2. Identical to Llama-3 except the trailing whitespace-run alternative cascades
    /// through descending fixed lengths (512, 256, ..., 1) before falling to a single space —
    /// an optimization for text with very long whitespace runs (heavy code indentation).
    /// </summary>
    [GeneratedRegex("""(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s{512}(?!\S)|\s{256}(?!\S)|\s{128}(?!\S)|\s{64}(?!\S)|\s{32}(?!\S)|\s{16}(?!\S)|\s{8}(?!\S)|\s{4}(?!\S)|\s{1,2}(?!\S)|\s{1}""")]
    private static partial Regex Jais2();

    /// <summary>
    /// Qwen-2 family (which is what Qwen3 GGUFs declare). As Llama-3 but with single digits.
    /// </summary>
    [GeneratedRegex("""(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    private static partial Regex Qwen2();

    /// <summary>Qwen-3.5 family. As Qwen-2 but combining marks join their base letter.</summary>
    [GeneratedRegex("""(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    private static partial Regex Qwen35();

    /// <summary>
    /// Spark-X tail (llama.cpp <c>LLAMA_VOCAB_PRE_TYPE_SPARK2_5</c>, last stage of its cascade). Same first
    /// alternatives as the Hunyuan-Dense tail, but punctuation runs do not absorb trailing newlines, and a lone
    /// <c>\r</c>/<c>\n</c> is its own piece.
    /// </summary>
    [GeneratedRegex("""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+|[\r\n]|\s+(?!\S)|\s+""")]
    private static partial Regex SparkTail();

    /// <summary>
    /// Laguna's first stage (llama.cpp <c>LLAMA_VOCAB_PRE_TYPE_LAGUNA</c>): runs of non-newline characters and runs of
    /// newlines are split apart before the Qwen-2 cascade.
    /// </summary>
    [GeneratedRegex("""[^\n]+|[\n]+""")]
    private static partial Regex LagunaLines();

    /// <summary>
    /// Mistral Tekken (Mistral-Nemo / Ministral / Pixtral). Taken from the model's own
    /// <c>tokenizer.json</c> <c>pre_tokenizer</c> pattern rather than llama.cpp's ASCII-approximated
    /// rewrite — llama.cpp rewrote it because <c>std::regex</c> lacks Unicode categories, and .NET
    /// does not have that limitation.
    /// </summary>
    [GeneratedRegex("""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    private static partial Regex Tekken();

    /// <summary>
    /// Flint, the third stage (llama.cpp 36d818e16 <c>llama-vocab.cpp</c> 290). The first two stages are
    /// <see cref="DigitRun3"/> and <see cref="Cjk"/>. The CJK ranges are the same class as there.
    /// </summary>
    [GeneratedRegex("""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    private static partial Regex Flint();

    /// <summary>1-3 digit numbers. First stage of the Hunyuan-Dense/DeepSeek3/JoyAI cascade.</summary>
    [GeneratedRegex("""\p{N}{1,3}""")]
    private static partial Regex DigitRun3();

    /// <summary>CJK block (Han + Hiragana + Katakana). Second stage of the same cascade.</summary>
    [GeneratedRegex("""[一-龥぀-ゟ゠-ヿ]+""")]
    private static partial Regex Cjk();

    /// <summary>
    /// Hunyuan-Dense (distinct from the plain <c>hunyuan</c>/Qwen-2 pre-type above), DeepSeek3-LLM,
    /// and JoyAI-LLM share this third stage. Punctuation-then-Latin, then letters/marks, then
    /// punctuation/symbol runs, then whitespace.
    /// </summary>
    [GeneratedRegex("""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    private static partial Regex HunyuanDenseTail();

    /// <summary>
    /// AFMoE digits (llama.cpp's custom <c>\p{AFMoE_digits}</c>, written from memory): a digit run is split right-aligned into
    /// groups of three, with a 1-2 digit lead group when the length is not a multiple of 3. The lookahead keeps exactly a multiple
    /// of three digits after each group, which backtracks the greedy {1,3} to the right lead length.
    /// </summary>
    [GeneratedRegex("""\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))""")]
    private static partial Regex AfmoeDigits();

    /// <summary>AFMoE's CJK class (Han, extension A, Hiragana, Katakana, Hangul syllables, fullwidth forms), written from memory.</summary>
    [GeneratedRegex("""[一-鿿㐀-䶿぀-ゟ゠-ヿ가-힯＀-￯]+""")]
    private static partial Regex AfmoeCjk();

    /// <summary>
    /// GPT-4o family (also used by Llama 4, Kanana-2, and Talkie — llama.cpp folds all four onto
    /// the same LLAMA_VOCAB_PRE_TYPE_GPT4O case). Ported from the ORIGINAL tokenizer.json regex
    /// (llama-vocab.cpp's own comment marks it "original regex from tokenizer.json"), not
    /// llama.cpp's std::regex-compatible ASCII rewrite of it — same reasoning as <see cref="Tekken"/>'s
    /// choice: .NET's Unicode-category (`\p{L}`, `\p{N}`, etc.) and lookahead support means the
    /// original is directly usable, and it's the ground truth the ASCII rewrite was itself
    /// approximating. Distinguishes leading-uppercase-run vs. trailing-lowercase-run word shapes
    /// (title case vs. camelCase-tail), each optionally followed by a contraction suffix.
    /// </summary>
    [GeneratedRegex("""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    private static partial Regex Gpt4o();

    /// <summary>
    /// DeepSeek-LLM (llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM) letter stage: an optional whitespace then a run of
    /// the explicit letter ranges from llama-vocab.cpp. The ranges above U+FFFF are written as UTF-16 surrogate
    /// pairs because a .NET character class works on 16-bit units.
    /// </summary>
    [GeneratedRegex("""\s?(?:[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ]|\uD801[\uDC00-\uDC4F]|\uD801[\uDCB0-\uDCD3]|\uD801[\uDCD8-\uDCFB]|\uD803[\uDC80-\uDCB2]|\uD803[\uDCC0-\uDCF2]|\uD806[\uDCA0-\uDCDF]|\uD83A[\uDD00-\uDD43])+""")]
    private static partial Regex DeepSeekLlmLetters();

    /// <summary>DeepSeek-LLM punctuation stage: ASCII and full-width punctuation runs.</summary>
    [GeneratedRegex("""\s?[!-/:-~！-／：-～‘-‟　-。]+""")]
    private static partial Regex DeepSeekLlmPunct();

    /// <summary>DeepSeek-LLM CJK stage: Han, U+0800-U+4E00 and Hangul runs.</summary>
    [GeneratedRegex("""[一-龥ࠀ-一가-퟿]+""")]
    private static partial Regex DeepSeekLlmCjk();

    /// <summary>DeepSeek-LLM first stage: each newline is its own piece.</summary>
    [GeneratedRegex("""[\r\n]""")]
    private static partial Regex SingleNewline();

    /// <summary>DeepSeek-LLM trailing-whitespace stage.</summary>
    [GeneratedRegex("""\s+$""")]
    private static partial Regex TrailingSpace();

    /// <summary>DeepSeek-LLM digit stage: whole number runs.</summary>
    [GeneratedRegex("""\p{N}+""")]
    private static partial Regex NumberRun();

    /// <summary>
    /// EXAONE-MoE (llama.cpp LLAMA_VOCAB_PRE_TYPE_EXAONE_MOE, the original tokenizer.json regex). Unlike GPT-2, a
    /// letter run may continue across single spaces, so " is an" can be one piece and one token.
    /// </summary>
    [GeneratedRegex("""(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+""")]
    private static partial Regex ExaoneMoe();

    /// <summary>
    /// Youtu (llama.cpp LLAMA_VOCAB_PRE_TYPE_YOUTU) first stage: Hangul, CJK punctuation, Bopomofo and
    /// Han/Kana runs each become their own piece, so a space before CJK text stays a separate piece.
    /// </summary>
    [GeneratedRegex("""[가-힣ㄱ-ㆎ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[一-龥぀-ゟ゠-ヿ]+""")]
    private static partial Regex YoutuCjk();

    /// <summary>Youtu second stage: the GPT-4o word shapes with single digits (<c>\p{N}</c>, not 1-3).</summary>
    [GeneratedRegex("""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    private static partial Regex YoutuTail();

    // --- Registry --------------------------------------------------------------------------

    /// <summary>
    /// Resolves the pre-tokenizer cascade for a <c>tokenizer.ggml.pre</c> value.
    /// </summary>
    /// <param name="pre">The raw metadata value. Empty, absent or "default" resolves to llama.cpp's
    /// LLAMA_VOCAB_PRE_TYPE_DEFAULT cascade (punctuation runs, GPT-2, digit runs).</param>
    /// <param name="patterns">The ordered cascade to apply.</param>
    /// <returns>
    /// <c>true</c> when <paramref name="pre"/> is a value this table recognises. <c>false</c> means
    /// the value is unknown, and <paramref name="patterns"/> is then the GPT-2 fallback — usable,
    /// but the caller should surface that the model's declared pre-tokenizer is not implemented,
    /// because the failure it produces is silent.
    /// </returns>
    public static bool TryResolve(string? pre, out Regex[] patterns)
    {
        switch (pre)
        {
            // llama.cpp: LLAMA_VOCAB_PRE_TYPE_GPT2 and the cases folded onto it. exaone4 is a
            // deliberate llama.cpp choice, not an oversight — confirmed against llama-vocab.cpp:
            // tokenizer_pre=="exaone4" maps to the plain GPT2 pre_type, distinct from "exaone"
            // (already covered below under the SmolLM/digit-split group) and "exaone-moe" (its
            // own dedicated pre_type, below).
            // llama.cpp: an absent tokenizer.ggml.pre (or "default") is LLAMA_VOCAB_PRE_TYPE_DEFAULT,
            // whose BPE cascade splits punctuation/symbol runs out FIRST, then applies the GPT-2
            // pattern, then digit runs (llm_tokenizer_bpe's `default:` case). This used to fall
            // into the plain GPT-2 group, so e.g. StableLM-zephyr (no pre key) tokenized " = "
            // differently from token 0 of wikitext — found 2026-09-26 against llama-tokenize.
            case null or "":
            case "default":
                patterns = [DefaultPunct(), Gpt2(), DigitRun(), Digit3()];
                return true;

            case "gpt-2":
            case "modern-bert":
            case "mpt":
            case "olmo":
            case "jais":
            case "trillion":
            case "granite-docling":
            case "exaone4":
                patterns = [Gpt2()];
                return true;

            // llama.cpp: LLAMA_VOCAB_PRE_TYPE_SMOLLM and the cases folded onto it. Two stages —
            // digits are split out individually BEFORE the GPT-2 pattern sees the text.
            case "smollm":
            case "starcoder":
            case "refact":
            case "command-r":
            case "codeshell":
            case "exaone":
            case "minerva-7b":
            case "mellum2":
                patterns = [SingleDigit(), Gpt2()];
                return true;

            // glm4 / chatglm-bpe are llama.cpp's LLAMA_VOCAB_PRE_TYPE_CHATGLM4, whose single regex is character
            // for character the Llama-3 one. Missing until 2026-09-27: GLM-4.5 fell back to GPT-2 and turned
            // " 2000" into one token instead of " " + "200" + "0", doubling wikitext perplexity (docs/102 #16).
            // lfm2 (and the other aliases below) are LLAMA_VOCAB_PRE_TYPE_LLAMA3 in llama-vocab.cpp.
            // k2-horizon: its own regex (see K2Horizon()); clean_spaces is false upstream and ignore_merges is not set.
            case "k2-horizon":
                patterns = [K2Horizon()];
                return true;

            // bailingmoe / bailingmoe2 / llada-moe share one regex in llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_BAILINGMOE); clean_spaces is false upstream.
            case "bailingmoe" or "bailingmoe2" or "llada-moe":
                patterns = [BailingMoe()];
                return true;

            case "llama3":
            case "llama-v3":
            case "llama-bpe":
            case "falcon3":
            case "falcon-h1":
            case "pixtral":
            case "midm-2.0":
            case "lfm2":
            case "jina-v5-nano":
            case "dbrx":
            case "smaug-bpe":
            case "glm4":
            case "chatglm-bpe":
                patterns = [Llama3()];
                return true;

            case "jais-2":
                patterns = [Jais2()];
                return true;

            case "qwen2":
            case "stablelm2":
            case "hunyuan":
            case "solar-open":
                patterns = [Qwen2()];
                return true;

            // llama.cpp maps "qwen4" (Qwen4-35B-A3B) to LLAMA_VOCAB_PRE_TYPE_QWEN35 with ignore_merges set.
            case "qwen35":
            case "qwen4":
                patterns = [Qwen35()];
                return true;

            case "tekken":
                patterns = [Tekken()];
                return true;

            // llama.cpp LLAMA_VOCAB_PRE_TYPE_SPARK2_5 (llama-vocab.cpp): 1-3 digits, CJK, Spark tail, then single digits.
            case "spark2_5":
                patterns = [DigitRun3(), Cjk(), SparkTail(), SingleDigit()];
                return true;

            // llama.cpp LLAMA_VOCAB_PRE_TYPE_LAGUNA (llama-vocab.cpp): newline runs, then the Qwen-2 cascade.
            case "laguna":
                patterns = [LagunaLines(), Qwen2()];
                return true;

            // llama.cpp: LLAMA_VOCAB_PRE_TYPE_HUNYUAN_DENSE and the cases folded onto it
            // (DEEPSEEK3_LLM, JOYAI_LLM) — distinct from plain "hunyuan" above, which uses the
            // Qwen-2 cascade instead.
            case "hunyuan-dense":
            case "deepseek3-llm":
            case "joyai-llm":
                patterns = [DigitRun3(), Cjk(), HunyuanDenseTail()];
                return true;

            // llama.cpp: LLAMA_VOCAB_PRE_TYPE_AFMOE (Arcee Trinity): custom right-aligned digit groups, a wider CJK class, then the
            // same punctuation/letter/whitespace tail as the Hunyuan-Dense cascade.
            case "afmoe":
                patterns = [AfmoeDigits(), AfmoeCjk(), HunyuanDenseTail()];
                return true;

            case "deepseek-llm":
                patterns = [SingleNewline(), DeepSeekLlmLetters(), DeepSeekLlmPunct(), TrailingSpace(), DeepSeekLlmCjk(), NumberRun()];
                return true;

            case "exaone-moe":
                patterns = [ExaoneMoe()];
                return true;

            case "youtu":
                patterns = [YoutuCjk(), YoutuTail()];
                return true;

            // llama.cpp: LLAMA_VOCAB_PRE_TYPE_GPT4O and the cases folded onto it. gpt-oss
            // declares "gpt-4o" (confirmed against a real gpt-oss-20b-MXFP4.gguf's own
            // tokenizer.ggml.pre metadata, 2026-09-02 -- docs/done/060-gpt-oss-implementation-plan.md).
            case "gpt-4o":
            case "llama4":
            case "kanana2":
            case "talkie":
            // llama.cpp maps "inkling2" to the same rule, with ignore_merges set.
            case "inkling2":
                patterns = [Gpt4o()];
                return true;

            // llama.cpp: LLAMA_VOCAB_PRE_TYPE_FLINT (llama-vocab.cpp 286 to 290).
            case "flint":
                patterns = [DigitRun3(), Cjk(), Flint()];
                return true;

            default:
                patterns = [Gpt2()];
                return false;
        }
    }

    /// <summary>
    /// llama.cpp's <c>ignore_merges</c> (llama-vocab.cpp, set per pre-type): a pre-tokenized piece that is already a
    /// whole vocabulary entry is emitted as that token instead of being rebuilt by BPE merges. Merges usually
    /// rebuild the same token, but not always, so the flag is part of the tokenization contract.
    /// </summary>
    public static bool IgnoresMerges(string? pre) => pre is
        "llama3" or "llama-v3" or "llama-bpe" or "falcon3" or "falcon-h1" or "pixtral" or "midm-2.0" or "lfm2"
        or "jina-v5-nano" or "tekken" or "minicpm5" or "youtu" or "granite-embed-multi-97m" or "qwen4" or "inkling2";

    /// <summary>
    /// Applies a cascade to <paramref name="text"/>, returning the pieces in order. Mirrors
    /// llama.cpp's <c>unicode_regex_split</c>: every regex splits the pieces the previous one
    /// produced, and an unmatched gap is itself a piece — dropping gaps would silently discard input.
    /// </summary>
    public static List<string> Split(string text, Regex[] patterns)
    {
        ArgumentNullException.ThrowIfNull(patterns);

        var pieces = new List<string>(1) { text };
        var next = new List<string>();

        foreach (var pattern in patterns)
        {
            next.Clear();
            foreach (var piece in pieces)
                SplitOne(piece, pattern, next);
            (pieces, next) = (next, pieces);
        }

        return pieces;
    }

    private static void SplitOne(string piece, Regex pattern, List<string> into)
    {
        if (piece.Length == 0) return;

        int pos = 0;
        foreach (Match m in pattern.Matches(piece))
        {
            if (m.Index > pos) into.Add(piece[pos..m.Index]);
            if (m.Length > 0) into.Add(m.Value);
            pos = m.Index + m.Length;
        }
        if (pos < piece.Length) into.Add(piece[pos..]);
    }

    /// <summary>
    /// Every <c>tokenizer.ggml.pre</c> value this table implements. Exposed so diagnostics and tests
    /// can enumerate coverage rather than restating the list.
    /// </summary>
    [SuppressMessage("Performance", "CA1861:Avoid constant arrays as arguments",
        Justification = "Read once by diagnostics and tests, not on a hot path.")]
    public static IReadOnlyList<string> KnownPreTypes { get; } =
    [
        "gpt-2", "mpt", "olmo", "jais", "trillion", "granite-docling", "exaone4",
        "smollm", "starcoder", "refact", "command-r", "codeshell", "exaone", "minerva-7b", "mellum2",
        "llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "pixtral", "midm-2.0", "lfm2", "jina-v5-nano", "k2-horizon", "bailingmoe", "bailingmoe2", "llada-moe",
        "dbrx", "smaug-bpe", "glm4", "chatglm-bpe",
        "jais-2",
        "qwen2", "stablelm2", "hunyuan", "solar-open", "afmoe",
        "qwen35", "qwen4",
        "tekken",
        "spark2_5", "laguna",
        "hunyuan-dense", "deepseek3-llm", "joyai-llm", "flint", "modern-bert", "inkling2",
    ];
}
