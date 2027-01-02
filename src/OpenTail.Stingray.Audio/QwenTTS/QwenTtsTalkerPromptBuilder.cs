
namespace OpenTail.Stingray.Audio.QwenTTS;

/// <summary>
/// Real Talker prompt composition, transcribed exactly from the real
/// `examples/qwentts.cpp/src/prompt-builder.h` (`prompt_builder_build`), restricted to the
/// "base" case: `auto` language (no language tag), no named speaker, no voice-design instruct,
/// no in-context-learning (ICL) reference audio. This is the simplest real path (matches this
/// project's other TTS pipelines' scope), NOT a simplification of the math itself -- every row
/// this class produces is the same real sum-of-two-streams composition the full prompt builder
/// uses for this configuration.
///
/// <para>Real per-position composition (real, not guessed): two parallel streams --
/// `text(input_ids) -&gt; text_embedding -&gt; text_proj.fc1 -&gt; SiLU -&gt; text_proj.fc2` (151936-&gt;2048-&gt;1024)
/// and `codec_embd(codec_ids)` (3072-&gt;1024, or `tts_bos`/`tts_eos`/`tts_pad` for the text-stream's
/// special/pad rows) -- summed per row. Real layout for auto-language, no-speaker, no-ICL:</para>
/// <code>
/// row 0..2:  text_proj(role_ids[0:3])                         (no codec contribution)
/// row 3..6:  [tts_pad,tts_pad,tts_pad,tts_bos] + codec_embd([nothink,think_bos,think_eos,codec_pad])
/// row 7..7+N_text-1: text_proj(utterance_ids) + codec_pad
/// row next:  tts_eos + codec_pad
/// row next:  tts_pad + codec_bos
/// </code>
/// <para>Real special ids confirmed via this GGUF's own metadata (not guessed):
/// `qwen3-tts.text.tts_bos_id`=151672, `tts_eos_id`=151673, `tts_pad_id`=151671;
/// `qwen3-tts.codec.nothink_id`=2155, `think_bos_id`=2156, `think_eos_id`=2157, `pad_id`=2148,
/// `bos_id`=2149.</para>
/// </summary>
public static class QwenTtsTalkerPromptBuilder
{
    public const int TextEmbedDim = 2048;
    /// <summary>Default 0.6B width used by the current generation path.</summary>
    public const int TalkerHiddenDim = 1024;

    public sealed record SpecialTokenIds(
        int TtsBosId, int TtsEosId, int TtsPadId,
        int CodecNothinkId, int CodecThinkId, int CodecThinkBosId, int CodecThinkEosId, int CodecPadId, int CodecBosId, int CodecEosId);

    /// <summary>A named CustomVoice speaker and its codec embedding row.</summary>
    public sealed record SpeakerEntry(string Name, int CodecId, string Dialect);

    internal sealed record PromptLayout(int[] InstructionIds, int[] RoleIds, int[] HeadIds, int[] CodecLeft, int[] TextIds, int NumRows);

    /// <summary>Builds the token/codec row ordering shared by Base, CustomVoice and VoiceDesign.</summary>
    internal static PromptLayout CreateLayout(IReadOnlyList<int> utteranceIds, IReadOnlyList<int> instructionIds,
        IReadOnlyList<int> codecLeft, int? speakerCodecId = null)
    {
        int nText = utteranceIds.Count - 3 - 5;
        if (nText <= 0)
            throw new InvalidOperationException($"QwenTTS prompt: tokenized prompt too short (N={utteranceIds.Count}) for any utterance text.");

        var codec = codecLeft.ToList();
        if (speakerCodecId.HasValue)
        {
            if (codec.Count == 0)
                throw new InvalidOperationException("QwenTTS prompt: speaker codec row requires a codec prefix.");
            codec.Insert(codec.Count - 1, speakerCodecId.Value);
        }

        int[] instruction = instructionIds.ToArray();
        int[] role = utteranceIds.Take(3).ToArray();
        return new PromptLayout(instruction, role, instruction.Concat(role).ToArray(), codec.ToArray(),
            utteranceIds.Skip(3).Take(nText).ToArray(), instructionIds.Count + 3 + codec.Count + nText + 2);
    }

    /// <summary>Real Talker weights needed for prompt composition, loaded once (the text embedding table alone is ~300M elements -- must not be re-dequantized per call).</summary>
    public sealed class Weights
    {
        public required float[] TextEmbd { get; init; } // [151936,2048] native
        public required float[] Fc1Weight { get; init; } // [2048,2048] native [out,in]
        public required float[] Fc1Bias { get; init; }
        public required float[] Fc2Weight { get; init; } // [talker width,2048] native [out,in]
        public required float[] Fc2Bias { get; init; }
        public required float[] CodecEmbd { get; init; } // [3072,talker width] native
        public required SpecialTokenIds Specials { get; init; }

        /// <summary>Talker width from the text projection output bias.</summary>
        public int HiddenDim => Fc2Bias.Length;

        public static Weights Load(GgufModel model) => new()
        {
            TextEmbd = GetTensorF32(model, "talker.text_embd.weight"),
            Fc1Weight = GetTensorF32(model, "talker.text_proj.fc1.weight"),
            Fc1Bias = GetTensorF32(model, "talker.text_proj.fc1.bias"),
            Fc2Weight = GetTensorF32(model, "talker.text_proj.fc2.weight"),
            Fc2Bias = GetTensorF32(model, "talker.text_proj.fc2.bias"),
            CodecEmbd = GetTensorF32(model, "talker.codec_embd.weight"),
            Specials = ReadSpecials(model),
        };
    }

    public static SpecialTokenIds ReadSpecials(GgufModel model) => new(
        TtsBosId: model.GetMetadata("qwen3-tts.text.tts_bos_id", 0),
        TtsEosId: model.GetMetadata("qwen3-tts.text.tts_eos_id", 0),
        TtsPadId: model.GetMetadata("qwen3-tts.text.tts_pad_id", 0),
        CodecNothinkId: model.GetMetadata("qwen3-tts.codec.nothink_id", 0),
        CodecThinkId: model.GetMetadata("qwen3-tts.codec.think_id", 0),
        CodecThinkBosId: model.GetMetadata("qwen3-tts.codec.think_bos_id", 0),
        CodecThinkEosId: model.GetMetadata("qwen3-tts.codec.think_eos_id", 0),
        CodecPadId: model.GetMetadata("qwen3-tts.codec.pad_id", 0),
        CodecBosId: model.GetMetadata("qwen3-tts.codec.bos_id", 0),
        CodecEosId: model.GetMetadata("qwen3-tts.codec.eos_id", 0));

    /// <summary>Text embedding lookup, fc1, SiLU, then fc2 to the talker width.</summary>
    public static float[] ProjectTextIds(Weights w, IReadOnlyList<int> ids)
    {
        int count = ids.Count, width = w.HiddenDim;
        if (count == 0) return [];

        // Project each distinct token once. The batched projection reuses the
        // projection weights across prompt rows, as in the engine's prefill path.
        var unique = new Dictionary<int, int>();
        var rowMap = new int[count];
        for (int i = 0; i < count; i++)
        {
            if (!unique.TryGetValue(ids[i], out int row))
            {
                row = unique.Count;
                unique.Add(ids[i], row);
            }
            rowMap[i] = row;
        }

        int n = unique.Count;
        var embeds = new float[checked(n * TextEmbedDim)];
        foreach (var (id, row) in unique)
            Array.Copy(w.TextEmbd, (long)id * TextEmbedDim, embeds, (long)row * TextEmbedDim, TextEmbedDim);

        var hidden = new float[checked(n * TextEmbedDim)];
        var projected = new float[checked(n * width)];
        // Parallelise output rows and reuse each weight row across tokens. Keep
        // the original scalar accumulation order for reproducible speech.
        float[] fc1 = w.Fc1Weight, bias1 = w.Fc1Bias, fc2 = w.Fc2Weight, bias2 = w.Fc2Bias;
        Cpu.SimdKernels.ParallelForCapped(0, TextEmbedDim, o =>
        {
            int weightOffset = o * TextEmbedDim;
            for (int row = 0; row < n; row++)
            {
                float sum = bias1[o];
                int inputOffset = row * TextEmbedDim;
                for (int k = 0; k < TextEmbedDim; k++)
                    sum += fc1[weightOffset + k] * embeds[inputOffset + k];
                hidden[inputOffset + o] = sum / (1f + MathF.Exp(-sum));
            }
        });
        Cpu.SimdKernels.ParallelForCapped(0, width, o =>
        {
            int weightOffset = o * TextEmbedDim;
            for (int row = 0; row < n; row++)
            {
                float sum = bias2[o];
                int inputOffset = row * TextEmbedDim;
                for (int k = 0; k < TextEmbedDim; k++)
                    sum += fc2[weightOffset + k] * hidden[inputOffset + k];
                projected[row * width + o] = sum;
            }
        });

        var result = new float[checked(count * width)];
        for (int i = 0; i < count; i++)
            projected.AsSpan(rowMap[i] * width, width).CopyTo(result.AsSpan(i * width, width));
        return result;
    }

    public static float[] CodecEmbedRow(Weights w, int codecId)
    {
        var row = new float[w.HiddenDim];
        Array.Copy(w.CodecEmbd, (long)codecId * w.HiddenDim, row, 0, w.HiddenDim);
        return row;
    }

    /// <summary>
    /// The makers use Qwen2Tokenizer and the talker files do not say so. The general default cuts words such as "I'm" and "let's" into other pieces than the voice
    /// was taught with (found 2027-01-01).
    /// </summary>
    public static GgufTokenizer Tokenizer(GgufModel talker) => GgufTokenizer.FromGgufModel(talker, undeclaredPre: "qwen2");

    /// <summary>
    /// Real language table (`qwen3-tts.codec.language_ids`/`language_names`, real 10-language
    /// GGUF metadata, e.g. "english"=id, "chinese"=id, ... -- lowercase-name keyed). Case-
    /// insensitive lookup, matching the real `prompt_builder_build`'s own `tolower` handling.
    /// </summary>
    public static IReadOnlyDictionary<string, int> ReadLanguageTable(GgufModel model)
    {
        var table = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        if (model.Metadata.TryGetValue("qwen3-tts.codec.language_ids", out var idsObj) && idsObj is object[] ids &&
            model.Metadata.TryGetValue("qwen3-tts.codec.language_names", out var namesObj) && namesObj is object[] names &&
            ids.Length == names.Length)
        {
            for (int i = 0; i < ids.Length; i++)
                table[(string)names[i]] = Convert.ToInt32(ids[i]);
        }
        return table;
    }

    /// <summary>Reads the optional CustomVoice speaker table from the talker GGUF.</summary>
    public static IReadOnlyList<SpeakerEntry> ReadSpeakerTable(GgufModel model) => ReadSpeakerTable(model.Metadata);

    internal static IReadOnlyList<SpeakerEntry> ReadSpeakerTable(IReadOnlyDictionary<string, object> metadata)
    {
        if (!metadata.TryGetValue("qwen3-tts.codec.speaker_names", out var namesObj) || namesObj is not object[] names ||
            !metadata.TryGetValue("qwen3-tts.codec.speaker_ids", out var idsObj) || idsObj is not object[] ids)
            return [];
        if (names.Length != ids.Length)
            throw new InvalidDataException($"QwenTTS speaker metadata length mismatch (names={names.Length}, ids={ids.Length}).");

        object[] dialects = metadata.TryGetValue("qwen3-tts.codec.speaker_dialects", out var dialectsObj) && dialectsObj is object[] values
            ? values
            : [];
        if (dialects.Length != 0 && dialects.Length != names.Length)
            throw new InvalidDataException($"QwenTTS speaker dialect metadata length mismatch (names={names.Length}, dialects={dialects.Length}).");

        var speakers = new SpeakerEntry[names.Length];
        for (int i = 0; i < names.Length; i++)
            speakers[i] = new SpeakerEntry(Convert.ToString(names[i]) ?? string.Empty, Convert.ToInt32(ids[i]),
                dialects.Length == 0 ? string.Empty : Convert.ToString(dialects[i]) ?? string.Empty);
        return speakers;
    }

    /// <summary>
    /// Builds the full real prompt embedding matrix [T,1024] for the base case (no speaker, no
    /// voice-design instruct, no ICL reference audio) -- with real language selection: `language`
    /// null/"auto" uses the auto-language codec prefix (`[nothink,think_bos,think_eos]`);
    /// otherwise `[think,think_bos,languageId,think_eos]` per the real prompt-builder.h sequence,
    /// with `languageId` resolved from <paramref name="languageTable"/> (see
    /// <see cref="ReadLanguageTable"/>).
    /// </summary>
    public static (float[] Embedding, int NumRows) BuildBasePrompt(Weights w, GgufTokenizer tokenizer, string utteranceText,
        string? language = null, IReadOnlyDictionary<string, int>? languageTable = null, string? instruction = null,
        string? speakerName = null, IReadOnlyList<SpeakerEntry>? speakerTable = null)
    {
        string fullText = "<|im_start|>assistant\n" + utteranceText + "<|im_end|>\n<|im_start|>assistant\n";
        var ids = tokenizer.Encode(fullText);
        int n = ids.Count;
        int nText = n - 3 - 5;
        if (nText <= 0)
            throw new InvalidOperationException($"QwenTTS prompt: tokenized prompt too short (N={n}) for any utterance text.");

        var specials = w.Specials;
        List<int> codecLeft;
        if (string.IsNullOrEmpty(language) || string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase))
        {
            codecLeft = [specials.CodecNothinkId, specials.CodecThinkBosId, specials.CodecThinkEosId, specials.CodecPadId];
        }
        else
        {
            if (languageTable is null || !languageTable.TryGetValue(language, out int languageId))
                throw new ArgumentException($"QwenTTS prompt: unknown language '{language}' (not found in the real GGUF language table).", nameof(language));
            codecLeft = [specials.CodecThinkId, specials.CodecThinkBosId, languageId, specials.CodecThinkEosId, specials.CodecPadId];
        }

        int? speakerId = null;
        if (!string.IsNullOrWhiteSpace(speakerName))
        {
            SpeakerEntry? speaker = speakerTable?.FirstOrDefault(entry => string.Equals(entry.Name, speakerName, StringComparison.OrdinalIgnoreCase));
            if (speaker is null)
                throw new ArgumentException($"QwenTTS speaker '{speakerName}' is not present in this model's CustomVoice speaker table.", nameof(speakerName));
            speakerId = speaker.CodecId;

            // The reference applies a preset dialect only when language was auto or Chinese.
            if (!string.IsNullOrEmpty(speaker.Dialect) &&
                (string.IsNullOrEmpty(language) || string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase) ||
                 string.Equals(language, "chinese", StringComparison.OrdinalIgnoreCase)))
            {
                if (languageTable is null || !languageTable.TryGetValue(speaker.Dialect, out int dialectId))
                    throw new InvalidDataException($"QwenTTS speaker dialect '{speaker.Dialect}' is absent from the model language table.");
                codecLeft = [specials.CodecThinkId, specials.CodecThinkBosId, dialectId, specials.CodecThinkEosId, specials.CodecPadId];
            }
        }

        List<int> instructionIds = [];
        if (!string.IsNullOrWhiteSpace(instruction))
        {
            string wrappedInstruction = "<|im_start|>user\n" + instruction + "<|im_end|>\n";
            instructionIds.AddRange(tokenizer.Encode(wrappedInstruction));
        }

        PromptLayout layout = CreateLayout(ids, instructionIds, codecLeft, speakerId);
        codecLeft = layout.CodecLeft.ToList();
        int tCtx = layout.NumRows;
        var embed = new float[tCtx * w.HiddenDim];
        int row = 0;

        // VoiceDesign/CustomVoice instruction text is projected as standalone rows before role.
        // Both are a single text-only head, in the same order as the reference builder.
        var headEmb = ProjectTextIds(w, layout.HeadIds);
        Array.Copy(headEmb, 0, embed, 0, headEmb.Length);
        row += layout.HeadIds.Length;

        // Codec prefix: tts_pad x(n-1) + tts_bos, summed with codec_embd(codecLeft[i]).
        for (int i = 0; i < codecLeft.Count; i++)
        {
            int rowOff = (row + i) * w.HiddenDim;
            int specialId = i == codecLeft.Count - 1 ? specials.TtsBosId : specials.TtsPadId;
            var textSpecial = ProjectTextIds(w, [specialId]);
            Array.Copy(textSpecial, 0, embed, rowOff, w.HiddenDim);

            var codecVec = CodecEmbedRow(w, codecLeft[i]);
            for (int d = 0; d < w.HiddenDim; d++) embed[rowOff + d] += codecVec[d];
        }
        row += codecLeft.Count;

        // Trailing utterance text + codec_pad.
        var textIds = layout.TextIds;
        var textEmb = ProjectTextIds(w, textIds);
        var codecPadVec = CodecEmbedRow(w, specials.CodecPadId);
        for (int i = 0; i < nText; i++)
        {
            int rowOff = (row + i) * w.HiddenDim;
            Array.Copy(textEmb, i * w.HiddenDim, embed, rowOff, w.HiddenDim);
            for (int d = 0; d < w.HiddenDim; d++) embed[rowOff + d] += codecPadVec[d];
        }
        row += nText;

        // tts_eos + codec_pad
        {
            var e = ProjectTextIds(w, [specials.TtsEosId]);
            int rowOff = row * w.HiddenDim;
            Array.Copy(e, 0, embed, rowOff, w.HiddenDim);
            for (int d = 0; d < w.HiddenDim; d++) embed[rowOff + d] += codecPadVec[d];
            row++;
        }

        // tts_pad + codec_bos
        {
            var e = ProjectTextIds(w, [specials.TtsPadId]);
            int rowOff = row * w.HiddenDim;
            Array.Copy(e, 0, embed, rowOff, w.HiddenDim);
            var codecBosVec = CodecEmbedRow(w, specials.CodecBosId);
            for (int d = 0; d < w.HiddenDim; d++) embed[rowOff + d] += codecBosVec[d];
            row++;
        }

        if (row != tCtx)
            throw new InvalidOperationException($"QwenTTS prompt builder internal error: row={row} expected T_ctx={tCtx}");

        return (embed, tCtx);
    }

    private static float[] GetTensorF32(GgufModel model, string name)
    {
        var info = model.FindTensor(name) ?? throw new InvalidDataException($"QwenTTS talker GGUF missing required tensor '{name}'.");
        var bytes = model.GetTensorData(info);
        var dst = new float[info.ElementCount];
        Dequantize.ToFloat32(bytes, dst, info.DType, info.ElementCount);
        return dst;
    }
}
