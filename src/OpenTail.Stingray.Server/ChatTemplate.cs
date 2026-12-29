using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Server;

/// <summary>
/// Static helpers for chat-template handling that don't need DI: regex-based scrubbing of
/// historical <c>&lt;think&gt;...&lt;/think&gt;</c> blocks. Rendering of new prompts lives on
/// the DI-resolved <see cref="ChatTemplateRenderer"/>.
/// </summary>
public static partial class ChatTemplate
{
    // NonBacktracking keeps the regex AOT-safe and immune to pathological input.
    // Greedy match (first `<think>` to last `</think>`) is correct for reasoning
    // models, which produce exactly one block per turn at the start of the answer;
    // it also collapses pathological nested/duplicated tags without orphan leakage.
    [GeneratedRegex(@"<think>[\s\S]*</think>", RegexOptions.NonBacktracking)]
    private static partial Regex ThinkBlockRegex();

    [GeneratedRegex(@"<think>[\s\S]*$", RegexOptions.NonBacktracking)]
    private static partial Regex UnclosedThinkRegex();

    [GeneratedRegex(@"</think>", RegexOptions.NonBacktracking)]
    private static partial Regex OrphanCloseRegex();

    /// <summary>
    /// Removes <c>&lt;think&gt;...&lt;/think&gt;</c> blocks from a prior assistant turn.
    /// Reasoning-model chat templates (Qwen3, DeepSeek-R1, ...) are trained assuming
    /// historical assistant turns contain no reasoning, so leaving them in bloats the
    /// context window and degrades quality.
    /// </summary>
    public static string ScrubAssistantThinking(string content)
    {
        if (string.IsNullOrEmpty(content)
            || (content.IndexOf("<think>", StringComparison.Ordinal) < 0
                && content.IndexOf("</think>", StringComparison.Ordinal) < 0))
            return content;

        // Greedy match handles nested/duplicated blocks in one pass.
        string result = ThinkBlockRegex().Replace(content, string.Empty);
        // Unclosed <think> with no matching </think>: drop the tag and everything after.
        result = UnclosedThinkRegex().Replace(result, string.Empty);
        // Orphan </think> with no preceding <think>: drop the stray tag.
        result = OrphanCloseRegex().Replace(result, string.Empty);
        return result;
    }

    /// <summary>
    /// Re-wraps a prior assistant turn's reasoning as a leading <c>&lt;think&gt;...&lt;/think&gt;</c>
    /// block — the mirror image of <see cref="ScrubAssistantThinking"/> — used when the request opts
    /// into <c>preserve_thinking</c>. Endpoints carry reasoning out-of-band from the model's answer
    /// text (OpenAI's <c>reasoning_content</c> field, Anthropic's <c>thinking</c> content block), so
    /// it has to be re-inlined here before the chat template sees a single content string. No-op when
    /// there's no reasoning to inject, or <paramref name="content"/> already has its own
    /// <c>&lt;think&gt;</c> tag (a client echoing the model's literal output rather than the separate
    /// reasoning channel — nothing to add).
    /// </summary>
    public static string InjectThinking(string content, string? reasoning)
    {
        if (string.IsNullOrEmpty(reasoning) || content.Contains("<think>", StringComparison.Ordinal))
            return content;
        return $"<think>\n{reasoning}\n</think>\n\n{content}";
    }
}

/// <summary>
/// Renders chat messages into a single prompt string for the loaded model. Registered as a
/// DI singleton; the <see cref="ServiceCollectionExtensions.AddOpenTailStingray"/> wiring
/// reconfigures the renderer with the model's GGUF Jinja template once the engine has
/// finished loading. Tests that fake out <see cref="Engine.IInferenceEngine"/> keep the
/// constructor defaults (no Jinja template) and fall through to the hardcoded
/// architecture-based fallbacks below — sufficient for every supported chat format.
/// </summary>
public sealed class ChatTemplateRenderer
{
    private JinjaChatTemplate? _template;
    private string _architecture;
    private IToolCallAdapter _toolCallAdapter;

    /// <summary>Architecture string used to pick a fallback template when no Jinja is loaded.</summary>
    public string Architecture => _architecture;

    /// <summary>
    /// True when the loaded model's family should run with reasoning <em>off</em> unless a
    /// request explicitly opts in. Gemma 4 is not trained for the engine's <c>&lt;|channel&gt;</c>
    /// thought split the way Qwen3 is — enabling it makes the model ramble in the thought channel
    /// (and go badly out-of-distribution on multimodal input, producing garbage). Mirrors the
    /// CLI's <c>modelDefaultsThinkingOff = s_arch == "gemma4"</c> gate so the server and CLI agree.
    /// </summary>
    public bool ModelDefaultsThinkingOff => ArchitectureRegistry.ThinkingDefaultOff(_architecture);

    /// <summary>True when this model's thinking is limited by default so that an answer still fits (Qwen4).</summary>
    internal bool ThinkingLeavesAnswerRoom => ArchitectureRegistry.ThinkingLeavesAnswerRoom(_architecture);

    /// <summary>Compiled Jinja template, if the loaded model shipped one.</summary>
    public JinjaChatTemplate? JinjaTemplate => _template;

    /// <summary>
    /// Tool-call translation layer matched to the loaded model's architecture. Resolved
    /// once at <see cref="Configure"/> time from <see cref="ToolCallAdapterRegistry"/>;
    /// endpoint code reads this without having to look up by string each request.
    /// </summary>
    public IToolCallAdapter ToolCallAdapter => _toolCallAdapter;

    /// <summary>
    /// Token IDs that mark the end of the loaded model's tool-call section (Gemma 4:
    /// <c>&lt;|tool_response&gt;</c>), resolved at <see cref="Configure"/> time from the adapter's
    /// <see cref="IToolCallAdapter.ToolBoundaryStopMarkers"/> against the model vocab. The chat
    /// endpoints union these into the stop set on tool-active requests so generation halts when the
    /// tool calls finish instead of running on (issue #304). Empty for families that need none.
    /// </summary>
    public IReadOnlyList<int> ToolBoundaryStopTokenIds { get; private set; } = [];

    /// <summary>
    /// Vocabulary view for grammar-constrained tool-call decoding (issue #374), set at
    /// <see cref="Configure"/> time. Null until the model is loaded, or when a custom engine factory
    /// supplied no vocabulary — <see cref="BuildToolArgumentConstraint"/> then returns null.
    /// </summary>
    private GrammarVocabulary? _grammarVocabulary;

    /// <summary>
    /// Public view of <see cref="_grammarVocabulary"/> (issue #423), so a host's
    /// <see cref="OpenTailStingrayServerOptions.OutputConstraintFactory"/> can build a
    /// vocabulary-aware whole-turn constraint the same way <see cref="BuildToolArgumentConstraint"/>
    /// builds tool-argument constraints. Null until the model is loaded, or when a custom engine
    /// factory supplied no vocabulary.
    /// </summary>
    public GrammarVocabulary? Grammar => _grammarVocabulary;

    /// <param name="architecture">Default architecture (used both for fallback and exposed via <see cref="Architecture"/>).</param>
    /// <param name="template">Optional compiled Jinja template; null means "use the hardcoded fallback".</param>
    public ChatTemplateRenderer(string architecture = "qwen2", JinjaChatTemplate? template = null)
    {
        _architecture = architecture;
        _template = template;
        _toolCallAdapter = ToolCallAdapterRegistry.Get(architecture);
        ReadsReasoningContent = template != null && ProbeReadsReasoningContent(template);
        RequiresObjectArguments = template != null && ProbeRequiresObjectArguments(template);
        _supportedEfforts = template != null ? ProbeReasoningEfforts(template) : null;
    }

    /// <summary>
    /// Builds an argument-grammar constraint (issue #374) for the active tools using the loaded
    /// model's adapter + vocabulary, or null when the family has no constraint support, no
    /// vocabulary is available, or no supplied tool is constrainable. Endpoints attach the result to
    /// <see cref="Engine.SamplingParams.Constraint"/> on a tool-active request when tool-grammar is
    /// enabled.
    /// </summary>
    public ITokenConstraint? BuildToolArgumentConstraint(IReadOnlyList<ToolSchema> tools)
    {
        if (_grammarVocabulary is null || tools.Count == 0) return null;
        return _toolCallAdapter.BuildArgumentConstraint(tools, _grammarVocabulary);
    }

    /// <summary>
    /// Builds the constraint that forces generation to begin a tool call, for OpenAI
    /// <c>tool_choice:"required"</c>. Null means the request cannot be honoured — no vocabulary
    /// loaded, or the family's open marker is not a single token — and the caller must reject the
    /// request rather than generate unforced, since the client asked for a guaranteed call.
    /// </summary>
    public ITokenConstraint? BuildForcedToolCallConstraint()
    {
        if (_grammarVocabulary is null) return null;
        return _toolCallAdapter.BuildForcedCallConstraint(_grammarVocabulary);
    }

    /// <summary>
    /// The forced-call constraint for one request. When <paramref name="prompt"/> leaves the model
    /// inside a reasoning block, the marker is forced only after the reasoning closes, so the call is
    /// part of the answer. When <paramref name="toolName"/> is given, the text after the marker must
    /// name that tool (see <see cref="IToolCallAdapter.NamedCallContinuations"/>). Null under the same
    /// conditions as <see cref="BuildForcedToolCallConstraint()"/>.
    /// </summary>
    public ITokenConstraint? BuildForcedToolCallConstraint(string prompt, string? toolName)
    {
        if (BuildForcedToolCallConstraint() is not ForcedToolCallConstraint forced || _grammarVocabulary is not { } vocab)
            return null;
        int gate = ReasoningCloseTokenIfOpen(prompt, vocab);
        var continuations = toolName is null ? null : _toolCallAdapter.NamedCallContinuations(toolName);
        if (gate < 0 && continuations is not { Count: > 0 }) return forced;
        return new ForcedToolCallConstraint(vocab, forced.OpenMarkerId, gate, continuations);
    }

    // Reasoning delimiters whose open half a generation prompt may leave unclosed.
    private static readonly (string Open, string Close)[] s_reasoningPairs = [("<think>", "</think>"), ("<|channel>", "<channel|>")];

    /// <summary>
    /// The close token's id when the prompt ends by opening a reasoning block (only whitespace after the open
    /// tag, as a thinking generation prompt does); otherwise -1. A tag elsewhere, such as in user text, does not count.
    /// </summary>
    /// <summary>Gate a schema on a prompt-primed reasoning block, or return null if the template cannot prime one.</summary>
    public ITokenConstraint? AfterReasoning(string prompt, ITokenConstraint output)
    {
        if (_grammarVocabulary is not { } vocab) return null;
        int close = ReasoningCloseTokenIfOpen(prompt, vocab);
        return close < 0 ? null : new AfterReasoningConstraint(output, close);
    }

    private static int ReasoningCloseTokenIfOpen(string prompt, GrammarVocabulary vocab)
    {
        var tail = prompt.AsSpan().TrimEnd();
        foreach (var (open, close) in s_reasoningPairs)
        {
            if (tail.EndsWith(open, StringComparison.Ordinal) && vocab.TryGetSpecialToken(close, out int id))
                return id;
        }
        return -1;
    }

    /// <summary>
    /// Builds the constraint that stops generation from starting a tool call, for OpenAI
    /// <c>tool_choice:"none"</c>: it bans the same single-token open marker that
    /// <see cref="BuildForcedToolCallConstraint"/> forces. Null when the family has no such token.
    /// </summary>
    public ITokenConstraint? BuildNoToolCallConstraint() =>
        BuildForcedToolCallConstraint() is ForcedToolCallConstraint forced && _grammarVocabulary is { } vocab
            ? new BannedTokenConstraint(vocab, forced.OpenMarkerId)
            : null;

    /// <summary>
    /// Reconfigures the renderer with model-specific metadata. Called by the built-in
    /// engine loader once the GGUF file has been opened. Safe to call once; subsequent
    /// calls overwrite previous values (used by hot-reload scenarios).
    /// <paramref name="toolBoundaryStopTokenIds"/> are the vocab-resolved tool-boundary stops
    /// (see <see cref="ToolBoundaryStopTokenIds"/>); null leaves the set empty.
    /// </summary>
    public void Configure(string architecture, JinjaChatTemplate? template,
        IReadOnlyList<int>? toolBoundaryStopTokenIds = null,
        GrammarVocabulary? grammarVocabulary = null)
    {
        _architecture = architecture;
        _template = template;
        _toolCallAdapter = ToolCallAdapterRegistry.Get(architecture);
        ToolBoundaryStopTokenIds = toolBoundaryStopTokenIds ?? [];
        _grammarVocabulary = grammarVocabulary;
        ReadsReasoningContent = template != null && ProbeReadsReasoningContent(template);
        RequiresObjectArguments = template != null && ProbeRequiresObjectArguments(template);
        _supportedEfforts = template != null ? ProbeReasoningEfforts(template) : null;
    }

    /// <summary>
    /// True when the loaded template renders a prior assistant turn's <c>reasoning_content</c> field itself (Qwen4).
    /// The endpoints then pass the client's reasoning as that field instead of pasting a <c>&lt;think&gt;</c> block into
    /// the content, which such a template would wrap in a second think block. Found by a probe render at
    /// <see cref="Configure"/>, as llama.cpp's template capabilities are.
    /// </summary>
    public bool ReadsReasoningContent { get; private set; }

    /// <summary>
    /// True when the loaded template needs tool-call <c>arguments</c> as an object: it renders an object's values but
    /// not a JSON string's (the Qwen4 template raises on a string). OpenAI clients send arguments as a JSON string, so
    /// the endpoints parse it first, as llama.cpp does for templates with this capability.
    /// </summary>
    public bool RequiresObjectArguments { get; private set; }

    private const string ProbeMarker = "zq_probe_marker_7";

    // ── reasoning_effort values the template accepts ──
    // Qwen4's template accepts only xhigh, high, low and off and raises on anything else, so OpenAI-style clients that send
    // "medium" (OpenAI's default), "minimal" or "none" failed every request with a template error. The accepted set is
    // probed once by rendering a one-message conversation with each value; unsupported values map to the nearest one.
    private static readonly string[] EffortProbes = ["xhigh", "high", "medium", "low", "minimal", "none", "off"];
    private HashSet<string>? _supportedEfforts;

    private static HashSet<string>? ProbeReasoningEfforts(JinjaChatTemplate template)
    {
        var accepted = new HashSet<string>(StringComparer.Ordinal);
        foreach (string effort in EffortProbes)
        {
            try
            {
                template.Render(new Dictionary<string, object?>
                {
                    ["messages"] = new List<object?> { new Dictionary<string, object?> { ["role"] = "user", ["content"] = "hi" } },
                    ["add_generation_prompt"] = true,
                    ["tools"] = null,
                    ["reasoning_effort"] = effort,
                    ["enable_thinking"] = effort is not ("off" or "none"),
                });
                accepted.Add(effort);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException) { }
        }
        // A template that accepts every value (or none: it fails for another reason) has no restricted set to map onto.
        return accepted.Count is 0 || accepted.Count == EffortProbes.Length ? null : accepted;
    }

    /// <summary>
    /// <paramref name="effort"/> if the template accepts it, otherwise the nearest value it does accept (none and minimal
    /// to off, medium to high, and so on); unchanged when the template does not restrict the value.
    /// </summary>
    public string NormalizeReasoningEffort(string effort)
    {
        if (_supportedEfforts is not { } ok || ok.Contains(effort)) return effort;
        string[] order = effort switch
        {
            "none" or "minimal" or "off" => ["off", "none", "minimal", "low"],
            "low" => ["low", "minimal", "medium", "high"],
            "medium" => ["high", "medium", "low"],
            "high" => ["high", "xhigh", "medium"],
            "xhigh" => ["xhigh", "high"],
            _ => [],
        };
        foreach (string candidate in order)
            if (ok.Contains(candidate)) return candidate;
        return effort;
    }

    private static bool ProbeReadsReasoningContent(JinjaChatTemplate template)
    {
        var messages = new List<object?>
        {
            new Dictionary<string, object?> { ["role"] = "user", ["content"] = "hi" },
            new Dictionary<string, object?> { ["role"] = "assistant", ["content"] = "hello", ["reasoning_content"] = ProbeMarker },
            new Dictionary<string, object?> { ["role"] = "user", ["content"] = "bye" },
        };
        return TryProbe(template, messages) is { } text && text.Contains(ProbeMarker, StringComparison.Ordinal);
    }

    private static bool ProbeRequiresObjectArguments(JinjaChatTemplate template)
    {
        List<object?> Conversation(object? arguments) =>
        [
            new Dictionary<string, object?> { ["role"] = "user", ["content"] = "hi" },
            new Dictionary<string, object?>
            {
                ["role"] = "assistant", ["content"] = "",
                ["tool_calls"] = new List<object?>
                {
                    new Dictionary<string, object?>
                    {
                        ["id"] = "call_1", ["type"] = "function",
                        ["function"] = new Dictionary<string, object?> { ["name"] = "probe_fn", ["arguments"] = arguments },
                    },
                },
            },
            new Dictionary<string, object?> { ["role"] = "tool", ["tool_call_id"] = "call_1", ["content"] = "ok" },
        ];
        bool objectWorks = TryProbe(template, Conversation(new Dictionary<string, object?> { ["probe_arg"] = ProbeMarker })) is { } a
            && a.Contains(ProbeMarker, StringComparison.Ordinal);
        bool stringWorks = TryProbe(template, Conversation($"{{\"probe_arg\": \"{ProbeMarker}\"}}")) is { } b
            && b.Contains(ProbeMarker, StringComparison.Ordinal);
        return objectWorks && !stringWorks;
    }

    private static string? TryProbe(JinjaChatTemplate template, List<object?> messages)
    {
        try
        {
            return template.Render(new Dictionary<string, object?>
            {
                ["messages"] = messages,
                ["add_generation_prompt"] = false,
                ["tools"] = null,
            });
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            return null; // the template rejected this shape (raise_exception); that is the probe's answer
        }
    }

    /// <summary>Copies the request's extra template variables (chat_template_kwargs, reasoning_effort) into a context.</summary>
    private static void AddTemplateVars(Dictionary<string, object?> context, IReadOnlyDictionary<string, object?>? templateVars)
    {
        if (templateVars is null) return;
        foreach (var (k, v) in templateVars)
            if (k is not ("messages" or "tools" or "add_generation_prompt"))
                context[k] = v;
    }

    /// <param name="messages">Messages in order (system, user, assistant, ...).</param>
    /// <param name="enableThinking">
    /// When false, sets <c>enable_thinking=false</c> in the Jinja context so reasoning-capable
    /// templates (Qwen3, SmolLM3, ...) skip emitting a <c>&lt;think&gt;</c> block. Ignored by the
    /// hardcoded fallback paths since those archs have no thinking mode.
    /// </param>
    /// <param name="addGenerationPrompt">
    /// When false, omits the trailing assistant-generation prefix (e.g. Qwen3.x
    /// <c>&lt;|im_start|&gt;assistant\n&lt;think&gt;\n\n&lt;/think&gt;\n\n</c>). Used by the
    /// chat-completion endpoints to render a history-only view of the same messages as
    /// they would appear in a future turn's chat history — issue #102: the canonical
    /// rendering is what the engine snapshots so the next turn can reuse KV state.
    /// </param>
    public string Format(
        IReadOnlyList<(string role, string content)> messages,
        bool enableThinking = true,
        bool addGenerationPrompt = true,
        IReadOnlyDictionary<string, object?>? templateVars = null)
    {
        // Granite models: IBM's embedded GGUF Jinja template unconditionally injects a default
        // system prompt even when none was requested, and indents user content by 8 spaces in
        // render_content(x), causing vision decoders to predict <|end_of_text|> at token 0.
        // Match llama.cpp's canonical LLM_CHAT_TEMPLATE_GRANITE_4_0.
        if (ArchitectureRegistry.FallbackChat(_architecture) == FallbackChatFormat.Granite)
            return RenderGranite(messages, addGenerationPrompt);

        if (_template != null)
        {
            var msgList = messages
                .Select(m => (Dictionary<string, object?>)new Dictionary<string, object?>
                {
                    ["role"]    = (object?)m.role,
                    ["content"] = (object?)m.content,
                })
                .Cast<object?>()
                .ToList();

            var context = new Dictionary<string, object?>
            {
                ["messages"]              = msgList,
                ["add_generation_prompt"] = (object?)addGenerationPrompt,
                ["tools"]                 = null,
                ["enable_thinking"]       = (object?)enableThinking,
            };
            AddTemplateVars(context, templateVars);
            return _template.Render(context);
        }

        return RenderFallback(messages, _architecture, addGenerationPrompt);
    }

    /// <summary>
    /// Formats a list of pre-built message dictionaries into a prompt string.
    /// Used for tool-calling paths where messages may include <c>tool_calls</c> entries
    /// or role="tool" messages. Passes <paramref name="tools"/> to the Jinja context so
    /// the model's chat template can inject the tool schema into the system prompt.
    /// Falls back to extracting plain text when no Jinja template is available.
    /// </summary>
    public string Format(
        IReadOnlyList<Dictionary<string, object?>> messages,
        bool enableThinking = true,
        object? tools = null,
        bool addGenerationPrompt = true,
        IReadOnlyDictionary<string, object?>? templateVars = null)
    {
        // Tool schemas, tool_calls and role="tool" messages need the model's own template, so
        // only plain chat bypasses it.
        bool plainChat = tools is null
            && !messages.Any(m => m.ContainsKey("tool_calls")
                || (m.TryGetValue("role", out var rl) && rl as string is "tool"));
        if (ArchitectureRegistry.FallbackChat(_architecture) == FallbackChatFormat.Granite && (plainChat || _template is null))
        {
            var simpleGranite = messages
                .Select(m => (
                    role:    m.TryGetValue("role",    out var r) ? (r as string ?? "") : "",
                    content: m.TryGetValue("content", out var c) ? (c as string ?? "") : ""
                ))
                .ToList();
            return RenderGranite(simpleGranite, addGenerationPrompt);
        }

        if (_template != null)
        {
            var msgList = messages.Cast<object?>().ToList();
            var context = new Dictionary<string, object?>
            {
                ["messages"]              = msgList,
                ["add_generation_prompt"] = (object?)addGenerationPrompt,
                ["tools"]                 = tools,
                ["enable_thinking"]       = (object?)enableThinking,
            };
            AddTemplateVars(context, templateVars);
            return _template.Render(context);
        }

        var simple = messages
            .Select(m => (
                role:    m.TryGetValue("role",    out var r) ? (r as string ?? "") : "",
                content: m.TryGetValue("content", out var c) ? (c as string ?? "") : ""
            ))
            .ToList();
        return RenderFallback(simple, _architecture, addGenerationPrompt);
    }

    private static string RenderGranite(
        IReadOnlyList<(string role, string content)> messages,
        bool addGenerationPrompt = true)
    {
        var sb = new StringBuilder();
        foreach (var (role, content) in messages)
            sb.Append($"<|start_of_role|>{role}<|end_of_role|>{content}<|end_of_text|>\n");
        if (addGenerationPrompt)
            sb.Append("<|start_of_role|>assistant<|end_of_role|>");
        return sb.ToString();
    }

    private static string RenderFallback(
        IReadOnlyList<(string role, string content)> messages,
        string arch,
        bool addGenerationPrompt = true)
    {
        var sb = new StringBuilder();

        var chatFormat = ArchitectureRegistry.FallbackChat(arch);
        if (chatFormat == FallbackChatFormat.Llama4)
        {
            sb.Append("<|begin_of_text|>");
            foreach (var (role, content) in messages)
                sb.Append($"<|header_start|>{role}<|header_end|>\n\n{content}<|eot_id|>");
            if (addGenerationPrompt)
                sb.Append("<|header_start|>assistant<|header_end|>\n\n");
        }
        else if (chatFormat == FallbackChatFormat.Llama3)
        {
            sb.Append("<|begin_of_text|>");
            foreach (var (role, content) in messages)
                sb.Append($"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>");
            if (addGenerationPrompt)
                sb.Append("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        else if (chatFormat == FallbackChatFormat.Granite)
        {
            return RenderGranite(messages, addGenerationPrompt);
        }
        else
        {
            // ChatML: Qwen, SmolLM2, default
            foreach (var (role, content) in messages)
                sb.Append($"<|im_start|>{role}\n{content}<|im_end|>\n");
            if (addGenerationPrompt)
                sb.Append("<|im_start|>assistant\n");
        }

        return sb.ToString();
    }
}
