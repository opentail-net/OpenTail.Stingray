using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Engine;

public sealed partial class InferenceEngine
{
    internal string? Lfm3SpeechProjectorPath { get; set; }
    internal ITokenizer SpeechTokenizer => _tokenizer;
}
