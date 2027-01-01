namespace OpenTail.Stingray.Audio.Parakeet;

/// <summary>One segment for each word, with its time, from the pieces that a Parakeet decoder wrote.</summary>
internal static class ParakeetWords
{
    /// <param name="tokenizer">Knows which pieces start a word: those with the SentencePiece word marker.</param>
    /// <param name="pieces">Each piece with the encoder frame it was written at and how many frames it lasts.</param>
    /// <param name="numFrames">How many frames the sound has.</param>
    /// <param name="offset">Where the sound starts in the recording.</param>
    /// <param name="frameSeconds">The length of a frame.</param>
    public static List<SpeechSegment> Segments(ParakeetTokenizer tokenizer, IEnumerable<(int Token, int Frame, int Duration)> pieces, int numFrames, TimeSpan offset, float frameSeconds)
    {
        var segments = new List<SpeechSegment>();
        var word = new List<int>();
        int start = 0, end = 0;
        foreach (var (token, frame, duration) in pieces)
        {
            if (word.Count > 0 && tokenizer.GetToken(token).StartsWith('\u2581')) Close();
            if (word.Count == 0) start = frame;
            word.Add(token);
            end = frame + Math.Max(1, duration);
        }
        Close();
        return segments;

        void Close()
        {
            if (word.Count == 0) return;
            string text = tokenizer.Decode(word.ToArray());
            if (!string.IsNullOrWhiteSpace(text))
                segments.Add(new SpeechSegment
                {
                    Id = segments.Count,
                    Start = offset + TimeSpan.FromSeconds(start * frameSeconds),
                    End = offset + TimeSpan.FromSeconds(Math.Min(numFrames, end) * frameSeconds),
                    Text = text,
                    Tokens = [.. word],
                });
            word.Clear();
        }
    }
}
