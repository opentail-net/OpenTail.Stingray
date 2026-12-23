namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// What a model works out once per prompt, such as the uploaded text states, found by the array it was made from. Only the last few prompts are kept,
/// so a server that draws for weeks does not grow: a picture uses two, with and without the prompt.
/// </summary>
/// <param name="release">Frees a value that is dropped.</param>
internal sealed class PromptCache<T>(Action<T>? release = null)
{
    internal const int Capacity = 4;
    private readonly List<(float[] Key, T Value)> _entries = [];

    public T GetOrAdd(float[] key, Func<T> make)
    {
        lock (_entries)
        {
            foreach (var (known, value) in _entries)
                if (ReferenceEquals(known, key)) return value;
            if (_entries.Count == Capacity)
            {
                release?.Invoke(_entries[0].Value);
                _entries.RemoveAt(0);
            }
            var made = make();
            _entries.Add((key, made));
            return made;
        }
    }

    public void Clear()
    {
        lock (_entries)
        {
            if (release is not null)
                foreach (var (_, value) in _entries) release(value);
            _entries.Clear();
        }
    }
}
