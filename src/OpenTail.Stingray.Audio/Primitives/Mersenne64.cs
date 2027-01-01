namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>The random numbers of C++'s <c>std::mt19937_64</c>, for a model whose reference program draws from it.</summary>
internal sealed class Mersenne64
{
    private const int Size = 312, Middle = 156;
    private readonly ulong[] _state = new ulong[Size];
    private int _next = Size;

    internal Mersenne64(ulong seed)
    {
        _state[0] = seed;
        for (int i = 1; i < Size; i++) _state[i] = 6364136223846793005UL * (_state[i - 1] ^ (_state[i - 1] >> 62)) + (ulong)i;
    }

    internal ulong Next()
    {
        if (_next == Size)
        {
            for (int i = 0; i < Size; i++)
            {
                ulong both = (_state[i] & 0xFFFFFFFF80000000UL) | (_state[(i + 1) % Size] & 0x7FFFFFFFUL);
                _state[i] = _state[(i + Middle) % Size] ^ (both >> 1) ^ ((both & 1) == 0 ? 0UL : 0xB5026F5AA96619E9UL);
            }
            _next = 0;
        }
        ulong x = _state[_next++];
        x ^= (x >> 29) & 0x5555555555555555UL;
        x ^= (x << 17) & 0x71D67FFFEDA60000UL;
        x ^= (x << 37) & 0xFFF7EEE000000000UL;
        return x ^ (x >> 43);
    }
}
