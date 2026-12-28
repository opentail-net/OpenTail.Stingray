using System.Runtime.Intrinsics.X86;

namespace OpenTail.Stingray.Audio.Phonon;

/// <summary>Checks the x86-64-v3 baseline used to build the bundled native runtime.</summary>
internal static class PhononCpuSupport
{
    // CPUID.1:ECX: SSE3, SSSE3, FMA, CX16, SSE4.1/4.2, MOVBE, POPCNT,
    // XSAVE, OSXSAVE, AVX and F16C.
    internal const int Leaf1Mask = (1 << 0) | (1 << 9) | (1 << 12) | (1 << 13)
        | (1 << 19) | (1 << 20) | (1 << 22) | (1 << 23) | (1 << 26)
        | (1 << 27) | (1 << 28) | (1 << 29);
    // CPUID.7.0:EBX: BMI1, AVX2, BMI2.
    internal const int Leaf7Mask = (1 << 3) | (1 << 5) | (1 << 8);
    // CPUID.80000001:ECX: LAHF/SAHF in long mode and LZCNT.
    internal const int ExtendedMask = (1 << 0) | (1 << 5);

    internal static bool IsSupported
    {
        get
        {
            if (!Environment.Is64BitProcess || !X86Base.IsSupported || !Avx.IsSupported
                || !Avx2.IsSupported || !Fma.IsSupported)
                return false;
            var (maxBasic, _, _, _) = X86Base.CpuId(0, 0);
            var (maxExtended, _, _, _) = X86Base.CpuId(unchecked((int)0x80000000), 0);
            if (maxBasic < 7 || (uint)maxExtended < 0x80000001u) return false;
            var (_, _, leaf1, _) = X86Base.CpuId(1, 0);
            var (_, leaf7, _, _) = X86Base.CpuId(7, 0);
            var (_, _, extended, _) = X86Base.CpuId(unchecked((int)0x80000001), 0);
            return HasRequiredFeatures(leaf1, leaf7, extended);
        }
    }

    internal static bool HasRequiredFeatures(int leaf1, int leaf7, int extended) =>
        (leaf1 & Leaf1Mask) == Leaf1Mask && (leaf7 & Leaf7Mask) == Leaf7Mask
        && (extended & ExtendedMask) == ExtendedMask;
}
