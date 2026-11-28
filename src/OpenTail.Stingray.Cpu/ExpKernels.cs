using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// Vector exp for span kernels. Eight lanes at a time through <see cref="SimdKernels.ExpApprox256"/> (relative error about
/// 1.5e-7 near zero, about 3e-6 at x = -50 to -70, under 1e-5 on [-87, 5]; <c>ExpKernelsTests</c>). The tail and machines
/// without AVX2+FMA use <see cref="MathF.Exp"/>. Used where the exp count is large
/// (attention softmax over a head's score row), because <c>TensorPrimitives.Exp</c> measured about 7 ns per element on the
/// ModernBERT attention rows. Not used by <see cref="RowKernels.SoftmaxInPlace"/>, whose ports are verified with the
/// TensorPrimitives arithmetic.
/// </summary>
public static class ExpKernels
{
    /// <summary><c>x[i] = exp(x[i])</c> in place.</summary>
    public static void ExpInPlace(Span<float> x)
    {
        int i = 0;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            ref float start = ref MemoryMarshal.GetReference(x);
            for (; i + 8 <= x.Length; i += 8)
                SimdKernels.ExpApprox256(Vector256.LoadUnsafe(ref start, (nuint)i)).StoreUnsafe(ref start, (nuint)i);
        }
        for (; i < x.Length; i++) x[i] = MathF.Exp(x[i]);
    }
}
