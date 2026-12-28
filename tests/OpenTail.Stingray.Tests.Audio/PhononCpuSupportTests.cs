using OpenTail.Stingray.Audio.Phonon;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class PhononCpuSupportTests
{
    [Fact]
    public void CompleteBaselineIsAccepted()
    {
        Assert.True(PhononCpuSupport.HasRequiredFeatures(
            PhononCpuSupport.Leaf1Mask, PhononCpuSupport.Leaf7Mask, PhononCpuSupport.ExtendedMask));
    }

    [Fact]
    public void EveryRequiredFeatureIsChecked()
    {
        for (int bit = 0; bit < 32; bit++)
        {
            int mask = 1 << bit;
            if ((PhononCpuSupport.Leaf1Mask & mask) != 0)
                Assert.False(PhononCpuSupport.HasRequiredFeatures(PhononCpuSupport.Leaf1Mask & ~mask, PhononCpuSupport.Leaf7Mask, PhononCpuSupport.ExtendedMask));
            if ((PhononCpuSupport.Leaf7Mask & mask) != 0)
                Assert.False(PhononCpuSupport.HasRequiredFeatures(PhononCpuSupport.Leaf1Mask, PhononCpuSupport.Leaf7Mask & ~mask, PhononCpuSupport.ExtendedMask));
            if ((PhononCpuSupport.ExtendedMask & mask) != 0)
                Assert.False(PhononCpuSupport.HasRequiredFeatures(PhononCpuSupport.Leaf1Mask, PhononCpuSupport.Leaf7Mask, PhononCpuSupport.ExtendedMask & ~mask));
        }
    }
}
