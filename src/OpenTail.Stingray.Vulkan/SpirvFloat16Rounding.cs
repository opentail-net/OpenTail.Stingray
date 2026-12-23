using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Vulkan;

/// <summary>
/// Makes a shader round its fp16 arithmetic to nearest and keep fp16 subnormals. Vulkan leaves both to the driver, and AMD's rounds
/// toward zero: every half-precision matrix product came out about 0.03% too small. GLSL has no way to ask for it, so the two execution
/// modes are added to the compiled module, as ggml's Vulkan backend does.
/// </summary>
internal static class SpirvFloat16Rounding
{
    private const uint OpEntryPoint = 15, OpExecutionMode = 16, OpCapability = 17;
    private const uint CapabilityFloat16 = 9, CapabilityDenormPreserve = 4464, CapabilityRoundingModeRTE = 4467;
    private const uint ModeDenormPreserve = 4459, ModeRoundingModeRTE = 4462;

    /// <summary>The module with the modes the device supports; the same array when it does no fp16 arithmetic. SPIR-V 1.4 and up
    /// (our target is Vulkan 1.3, so 1.6) has these capabilities without an extension.</summary>
    public static byte[] Apply(byte[] spirv, bool nearest, bool keepSubnormals)
    {
        if (!nearest && !keepSubnormals) return spirv;
        var words = MemoryMarshal.Cast<byte, uint>(spirv);
        int afterCapabilities = 5, afterEntryPoint = 0;
        uint entryPoint = 0;
        bool usesFloat16 = false;
        for (int at = 5; at < words.Length;)
        {
            uint op = words[at] & 0xFFFF;
            int length = (int)(words[at] >> 16);
            if (length == 0) return spirv;
            if (op == OpCapability)
            {
                usesFloat16 |= words[at + 1] == CapabilityFloat16;
                afterCapabilities = at + length;
            }
            else if (op == OpEntryPoint)
            {
                entryPoint = words[at + 2];
                afterEntryPoint = at + length;
            }
            else if (afterEntryPoint != 0) break;
            at += length;
        }
        if (!usesFloat16 || afterEntryPoint == 0) return spirv;

        var capabilities = new List<uint>();
        var modes = new List<uint>();
        void Add(uint capability, uint mode)
        {
            capabilities.AddRange([2u << 16 | OpCapability, capability]);
            modes.AddRange([4u << 16 | OpExecutionMode, entryPoint, mode, 16]);
        }
        if (nearest) Add(CapabilityRoundingModeRTE, ModeRoundingModeRTE);
        if (keepSubnormals) Add(CapabilityDenormPreserve, ModeDenormPreserve);

        uint[] result =
        [
            .. words[..afterCapabilities], .. capabilities, .. words[afterCapabilities..afterEntryPoint], .. modes, .. words[afterEntryPoint..],
        ];
        return MemoryMarshal.AsBytes(result.AsSpan()).ToArray();
    }
}
