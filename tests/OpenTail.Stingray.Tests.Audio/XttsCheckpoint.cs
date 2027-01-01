using OpenTail.Stingray.Audio.Xtts;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>The XTTS-v2 checkpoint for the tests: the folder `xtts-v2` among the model folders, with the maker's `.pth` files or those converted to safetensors.</summary>
internal static class XttsCheckpoint
{
    public const string Missing = "XTTS-v2 checkpoint (model.pth or model.safetensors in a folder xtts-v2) not found";

    public static string? Folder { get; } = new[] { "model.safetensors", "model.pth", "tts/model.pth" }
        .Select(name => Path.GetDirectoryName(AudioTestPaths.FindRepoPathOrModel(name.Contains('/') ? "models/tts/xtts-v2/model.pth" : "models/xtts-v2/" + name)))
        .FirstOrDefault(folder => folder is not null);

    public static IWeightLoader Open() => XttsPipeline.OpenModel(Folder!);

    public static float[] MelStats() => XttsPipeline.ReadMelStats(Folder!);
}
