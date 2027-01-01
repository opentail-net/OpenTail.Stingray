namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class ReferenceCacheTests
{
    [Fact]
    public void ReusesOnlyTheMostRecentUnchangedFile()
    {
        string directory = Directory.CreateTempSubdirectory().FullName;
        string first = Path.Combine(directory, "first.wav");
        string second = Path.Combine(directory, "second.wav");
        try
        {
            File.WriteAllText(first, "a");
            File.WriteAllText(second, "b");
            var cache = new ReferenceCache<(float[] Speaker, float[] Mel, int[] Tokens)>();
            int calls = 0;
            (float[] Speaker, float[] Mel, int[] Tokens) Extract(string _)
            {
                calls++;
                return ([calls], [calls], [calls]);
            }

            var initial = cache.Get(first, Extract);
            Assert.Same(initial.Speaker, cache.Get(first, Extract).Speaker);
            Assert.Equal(1, calls);

            File.AppendAllText(first, "changed");
            Assert.Equal(2f, cache.Get(first, Extract).Speaker[0]);
            DateTime modified = File.GetLastWriteTimeUtc(first);
            File.SetLastWriteTimeUtc(first, modified.AddMinutes(1));
            Assert.Equal(3f, cache.Get(first, Extract).Speaker[0]);
            Assert.Equal(4f, cache.Get(second, Extract).Speaker[0]);
            Assert.Equal(5f, cache.Get(first, Extract).Speaker[0]);
        }
        finally
        {
            File.Delete(first);
            File.Delete(second);
            Directory.Delete(directory);
        }
    }

    [Fact]
    public void FailedExtractionDoesNotReplaceCachedFeatures()
    {
        string directory = Directory.CreateTempSubdirectory().FullName;
        string first = Path.Combine(directory, "first.wav");
        string second = Path.Combine(directory, "second.wav");
        try
        {
            File.WriteAllText(first, "a");
            File.WriteAllText(second, "b");
            var cache = new ReferenceCache<(float[] Speaker, float[] Mel, int[] Tokens)>();
            var initial = cache.Get(first, _ => ([1], [2], [3]));
            Assert.Throws<InvalidOperationException>(() => cache.Get(second, _ => throw new InvalidOperationException()));
            var repeated = cache.Get(first, _ => throw new InvalidOperationException());
            Assert.Same(initial.Speaker, repeated.Speaker);
        }
        finally
        {
            File.Delete(first);
            File.Delete(second);
            Directory.Delete(directory);
        }
    }
}
