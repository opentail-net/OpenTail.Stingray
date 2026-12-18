namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>Plan 1.1-1.2 and 1.5: the built-in image tool's schema, its argument checks, and the per-request picture collector.</summary>
public sealed class BuiltInImageSourceTests
{
    // No image model is configured, so a call that gets past the argument checks reaches a generator that cannot run.
    private static BuiltInImageSource Source() => new(new ServerImageGenerator(modelPath: null));

    [Fact]
    public async Task The_tool_is_offered_under_the_builtin_source_with_a_required_prompt()
    {
        var tools = await Source().ListAsync(CancellationToken.None);
        var tool = Assert.Single(tools);
        Assert.Equal("generate_image", tool.Name);
        Assert.Equal("builtin", BuiltInImageSource.SourceName);
        Assert.Equal("prompt", tool.InputSchema.GetProperty("required")[0].GetString());
    }

    [Fact]
    public async Task A_call_without_a_prompt_is_an_error_result_and_draws_nothing()
    {
        using var scope = ImageAttachments.Begin();
        var text = await Source().CallAsync("generate_image", Json("{}"), CancellationToken.None);
        Assert.Equal("Error: prompt is required.", text);
        Assert.Empty(ImageAttachments.Current!);
    }

    [Fact]
    public async Task An_unknown_tool_is_an_error_result()
    {
        var text = await Source().CallAsync("paint_wall", Json("{\"prompt\":\"x\"}"), CancellationToken.None);
        Assert.StartsWith("Error: unknown tool", text);
    }

    [Theory]
    [InlineData("512 by 512")]
    [InlineData("100x100")]
    [InlineData("2048x512")]
    [InlineData("513x512")]
    [InlineData("512")]
    public void A_size_that_is_not_WIDTHxHEIGHT_on_multiples_of_8_in_range_is_refused(string size)
    {
        var args = Json($"{{\"prompt\":\"x\",\"size\":\"{size}\"}}");
        Assert.False(BuiltInImageSource.TryParseSize(args, out _, out _, out string? error));
        Assert.Contains("WIDTHxHEIGHT", error);
    }

    [Fact]
    public void A_missing_size_is_512_by_512_and_a_valid_size_is_read()
    {
        Assert.True(BuiltInImageSource.TryParseSize(Json("{\"prompt\":\"x\"}"), out int w0, out int h0, out _));
        Assert.Equal((512, 512), (w0, h0));
        Assert.True(BuiltInImageSource.TryParseSize(Json("{\"size\":\"768x384\"}"), out int w, out int h, out _));
        Assert.Equal((768, 384), (w, h));
    }

    [Fact]
    public async Task With_no_image_model_a_valid_call_throws_so_the_loop_reports_it_as_the_tool_error()
    {
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            Source().CallAsync("generate_image", Json("{\"prompt\":\"a red bicycle\"}"), CancellationToken.None));
    }

    [Fact]
    public void Pictures_are_collected_only_inside_a_scope_and_the_previous_scope_is_restored()
    {
        Assert.Null(ImageAttachments.Current);
        using (ImageAttachments.Begin())
        {
            ImageAttachments.Current!.Add([1, 2, 3]);
            using (ImageAttachments.Begin())
                Assert.Empty(ImageAttachments.Current!);
            Assert.Single(ImageAttachments.Current!);
        }
        Assert.Null(ImageAttachments.Current);
    }

    private static JsonElement Json(string text) => JsonDocument.Parse(text).RootElement.Clone();
}
