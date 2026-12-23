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
        Assert.Equal(["generate_image", "edit_image"], tools.Select(t => t.Name).ToArray());
        Assert.Equal("builtin", BuiltInImageSource.SourceName);
        Assert.Equal("prompt", tools[0].InputSchema.GetProperty("required")[0].GetString());
        Assert.Equal("prompt", tools[1].InputSchema.GetProperty("required")[0].GetString());
    }

    [Fact]
    public async Task Editing_with_no_attached_picture_is_an_error_result_and_draws_nothing()
    {
        using var scope = ImageAttachments.Begin([]);
        var text = await Source().CallAsync("edit_image", Json("{\"prompt\":\"make it night\"}"), CancellationToken.None);
        Assert.Equal("Error: no picture is attached to edit. Ask the user to attach one.", text);
        Assert.Empty(ImageAttachments.Current!);
    }

    [Theory]
    [InlineData("{\"prompt\":\"x\",\"strength\":1.5}")]
    [InlineData("{\"prompt\":\"x\",\"strength\":\"high\"}")]
    public async Task Editing_with_a_strength_outside_0_to_1_is_an_error_result(string arguments)
    {
        using var scope = ImageAttachments.Begin([[1, 2, 3]]);
        var text = await Source().CallAsync("edit_image", Json(arguments), CancellationToken.None);
        Assert.Equal("Error: strength must be a number from 0 to 1.", text);
    }

    [Fact]
    public async Task Editing_with_an_attached_picture_that_is_not_an_image_is_an_error_result()
    {
        using var scope = ImageAttachments.Begin([System.Text.Encoding.ASCII.GetBytes("not an image")]);
        var text = await Source().CallAsync("edit_image", Json("{\"prompt\":\"make it night\"}"), CancellationToken.None);
        Assert.Equal("Error: the attached picture could not be read.", text);
    }

    /// <summary>A 300x300 picture used to be refused for its size; now it reaches the image model (none is configured here, so that call throws).</summary>
    [Fact]
    public async Task Editing_a_picture_of_an_ordinary_size_reaches_the_image_model()
    {
        string file = Path.GetTempFileName();
        OpenTail.Stingray.Diffusion.PngWriter.Write(file, new float[300 * 300 * 3], 300, 300);
        using var scope = ImageAttachments.Begin([File.ReadAllBytes(file)]);
        File.Delete(file);
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            Source().CallAsync("edit_image", Json("{\"prompt\":\"make it night\"}"), CancellationToken.None));
    }

    /// <summary>A request carries every picture of the conversation: "this picture" is the latest one, unless the call names another.</summary>
    [Fact]
    public async Task Editing_takes_the_latest_picture_unless_the_call_names_another()
    {
        string file = Path.GetTempFileName();
        OpenTail.Stingray.Diffusion.PngWriter.Write(file, new float[300 * 300 * 3], 300, 300);
        using var scope = ImageAttachments.Begin([File.ReadAllBytes(file), System.Text.Encoding.ASCII.GetBytes("not an image")]);
        File.Delete(file);
        Task<string> Edit(string more) => Source().CallAsync("edit_image", Json("{\"prompt\":\"make it night\"" + more + "}"), CancellationToken.None);

        Assert.Equal("Error: the attached picture could not be read.", await Edit(""));
        await Assert.ThrowsAsync<InvalidOperationException>(() => Edit(",\"picture\":1")); // readable, so it reaches the image model: none here
        foreach (string wrong in new[] { "0", "3", "1.5", "\"first\"" })
            Assert.Equal("Error: picture must be a whole number from 1 to 2.", await Edit(",\"picture\":" + wrong));
    }

    [Fact]
    public void Input_pictures_are_the_image_parts_of_the_request_decoded_from_their_data_urls()
    {
        byte[] picture = [0x89, 0x50, 0x4E, 0x47, 9, 8, 7];
        string encoded = Convert.ToBase64String(picture);
        var parts = Json(
            "[{\"type\":\"text\",\"text\":\"make it night\"}," +
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + encoded + "\"}}," +
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.com/remote.png\"}}," +
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,%%%not-base64\"}}]");
        var messages = new[] { new OaiMessage("user", parts) };

        var pictures = ServerToolLoop.InputImages(messages);

        Assert.Equal([picture], pictures);
    }

    [Fact]
    public void A_request_without_picture_parts_has_no_input_pictures()
    {
        var messages = new[] { new OaiMessage("user", Json("\"just text\"")) };
        Assert.Empty(ServerToolLoop.InputImages(messages));
        Assert.Empty(ServerToolLoop.InputImages(null));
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
    [InlineData("520x512")]
    [InlineData("192x512")]
    [InlineData("512")]
    public void A_size_that_is_not_WIDTHxHEIGHT_on_multiples_of_64_in_range_is_refused(string size)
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
