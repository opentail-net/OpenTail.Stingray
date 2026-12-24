namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// OpenAI Image API routes:
///   POST /v1/images/generations
///   POST /v1/images/edits
///
/// <para><b>Not implemented.</b> Until 2026-11-01 these routes answered 200 with a colour gradient seeded from the prompt's hash, encoded as a
/// PNG, and the server README said they served SD 1.5, SDXL, SD 3/3.5, FLUX and Z-Image. No diffusion pipeline was ever called from here, and
/// no test covered the routes (found in the parameter audit of the other endpoints). A client that read the 200 believed it had a generated
/// image. They now validate the request the way the API defines it and then answer <c>501 Not Implemented</c> with an error that says what
/// to use instead. Connecting the real pipelines (the same ones <c>stingray image</c> runs) is tracked in plan 3.</para>
/// </summary>
public static class OpenAiImageEndpoints
{
    /// <summary>The message both routes answer with once the request itself is valid.</summary>
    internal const string NotImplementedMessage =
        "The HTTP image API is not connected to a diffusion pipeline in this build. Generate images with the command line instead: `stingray image` " +
        "(see docs/WHAT-YOU-CAN-DO.md); this route used to return a placeholder gradient and no longer pretends to.";

    public sealed class ImageGenerationRequest
    {
        [JsonPropertyName("prompt")]
        public string? Prompt { get; set; }

        [JsonPropertyName("model")]
        public string? Model { get; set; }

        [JsonPropertyName("n")]
        public int N { get; set; } = 1;

        [JsonPropertyName("quality")]
        public string? Quality { get; set; } = "standard";

        [JsonPropertyName("response_format")]
        public string? ResponseFormat { get; set; } = "b64_json";

        [JsonPropertyName("size")]
        public string? Size { get; set; } = "1024x1024";

        [JsonPropertyName("style")]
        public string? Style { get; set; } = "vivid";

        [JsonPropertyName("user")]
        public string? User { get; set; }

        // Extensions (not in OpenAI's API), as llama.cpp-style servers accept them.
        [JsonPropertyName("negative_prompt")]
        public string? NegativePrompt { get; set; }

        [JsonPropertyName("seed")]
        public int? Seed { get; set; }

        [JsonPropertyName("steps")]
        public int? Steps { get; set; }

        [JsonPropertyName("guidance_scale")]
        public float? GuidanceScale { get; set; }

        /// <summary>Draw the picture again, lightly, this many times larger on each side (<see cref="Diffusion.SecondPass"/>). 1 is one pass; without it SDXL-Turbo and the Lightning models draw a picture of about 1024 x 1024 in two, and every other picture is drawn once.</summary>
        [JsonPropertyName("second_pass")]
        public float? SecondPass { get; set; }

        [JsonPropertyName("second_pass_strength")]
        public float? SecondPassStrength { get; set; }
    }

    public sealed class ImageResponseItem
    {
        [JsonPropertyName("b64_json")]
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public string? B64Json { get; set; }

        [JsonPropertyName("url")]
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public string? Url { get; set; }

        [JsonPropertyName("revised_prompt")]
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public string? RevisedPrompt { get; set; }
    }

    public sealed class ImageApiResponse
    {
        [JsonPropertyName("created")]
        public long Created { get; set; }

        [JsonPropertyName("data")]
        public List<ImageResponseItem> Data { get; set; } = new();
    }

    public static IEndpointRouteBuilder MapOpenAiImageEndpoints(this IEndpointRouteBuilder app)
    {
        // POST /v1/images/generations
        app.MapPost("/v1/images/generations", async (HttpContext ctx) =>
        {
            ImageGenerationRequest? req;
            try
            {
                req = await JsonSerializer.DeserializeAsync<ImageGenerationRequest>(ctx.Request.Body, cancellationToken: ctx.RequestAborted);
            }
            catch (JsonException)
            {
                await WriteErrorAsync(ctx, 400, "Invalid JSON request body");
                return;
            }

            if (req is null || string.IsNullOrWhiteSpace(req.Prompt))
            {
                await WriteErrorAsync(ctx, 400, "'prompt' field is required.");
                return;
            }

            var generator = ctx.RequestServices.GetService<ServerImageGenerator>();
            if (generator is null || !generator.Configured)
            {
                await WriteErrorAsync(ctx, 501, NotImplementedMessage);
                return;
            }
            if (!TryParseSize(req.Size, out int width, out int height))
            {
                await WriteErrorAsync(ctx, 400, "'size' must be WIDTHxHEIGHT, each a multiple of 64 from 256 to 1536 (e.g. 512x512).");
                return;
            }
            if (req.N is < 1 or > 4)
            {
                await WriteErrorAsync(ctx, 400, "'n' must be between 1 and 4.");
                return;
            }
            if (req.ResponseFormat is { } fmt && fmt != "b64_json")
            {
                await WriteErrorAsync(ctx, 400, "Only response_format 'b64_json' is supported (the server does not host image URLs).");
                return;
            }
            if (generator.Unsupported() is { } why)
            {
                await WriteErrorAsync(ctx, 501, why);
                return;
            }

            Diffusion.SecondPass? secondPass = null;
            if (req.SecondPass is null) (width, height, secondPass) = generator.UsualPasses(width, height);
            else if (req.SecondPass is { } factor and not 1f) secondPass = new Diffusion.SecondPass(factor, generator.UsualStrength);
            if (secondPass is not null && req.SecondPassStrength is { } anew) secondPass = secondPass with { Strength = anew };
            if (secondPass is not null && generator.RefusesSecondPass(secondPass, width, height) is { } refusal)
            {
                await WriteErrorAsync(ctx, 400, refusal);
                return;
            }

            List<byte[]> images;
            try
            {
                images = await generator.GenerateAsync(req.Prompt!, req.NegativePrompt, width, height, req.N,
                    req.Seed ?? -1, req.Steps ?? -1, req.GuidanceScale ?? -1f, ctx.RequestAborted, secondPass);
            }
            catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
            {
                return;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                await GenerationFailure.WriteAsync(ctx, ex);
                return;
            }
            var response = new ImageApiResponse { Created = DateTimeOffset.UtcNow.ToUnixTimeSeconds() };
            foreach (var png in images) response.Data.Add(new ImageResponseItem { B64Json = Convert.ToBase64String(png) });
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(JsonSerializer.Serialize(response), ctx.RequestAborted);
        }).WithOperationMetrics("image_generation", "openai.images_generations");

        // POST /v1/images/edits
        app.MapPost("/v1/images/edits", async (HttpContext ctx) =>
        {
            if (!ctx.Request.HasFormContentType)
            {
                await WriteErrorAsync(ctx, 400, "Multipart form data required for image edits");
                return;
            }

            var form = await ctx.Request.ReadFormAsync(ctx.RequestAborted);
            if (string.IsNullOrWhiteSpace(form["prompt"].ToString()))
            {
                await WriteErrorAsync(ctx, 400, "'prompt' form field is required");
                return;
            }

            // Image editing (features plan 6.1): see ServerImageGenerator.EditAsync for what each family does with it.
            var image = form.Files.GetFile("image");
            if (image is null || image.Length == 0)
            {
                await WriteErrorAsync(ctx, 400, "'image' (a PNG or JPEG file) is required");
                return;
            }
            if (form.Files.GetFile("mask") is not null)
            {
                await WriteErrorAsync(ctx, 400, "'mask' is not supported here: the whole picture would change. 'stingray image' takes one (--mask).");
                return;
            }
            string responseFormat = form["response_format"].ToString();
            if (responseFormat.Length > 0 && responseFormat != "b64_json")
            {
                await WriteErrorAsync(ctx, 400, "Only response_format 'b64_json' is supported (the server does not host image URLs).");
                return;
            }
            string countText = form["n"].ToString();
            if (countText.Length > 0 && countText != "1")
            {
                await WriteErrorAsync(ctx, 400, "'n' must be 1 for image edits.");
                return;
            }
            float strength = 0.75f;
            string strengthText = form["strength"].ToString();
            if (strengthText.Length > 0 && (!float.TryParse(strengthText, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out strength) || strength < 0f || strength > 1f))
            {
                await WriteErrorAsync(ctx, 400, "'strength' must be a number from 0 to 1.");
                return;
            }
            int seed = -1;
            string seedText = form["seed"].ToString();
            if (seedText.Length > 0 && !int.TryParse(seedText, System.Globalization.NumberStyles.Integer,
                    System.Globalization.CultureInfo.InvariantCulture, out seed))
            {
                await WriteErrorAsync(ctx, 400, "'seed' must be an integer.");
                return;
            }

            byte[] rgb;
            int width;
            int height;
            try
            {
                using var stream = image.OpenReadStream();
                rgb = OpenTail.Stingray.Vision.ImageIO.LoadRgb(stream, out width, out height);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                await WriteErrorAsync(ctx, 400, "'image' could not be read as a PNG or JPEG: " + ex.Message);
                return;
            }
            // The model draws in blocks of 64 pixels: a picture of another size is scaled and trimmed to the nearest one.
            if (!OpenTail.Stingray.Vision.EditPicture.TryFit(rgb, width, height, out rgb, out width, out height, out string? sizeError))
            {
                await WriteErrorAsync(ctx, 400, sizeError!);
                return;
            }

            var generator = ctx.RequestServices.GetService<ServerImageGenerator>();
            if (generator is null || !generator.Configured)
            {
                await WriteErrorAsync(ctx, 501, NotImplementedMessage);
                return;
            }
            if (generator.Unsupported() is { } why)
            {
                await WriteErrorAsync(ctx, 501, why);
                return;
            }

            byte[] picture;
            try
            {
                picture = await generator.EditAsync(form["prompt"].ToString(), rgb, width, height, strength, seed,
                    steps: -1, guidance: -1f, ctx.RequestAborted);
            }
            catch (NotSupportedException ex)
            {
                await WriteErrorAsync(ctx, 501, ex.Message);
                return;
            }
            catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
            {
                return;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                await GenerationFailure.WriteAsync(ctx, ex);
                return;
            }
            var edited = new ImageApiResponse { Created = DateTimeOffset.UtcNow.ToUnixTimeSeconds() };
            edited.Data.Add(new ImageResponseItem { B64Json = Convert.ToBase64String(picture) });
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(JsonSerializer.Serialize(edited), ctx.RequestAborted);
        }).WithOperationMetrics("image_edit", "openai.images_edits");

        return app;
    }

    internal static bool TryParseSize(string? size, out int width, out int height)
    {
        width = height = 0;
        var parts = (size ?? "1024x1024").ToLowerInvariant().Split('x');
        if (parts.Length != 2 || !int.TryParse(parts[0], out width) || !int.TryParse(parts[1], out height)) return false;
        return width is >= 256 and <= 1536 && height is >= 256 and <= 1536 && width % 64 == 0 && height % 64 == 0;
    }

    private static async Task WriteErrorAsync(HttpContext ctx, int status, string message)
    {
        ctx.Response.StatusCode = status;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(
                new ErrorResponse(status == 501 ? "not_implemented" : "invalid_request_error", message),
                OpenTailStingrayJsonContext.Default.ErrorResponse),
            ctx.RequestAborted);
    }
}
