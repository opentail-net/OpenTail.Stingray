using Microsoft.Extensions.Hosting;

namespace OpenTail.Stingray.Server.SavedCaches;

/// <summary>
/// Loads the saved document caches at startup when <see cref="OpenTailStingrayServerOptions.CacheAutoLoad"/> is set: every
/// compatible file, oldest first, until one does not fit the prefix-state budget. It runs in the background, so the server
/// answers while the model loads, and it never stops the server: a failure is logged and the caches are left as they are.
/// With no cache file present it returns before the model is loaded.
/// </summary>
internal sealed class SavedCacheAutoLoader(
    IServiceProvider services,
    IOptions<OpenTailStingrayServerOptions> options,
    SavedCacheStore store,
    ILogger<SavedCacheAutoLoader> log) : BackgroundService
{
    protected override Task ExecuteAsync(CancellationToken stoppingToken) =>
        Task.Run(() => LoadAllAsync(stoppingToken), stoppingToken);

    private async Task LoadAllAsync(CancellationToken ct)
    {
        try
        {
            if (!options.Value.CacheAutoLoad || !store.HasFiles()) return;
            if (services.GetRequiredService<IInferenceService>().IsMultiModel)
            {
                log.LogInformation("Saved document caches are not auto-loaded in multi-model mode.");
                return;
            }

            var engine = services.GetRequiredService<IInferenceEngine>();
            if (engine is not ISavedPrefixStateHost { SupportsSavedPrefixStates: true } host)
            {
                log.LogWarning("Saved document caches are in {Directory} but the engine cannot hold saved states, so none are loaded (see STINGRAY_MAX_BATCH).",
                    store.DirectoryPath);
                return;
            }

            var identity = store.GetIdentity(services.GetRequiredService<ChatTemplateRenderer>(),
                services.GetRequiredService<TokenizerRelay>().Tokenizer);
            var entries = await store.ListAsync(identity, ct);
            foreach (var skipped in entries.Where(e => !e.Compatible))
                log.LogInformation("Saved document cache {Name} is not loaded: {Reason}", skipped.Name, skipped.Reason);

            foreach (var entry in entries.Where(e => e.Compatible).OrderBy(e => e.Header!.CreatedUtc))
            {
                ct.ThrowIfCancellationRequested();
                try
                {
                    var contents = await store.ReadAsync(entry.Name, includeState: true, ct);
                    if (contents is null) continue;
                    await host.ImportPrefixStateAsync(new SavedPrefixState(contents.Tokens, contents.State!), ct);
                    store.MarkLoaded(entry.Name);
                    log.LogInformation("Loaded saved document cache {Name} ({Tokens} tokens).", entry.Name, contents.Tokens.Length);
                }
                catch (InvalidOperationException ex)
                {
                    log.LogWarning("Saved document cache {Name} did not fit the prefix-state budget; it and the newer caches are not loaded: {Reason}",
                        entry.Name, ex.Message);
                    break;
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    log.LogWarning(ex, "Saved document cache {Name} could not be loaded.", entry.Name);
                }
            }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
        }
        catch (Exception ex)
        {
            log.LogError(ex, "Loading saved document caches failed; the server keeps running without them.");
        }
        finally
        {
            // Whatever happened above, requests that wait for the load (chat) may now proceed.
            store.MarkAutoLoadFinished();
        }
    }
}
