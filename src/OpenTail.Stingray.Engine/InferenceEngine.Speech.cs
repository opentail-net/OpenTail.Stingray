using System.Runtime.CompilerServices;
using System.Threading.Channels;

namespace OpenTail.Stingray.Engine;

public sealed partial class InferenceEngine
{
    /// <summary>
    /// Run a native speech generator on the forward-pass thread. The callback receives the
    /// post-final-norm prompt state and a synchronous function that advances the LM with a
    /// feedback embedding. It yields finalized PCM chunks. This is an internal integration seam.
    /// </summary>
    internal async IAsyncEnumerable<float[]> GenerateSpeechPcmAsync(string prompt, int hiddenWidth,
        Func<float[], Func<float[], float[]>, CancellationToken, IEnumerable<float[]>> generate,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(generate);
        if (hiddenWidth <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenWidth));
        if (!_fwd.SupportsEmbeddingInput)
            throw new NotSupportedException("Native speech requires an embedding-capable forward pass.");

        CancellationTokenSource linked;
        try
        {
            if (Volatile.Read(ref _disposed) != 0) throw new ObjectDisposedException(nameof(InferenceEngine));
            linked = CancellationTokenSource.CreateLinkedTokenSource(ct, _shutdownCts.Token);
        }
        catch (ObjectDisposedException) { throw new ObjectDisposedException(nameof(InferenceEngine)); }
        using var linkedCts = linked;
        ct = linked.Token;

        Interlocked.Increment(ref _pendingCount);
        try { await _gate.WaitAsync(ct).ConfigureAwait(false); }
        finally { Interlocked.Decrement(ref _pendingCount); }
        Interlocked.Increment(ref _activeCount);
        try
        {
            var channel = Channel.CreateBounded<float[]>(new BoundedChannelOptions(2)
            {
                SingleReader = true,
                SingleWriter = true,
                FullMode = BoundedChannelFullMode.Wait,
            });
            Task worker = RunOnEngineThread(() =>
            {
                try
                {
                    _fwd.BindToCurrentThread();
                    try
                    {
                        ct.ThrowIfCancellationRequested();
                        int[] tokens = _tokenizer.Encode(prompt).ToArray();
                        if (tokens.Length == 0) throw new ArgumentException("The speech prompt is empty.", nameof(prompt));
                        if (tokens.Length > _fwd.MaxSeqLen)
                            throw new ContextLimitExceededException(0, tokens.Length, _fwd.MaxSeqLen);

                        // Speech feedback positions cannot be represented by the token-prefix cache.
                        Reset();
                        PrefillChunked(tokens, 0, tokens.Length, ct);
                        int position = tokens.Length;
                        int threadId = Environment.CurrentManagedThreadId;
                        bool active = true;
                        float[] CopyHidden()
                        {
                            var hidden = _fwd.LastHidden;
                            if (hidden.Length != hiddenWidth)
                                throw new NotSupportedException("The forward pass does not expose the requested language hidden width.");
                            return hidden.ToArray();
                        }
                        float[] Advance(float[] embedding)
                        {
                            if (!active || Environment.CurrentManagedThreadId != threadId)
                                throw new InvalidOperationException("Speech feedback must run synchronously on the engine thread.");
                            ct.ThrowIfCancellationRequested();
                            ArgumentNullException.ThrowIfNull(embedding);
                            if (embedding.Length != hiddenWidth)
                                throw new ArgumentException("Invalid speech feedback width.", nameof(embedding));
                            if (position >= _fwd.MaxSeqLen)
                                throw new ContextLimitExceededException(position, 1, _fwd.MaxSeqLen);
                            _fwd.ForwardEmbedding(embedding, position++);
                            return CopyHidden();
                        }

                        try
                        {
                            foreach (float[] pcm in generate(CopyHidden(), Advance, ct))
                            {
                                ct.ThrowIfCancellationRequested();
                                // The producer may reuse its buffers after yielding.
                                channel.Writer.WriteAsync((float[])pcm.Clone(), ct).AsTask().GetAwaiter().GetResult();
                            }
                        }
                        finally { active = false; }
                    }
                    finally { Reset(); }
                    channel.Writer.TryComplete();
                }
                catch (Exception ex) { channel.Writer.TryComplete(ex); }
            }, ex => channel.Writer.TryComplete(ex));

            try
            {
                await foreach (float[] pcm in channel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
                    yield return pcm;
            }
            finally
            {
                // A stopped consumer must unblock the bounded writer before releasing the gate.
                linked.Cancel();
                await worker.ConfigureAwait(false);
            }
        }
        finally
        {
            Interlocked.Decrement(ref _activeCount);
            _gate.Release();
        }
    }
}
