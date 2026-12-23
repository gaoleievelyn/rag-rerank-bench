using System.Collections.Concurrent;

namespace RagRerankBench.Serving;

/// <summary>
/// Reference implementation of a bounded shared score cache with
/// single-flight request coalescing for low-memory multi-dimensional neural reranking.
/// </summary>
public sealed class SingleFlightRerankCache<TKey, TValue> where TKey : notnull
{
    private readonly int _maxEntries;
    private readonly ConcurrentDictionary<TKey, TValue> _cache = new();
    private readonly ConcurrentDictionary<TKey, Lazy<Task<TValue>>> _inflight = new();

    public SingleFlightRerankCache(int maxEntries)
    {
        if (maxEntries <= 0) throw new ArgumentOutOfRangeException(nameof(maxEntries));
        _maxEntries = maxEntries;
    }

    public async Task<TValue> GetOrComputeAsync(TKey key, Func<CancellationToken, Task<TValue>> factory, CancellationToken ct = default)
    {
        if (_cache.TryGetValue(key, out var cached))
        {
            return cached;
        }

        var lazyTask = _inflight.GetOrAdd(
            key,
            _ => new Lazy<Task<TValue>>(
                () => ExecuteAndStoreAsync(key, factory, ct),
                LazyThreadSafetyMode.ExecutionAndPublication));

        return await lazyTask.Value.ConfigureAwait(false);
    }

    private async Task<TValue> ExecuteAndStoreAsync(TKey key, Func<CancellationToken, Task<TValue>> factory, CancellationToken ct)
    {
        try
        {
            var value = await factory(ct).ConfigureAwait(false);
            if (_cache.Count >= _maxEntries)
            {
                // Bounded eviction safeguard; replace with TinyLFU/LRU policy for production runs.
                foreach (var oldKey in _cache.Keys.Take(Math.Max(1, _maxEntries / 10)))
                {
                    _cache.TryRemove(oldKey, out _);
                }
            }
            _cache[key] = value;
            return value;
        }
        finally
        {
            _inflight.TryRemove(key, out _);
        }
    }
}

public readonly record struct MultiDimSignals(double Neural, double LexicalBm25, double Freshness, double Authority);

public static class MultiDimFusion
{
    public static double Combine(
        MultiDimSignals s,
        double wNeural = 0.65,
        double wLexical = 0.25,
        double wFreshness = 0.05,
        double wAuthority = 0.05) =>
        (wNeural * s.Neural) + (wLexical * s.LexicalBm25) + (wFreshness * s.Freshness) + (wAuthority * s.Authority);
}
