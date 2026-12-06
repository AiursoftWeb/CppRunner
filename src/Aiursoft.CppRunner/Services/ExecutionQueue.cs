using System.Threading.RateLimiting;

namespace Aiursoft.CppRunner.Services;

public sealed class ExecutionLease : IDisposable
{
    private readonly RateLimitLease _primaryLease;
    private readonly RateLimitLease? _secondaryLease;

    internal ExecutionLease(RateLimitLease primaryLease, RateLimitLease? secondaryLease = null)
    {
        _primaryLease = primaryLease;
        _secondaryLease = secondaryLease;
    }

    public bool IsAcquired =>
        _primaryLease.IsAcquired && (_secondaryLease?.IsAcquired ?? true);

    public void Dispose()
    {
        _secondaryLease?.Dispose();
        _primaryLease.Dispose();
    }
}

public sealed class ExecutionQueue : IDisposable
{
    public const int DefaultGpuMaxRunsPerMinute = 5;
    private static readonly TimeSpan GpuRateLimitWindow = TimeSpan.FromMinutes(1);

    private readonly ConcurrencyLimiter _globalLimiter = new(new ConcurrencyLimiterOptions
    {
        PermitLimit = 2,
        QueueLimit = int.MaxValue,
        QueueProcessingOrder = QueueProcessingOrder.OldestFirst
    });

    private readonly ConcurrencyLimiter _gpuLimiter = new(new ConcurrencyLimiterOptions
    {
        PermitLimit = 1,
        QueueLimit = int.MaxValue,
        QueueProcessingOrder = QueueProcessingOrder.OldestFirst
    });

    private readonly Lock _gpuRateLimitLock = new();
    private readonly Dictionary<string, Queue<DateTimeOffset>> _gpuRunTimestamps = new(StringComparer.Ordinal);
    private readonly int _gpuMaxRunsPerMinute;
    private readonly TimeProvider _timeProvider;

    public ExecutionQueue(IConfiguration configuration)
        : this(ResolveGpuMaxRunsPerMinute(configuration), TimeProvider.System)
    {
    }

    public ExecutionQueue(
        int gpuMaxRunsPerMinute,
        TimeProvider? timeProvider = null)
    {
        _gpuMaxRunsPerMinute = Math.Clamp(gpuMaxRunsPerMinute, 1, 60);
        _timeProvider = timeProvider ?? TimeProvider.System;
    }

    public int GpuMaxRunsPerMinute => _gpuMaxRunsPerMinute;

    public ValueTask<ExecutionLease> AcquireAsync(CancellationToken cancellationToken) =>
        AcquireAsync(needGpu: false, cancellationToken);

    public async ValueTask<ExecutionLease> AcquireAsync(bool needGpu, CancellationToken cancellationToken)
    {
        if (!needGpu)
        {
            var globalLease = await _globalLimiter.AcquireAsync(1, cancellationToken);
            return new ExecutionLease(globalLease);
        }

        // Acquire the single GPU slot before acquiring a global slot so waiting GPU
        // requests never hold a global execution slot and starve CPU executions.
        var gpuLease = await _gpuLimiter.AcquireAsync(1, cancellationToken);
        if (!gpuLease.IsAcquired)
        {
            return new ExecutionLease(gpuLease);
        }

        try
        {
            var globalLease = await _globalLimiter.AcquireAsync(1, cancellationToken);
            if (!globalLease.IsAcquired)
            {
                gpuLease.Dispose();
                return new ExecutionLease(globalLease);
            }

            return new ExecutionLease(gpuLease, globalLease);
        }
        catch
        {
            gpuLease.Dispose();
            throw;
        }
    }

    public bool TryConsumeGpuRateLimit(string userKey)
    {
        var key = string.IsNullOrWhiteSpace(userKey) ? "anonymous" : userKey;
        var now = _timeProvider.GetUtcNow();
        var cutoff = now - GpuRateLimitWindow;

        lock (_gpuRateLimitLock)
        {
            if (!_gpuRunTimestamps.TryGetValue(key, out var timestamps))
            {
                timestamps = new Queue<DateTimeOffset>();
                _gpuRunTimestamps[key] = timestamps;
            }

            while (timestamps.Count > 0 && timestamps.Peek() <= cutoff)
            {
                timestamps.Dequeue();
            }

            if (timestamps.Count >= _gpuMaxRunsPerMinute)
            {
                return false;
            }

            timestamps.Enqueue(now);

            // Prune stale buckets if map grows.
            if (_gpuRunTimestamps.Count > 64)
            {
                List<string>? emptyKeys = null;
                foreach (var (bucketKey, bucket) in _gpuRunTimestamps)
                {
                    while (bucket.Count > 0 && bucket.Peek() <= cutoff)
                    {
                        bucket.Dequeue();
                    }

                    if (bucket.Count == 0)
                    {
                        emptyKeys ??= [];
                        emptyKeys.Add(bucketKey);
                    }
                }

                if (emptyKeys != null)
                {
                    foreach (var emptyKey in emptyKeys)
                    {
                        _gpuRunTimestamps.Remove(emptyKey);
                    }
                }
            }

            return true;
        }
    }

    private static int ResolveGpuMaxRunsPerMinute(IConfiguration configuration)
    {
        var raw = configuration["CodeRunner:GpuMaxRunsPerMinute"];
        if (int.TryParse(raw, out var parsed) && parsed > 0)
        {
            return Math.Clamp(parsed, 1, 60);
        }

        return DefaultGpuMaxRunsPerMinute;
    }

    public void Dispose()
    {
        _gpuLimiter.Dispose();
        _globalLimiter.Dispose();
    }
}
