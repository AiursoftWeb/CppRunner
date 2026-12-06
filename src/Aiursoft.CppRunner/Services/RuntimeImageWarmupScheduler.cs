using Aiursoft.Canon.TaskQueue;
using Aiursoft.CppRunner.Services.BackgroundJobs;

namespace Aiursoft.CppRunner.Services;

public interface IRuntimeImageWarmupScheduler
{
    bool TryEnqueueWarmup(string reason);
}

public class RuntimeImageWarmupScheduler : IRuntimeImageWarmupScheduler
{
    public const string WarmupQueueName = nameof(RuntimeImageWarmupJob);
    public static readonly TimeSpan DefaultCooldown = TimeSpan.FromMinutes(5);

    private readonly ServiceTaskQueue _taskQueue;
    private readonly ILogger<RuntimeImageWarmupScheduler> _logger;
    private readonly TimeProvider _timeProvider;
    private readonly TimeSpan _cooldown;
    private readonly Lock _syncLock = new();
    private DateTimeOffset? _lastEnqueuedAt;

    [ActivatorUtilitiesConstructor]
    public RuntimeImageWarmupScheduler(
        ServiceTaskQueue taskQueue,
        ILogger<RuntimeImageWarmupScheduler> logger)
        : this(taskQueue, logger, TimeProvider.System, DefaultCooldown)
    {
    }

    public RuntimeImageWarmupScheduler(
        ServiceTaskQueue taskQueue,
        ILogger<RuntimeImageWarmupScheduler> logger,
        TimeProvider timeProvider,
        TimeSpan cooldown)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(cooldown, TimeSpan.Zero);
        _taskQueue = taskQueue;
        _logger = logger;
        _timeProvider = timeProvider;
        _cooldown = cooldown;
    }

    public bool TryEnqueueWarmup(string reason)
    {
        var normalizedReason = string.IsNullOrWhiteSpace(reason) ? "missing runtime image" : reason.Trim();
        Guid taskId;
        lock (_syncLock)
        {
            if (HasPendingOrProcessingWarmup())
            {
                _logger.LogDebug(
                    "Skipped auto-enqueuing runtime image warmup for {Reason}: a warmup job is already pending or processing.",
                    normalizedReason);
                return false;
            }

            var now = _timeProvider.GetUtcNow();
            if (_lastEnqueuedAt.HasValue && now - _lastEnqueuedAt.Value < _cooldown)
            {
                _logger.LogDebug(
                    "Skipped auto-enqueuing runtime image warmup for {Reason}: cooldown ({Cooldown}) has not elapsed.",
                    normalizedReason,
                    _cooldown);
                return false;
            }

            taskId = _taskQueue.QueueWithDependency<RuntimeImageWarmupJob>(
                queueName: WarmupQueueName,
                taskName: $"Runtime Image Warmup (auto-recovery: {normalizedReason})",
                task: job => job.ExecuteAsync());
            _lastEnqueuedAt = now;
        }

        _logger.LogWarning(
            "Runtime image {Reason} is not available locally. Enqueued background runtime image warmup task {TaskId}.",
            normalizedReason,
            taskId);
        return true;
    }

    private bool HasPendingOrProcessingWarmup()
    {
        return _taskQueue.GetPendingTasks().Any(t => t.QueueName == WarmupQueueName)
               || _taskQueue.GetProcessingTasks().Any(t => t.QueueName == WarmupQueueName);
    }
}
