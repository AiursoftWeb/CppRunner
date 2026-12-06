using System.ComponentModel;
using Aiursoft.Canon;
using Aiursoft.CppRunner.Services;
using Aiursoft.CSTools.Services;
using Microsoft.Extensions.Caching.Memory;
using Microsoft.Extensions.Logging.Abstractions;

namespace Aiursoft.CppRunner.Tests;

[TestClass]
public class HasGpuServiceTests
{
    [TestMethod]
    public async Task CpuOnlyHostWithoutNvidiaSmiReturnsFalseWithoutLoggingErrors()
    {
        using var cache = new MemoryCache(new MemoryCacheOptions());
        var logger = new RecordingLogger<HasGpuService>();
        var commands = new MissingNvidiaCommandService();
        var service = new HasGpuService(
            commands,
            new CacheService(cache, NullLogger<CacheService>.Instance),
            logger);

        var hasGpu = await service.HasNvidiaGpuForDockerWithCache();

        Assert.IsFalse(hasGpu);
        Assert.IsFalse(
            logger.Levels.Any(level => level >= LogLevel.Error),
            "Missing nvidia-smi on a CPU-only host must not emit Error/Critical logs.");
        Assert.IsFalse(
            commands.Invocations.Any(call => call.Arg.Contains("--query-gpu=uuid", StringComparison.Ordinal)),
            "UUID query must be skipped when nvidia-smi is unavailable.");
    }

    [TestMethod]
    public async Task MatchingGpuUuidsReturnTrueWithoutErrors()
    {
        using var cache = new MemoryCache(new MemoryCacheOptions());
        var logger = new RecordingLogger<HasGpuService>();
        var commands = new MatchingGpuCommandService("GPU-11111111-2222-3333-4444-555555555555");
        var service = new HasGpuService(
            commands,
            new CacheService(cache, NullLogger<CacheService>.Instance),
            logger);

        var hasGpu = await service.HasNvidiaGpuForDockerWithCache();

        Assert.IsTrue(hasGpu);
        Assert.IsFalse(logger.Levels.Any(level => level >= LogLevel.Error));
    }

    private sealed class MissingNvidiaCommandService : CommandService
    {
        public List<(string Bin, string Arg)> Invocations { get; } = [];

        public override Task<(int code, string output, string error)> RunCommandAsync(
            string bin,
            string arg,
            string path,
            TimeSpan? timeout = null,
            bool killTimeoutProcess = true,
            IDictionary<string, string?>? environmentVariables = null)
        {
            lock (Invocations)
            {
                Invocations.Add((bin, arg));
            }

            if (bin is "nvidia-smi" or "nvidia-container-cli")
            {
                throw new Win32Exception(2, $"No such file or directory: {bin}");
            }

            return Task.FromResult((0, "Intel Corporation", string.Empty));
        }
    }

    private sealed class MatchingGpuCommandService(string uuid) : CommandService
    {
        public override Task<(int code, string output, string error)> RunCommandAsync(
            string bin,
            string arg,
            string path,
            TimeSpan? timeout = null,
            bool killTimeoutProcess = true,
            IDictionary<string, string?>? environmentVariables = null)
        {
            return (bin, arg) switch
            {
                ("lspci", _) => Task.FromResult((0, "01:00.0 VGA compatible controller: NVIDIA Corporation", string.Empty)),
                ("nvidia-smi", "") => Task.FromResult((0, "NVIDIA-SMI 560.35.03", string.Empty)),
                ("nvidia-smi", _) => Task.FromResult((0, $"{uuid}\n", string.Empty)),
                ("nvidia-container-cli", "info") => Task.FromResult((0, $"GPU UUID: {uuid}\n", string.Empty)),
                ("docker", _) => Task.FromResult((0, "runc", string.Empty)),
                _ => Task.FromResult((1, string.Empty, "unexpected"))
            };
        }
    }

    private sealed class RecordingLogger<T> : ILogger<T>
    {
        public List<LogLevel> Levels { get; } = [];

        public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(
            LogLevel logLevel,
            EventId eventId,
            TState state,
            Exception? exception,
            Func<TState, Exception?, string> formatter)
        {
            lock (Levels)
            {
                Levels.Add(logLevel);
            }
        }
    }
}
