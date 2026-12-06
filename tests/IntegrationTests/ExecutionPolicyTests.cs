using System.Collections.Concurrent;
using System.Security.Claims;
using Aiursoft.Canon;
using Aiursoft.CppRunner.Authorization;
using Aiursoft.CppRunner.Lang;
using Aiursoft.CppRunner.Services;
using Aiursoft.CSTools.Services;
using Microsoft.Extensions.Caching.Memory;
using Microsoft.Extensions.Localization;
using Microsoft.Extensions.Logging.Abstractions;

namespace Aiursoft.CppRunner.Tests.IntegrationTests;

[TestClass]
public class ExecutionPolicyTests : TestBase
{
    [TestMethod]
    public async Task SeparateRequestsShareTwoSlotsAndQueueInOrder()
    {
        using var queue = CreateQueue();
        using var commands = new Commands();
        var firstRunner = CreateRunner(queue, commands);
        var otherRunner = CreateRunner(queue, commands);
        var first = firstRunner.RunCode("one", new BashLang());
        await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        var second = otherRunner.RunCode("two", new BashLang());
        await commands.TwoStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        var third = firstRunner.RunCode("three", new BashLang());
        var fourth = otherRunner.RunCode("four", new BashLang());
        Assert.AreEqual(2, commands.Started.Count);
        Assert.IsFalse(third.IsCompleted);
        commands.Started[0].TrySetResult();
        await first.WaitAsync(TimeSpan.FromSeconds(10));
        await commands.ThreeStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        CollectionAssert.AreEqual(new[] { "one", "two", "three" }, commands.Code.ToArray());
        Assert.IsFalse(fourth.IsCompleted);
        commands.Started[1].TrySetResult();
        await second.WaitAsync(TimeSpan.FromSeconds(10));
        await commands.FourStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        commands.Started[2].TrySetResult();
        commands.Started[3].TrySetResult();
        await Task.WhenAll(third, fourth).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.AreEqual(2, commands.Peak);
    }

    [TestMethod]
    public async Task DisconnectedQueuedRequestNeverStartsAndDoesNotBlockNextRequest()
    {
        using var queue = CreateQueue();
        using var commands = new Commands();
        var context = new DefaultHttpContext();
        using var disconnected = new CancellationTokenSource();
        context.RequestAborted = disconnected.Token;
        var runner = CreateRunner(queue, commands);
        var first = runner.RunCode("one", new BashLang());
        await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        var second = runner.RunCode("two", new BashLang());
        await commands.TwoStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        var abandoned = CreateRunner(queue, commands, context).RunCode("abandoned", new BashLang());
        disconnected.Cancel();
        await Assert.ThrowsAsync<OperationCanceledException>(() => abandoned);
        var next = runner.RunCode("next", new BashLang());
        commands.Started[0].TrySetResult();
        await first.WaitAsync(TimeSpan.FromSeconds(10));
        await commands.ThreeStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        CollectionAssert.AreEqual(new[] { "one", "two", "next" }, commands.Code.ToArray());
        commands.Started[1].TrySetResult();
        commands.Started[2].TrySetResult();
        await Task.WhenAll(second, next).WaitAsync(TimeSpan.FromSeconds(10));
    }

    [TestMethod]
    public async Task FailedExecutionReleasesItsSlot()
    {
        using var queue = CreateQueue();
        using var commands = new Commands { FailFirst = true };
        var runner = CreateRunner(queue, commands);
        var first = runner.RunCode("one", new BashLang());
        await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        var second = runner.RunCode("two", new BashLang());
        await commands.TwoStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        var third = runner.RunCode("three", new BashLang());
        commands.Started[0].TrySetResult();
        await Assert.ThrowsExactlyAsync<InvalidOperationException>(() => first);
        await commands.ThreeStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        commands.Started[1].TrySetResult();
        commands.Started[2].TrySetResult();
        await Task.WhenAll(second, third).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.AreEqual(2, commands.Peak);
    }

    [TestMethod]
    public async Task AnonymousGpuIsRejectedBeforeQueuingOrInspectingImages()
    {
        using var queue = CreateQueue();
        using var one = await queue.AcquireAsync(CancellationToken.None);
        using var two = await queue.AcquireAsync(CancellationToken.None);
        using var commands = new Commands();
        var images = new RuntimeImageWarmupTests.ImageClient { Available = true };
        var runner = CreateRunner(queue, commands, images: images);
        foreach (ILang lang in new ILang[] { new CudaLang(), new PythonWithPytorch() })
        {
            var result = await runner.RunCode("not executed", lang).WaitAsync(TimeSpan.FromSeconds(10));
            Assert.AreEqual(StatusCodes.Status401Unauthorized, result.ResultCode);
            StringAssert.Contains(result.Error, "Sign in");
        }
        Assert.AreEqual(0, images.Inspections);
        Assert.IsEmpty(commands.Started);
    }

    [TestMethod]
    public async Task SignedInUserWithoutGpuPermissionIsRejectedBeforeQueuingOrInspectingImages()
    {
        using var queue = CreateQueue();
        using var one = await queue.AcquireAsync(CancellationToken.None);
        using var two = await queue.AcquireAsync(CancellationToken.None);
        using var commands = new Commands();
        var images = new RuntimeImageWarmupTests.ImageClient { Available = true };
        var context = new DefaultHttpContext
        {
            User = new ClaimsPrincipal(new ClaimsIdentity([new Claim(ClaimTypes.NameIdentifier, "regular-user")], "test"))
        };
        var runner = CreateRunner(queue, commands, context, images: images);
        foreach (ILang lang in new ILang[] { new CudaLang(), new PythonWithPytorch() })
        {
            var result = await runner.RunCode("not executed", lang).WaitAsync(TimeSpan.FromSeconds(10));
            Assert.AreEqual(StatusCodes.Status403Forbidden, result.ResultCode);
            StringAssert.Contains(result.Error, "permission");
        }
        Assert.AreEqual(0, images.Inspections);
        Assert.IsEmpty(commands.Started);
    }

    [TestMethod]
    public async Task AuthorizedGpuUserCanRunGpuCodeWithHardenedSingleDeviceComputeOnlyFlags()
    {
        using var queue = CreateQueue();
        using var commands = new Commands();
        using var cache = new MemoryCache(new MemoryCacheOptions());
        var gpu = new HasGpuService(commands,
            new CacheService(cache, NullLogger<CacheService>.Instance), NullLogger<HasGpuService>.Instance);
        var context = CreateGpuAuthorizedContext("gpu-admin");
        var task = CreateRunner(queue, commands, context, gpu: gpu).RunCode("gpu", new CudaLang());
        await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        var args = commands.RunArguments.Single();
        StringAssert.Contains(args, "--gpus device=0,capabilities=compute");
        StringAssert.Contains(args, "-e NVIDIA_VISIBLE_DEVICES=0");
        StringAssert.Contains(args, "-e NVIDIA_DRIVER_CAPABILITIES=compute");
        Assert.DoesNotContain("--gpus all", args);
        Assert.DoesNotContain("utility", args);
        StringAssert.Contains(args, "--user 65534:65534");
        StringAssert.Contains(args, "--cap-drop=ALL");
        Assert.DoesNotContain("--cap-add", args);
        StringAssert.Contains(args, "--security-opt=no-new-privileges:true");
        StringAssert.Contains(args, "--read-only");
        StringAssert.Contains(args, "--tmpfs /tmp:rw,exec,nosuid,nodev,size=256m,mode=1777");
        StringAssert.Contains(args, "--pids-limit=256");
        StringAssert.Contains(args, "--cpus=4");
        StringAssert.Contains(args, "--memory=2g --memory-swap=2g");
        StringAssert.Contains(args, ":/app:ro");
        Assert.AreEqual(RunCodeService.DefaultGpuTimeout, commands.RunTimeouts.Single());
        commands.Started[0].TrySetResult();
        Assert.AreEqual(0, (await task.WaitAsync(TimeSpan.FromSeconds(10))).ResultCode);
    }

    [TestMethod]
    [DataRow("1", "10")]
    [DataRow("GPU-01234567-89ab-cdef-0123-456789abcdef", "20")]
    public async Task CustomGpuDeviceAndTimeoutConfigurationAreHonored(string gpuDevice, string timeoutSeconds)
    {
        using var queue = CreateQueue();
        using var commands = new Commands();
        using var cache = new MemoryCache(new MemoryCacheOptions());
        var gpu = new HasGpuService(commands,
            new CacheService(cache, NullLogger<CacheService>.Instance), NullLogger<HasGpuService>.Instance);
        var config = new ConfigurationBuilder()
            .AddInMemoryCollection(new Dictionary<string, string?>
            {
                ["CodeRunner:GpuDevice"] = gpuDevice,
                ["CodeRunner:GpuTimeoutSeconds"] = timeoutSeconds
            })
            .Build();
        var context = CreateGpuAuthorizedContext("gpu-admin");
        var task = CreateRunner(queue, commands, context, gpu: gpu, config: config).RunCode("gpu", new CudaLang());
        await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        var args = commands.RunArguments.Single();
        StringAssert.Contains(args, $"--gpus device={gpuDevice},capabilities=compute");
        StringAssert.Contains(args, $"-e NVIDIA_VISIBLE_DEVICES={gpuDevice}");
        Assert.AreEqual(TimeSpan.FromSeconds(int.Parse(timeoutSeconds)), commands.RunTimeouts.Single());
        commands.Started[0].TrySetResult();
        Assert.AreEqual(0, (await task.WaitAsync(TimeSpan.FromSeconds(10))).ResultCode);
    }

    [TestMethod]
    [DataRow("all")]
    [DataRow("0,1")]
    [DataRow("0 --privileged")]
    [DataRow("0;id")]
    public void InvalidGpuDeviceConfigurationIsRejected(string invalidDevice)
    {
        var config = new ConfigurationBuilder()
            .AddInMemoryCollection(new Dictionary<string, string?>
            {
                ["CodeRunner:GpuDevice"] = invalidDevice
            })
            .Build();
        Assert.ThrowsExactly<InvalidOperationException>(() =>
        {
            using var queue = CreateQueue();
            using var commands = new Commands();
            _ = CreateRunner(queue, commands, config: config);
        });
    }

    [TestMethod]
    public async Task GpuExecutionsAreSerializedWithoutStarvingCpuSlot()
    {
        using var queue = CreateQueue();
        using var commands = new Commands();
        using var cache = new MemoryCache(new MemoryCacheOptions());
        var gpu = new HasGpuService(commands,
            new CacheService(cache, NullLogger<CacheService>.Instance), NullLogger<HasGpuService>.Instance);
        var gpuRunner = CreateRunner(queue, commands, CreateGpuAuthorizedContext("gpu-admin"), gpu: gpu);
        var cpuRunner = CreateRunner(queue, commands);

        var gpuOne = gpuRunner.RunCode("gpu-1", new CudaLang());
        await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));

        // Second GPU run must queue on the single GPU slot without consuming the second global slot.
        var gpuTwo = gpuRunner.RunCode("gpu-2", new CudaLang());

        // CPU run should still acquire the second global slot immediately while GPU #1 runs and GPU #2 waits.
        var cpuOne = cpuRunner.RunCode("cpu-1", new BashLang());
        await commands.TwoStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        CollectionAssert.AreEqual(new[] { "gpu-1", "cpu-1" }, commands.Code.ToArray());
        Assert.IsFalse(gpuTwo.IsCompleted);

        // Release CPU run: GPU #2 must still wait for GPU #1.
        commands.Started[1].TrySetResult();
        await cpuOne.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.AreEqual(2, commands.Started.Count);

        // Release GPU #1: GPU #2 can now start.
        commands.Started[0].TrySetResult();
        await gpuOne.WaitAsync(TimeSpan.FromSeconds(10));
        await commands.ThreeStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        CollectionAssert.AreEqual(new[] { "gpu-1", "cpu-1", "gpu-2" }, commands.Code.ToArray());
        commands.Started[2].TrySetResult();
        Assert.AreEqual(0, (await gpuTwo.WaitAsync(TimeSpan.FromSeconds(10))).ResultCode);
    }

    [TestMethod]
    public async Task GpuExecutionRateLimitRejectsExcessRunsAndResetsAfterWindow()
    {
        var fakeTime = new FakeTimeProvider(new DateTimeOffset(2026, 12, 6, 12, 0, 0, TimeSpan.Zero));
        using var queue = new ExecutionQueue(gpuMaxRunsPerMinute: 2, timeProvider: fakeTime);
        using var commands = new Commands();
        using var cache = new MemoryCache(new MemoryCacheOptions());
        var gpu = new HasGpuService(commands,
            new CacheService(cache, NullLogger<CacheService>.Instance), NullLogger<HasGpuService>.Instance);
        var images = new RuntimeImageWarmupTests.ImageClient { Available = true };
        var runner = CreateRunner(queue, commands, CreateGpuAuthorizedContext("gpu-admin"), images: images, gpu: gpu);

        var run1 = runner.RunCode("run-1", new CudaLang());
        await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        commands.Started[0].TrySetResult();
        Assert.AreEqual(0, (await run1.WaitAsync(TimeSpan.FromSeconds(10))).ResultCode);

        var run2 = runner.RunCode("run-2", new CudaLang());
        await commands.TwoStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        commands.Started[1].TrySetResult();
        Assert.AreEqual(0, (await run2.WaitAsync(TimeSpan.FromSeconds(10))).ResultCode);

        var limited = await runner.RunCode("run-3", new CudaLang()).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.AreEqual(StatusCodes.Status429TooManyRequests, limited.ResultCode);
        StringAssert.Contains(limited.Error, "rate limit");
        Assert.AreEqual(2, commands.Started.Count);
        Assert.AreEqual(2, images.Inspections);

        fakeTime.Advance(TimeSpan.FromSeconds(61));
        var run4 = runner.RunCode("run-4", new CudaLang());
        await commands.ThreeStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        commands.Started[2].TrySetResult();
        Assert.AreEqual(0, (await run4.WaitAsync(TimeSpan.FromSeconds(10))).ResultCode);
    }

    [TestMethod]
    public async Task NonGpuExecutionUsesHardenedSandboxFlags()
    {
        using var queue = CreateQueue();
        using var commands = new Commands();
        var task = CreateRunner(queue, commands).RunCode("echo hi", new BashLang());
        await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        var args = commands.RunArguments.Single();
        StringAssert.Contains(args, "-e NVIDIA_VISIBLE_DEVICES=none");
        Assert.DoesNotContain("--gpus", args);
        StringAssert.Contains(args, "--user 65534:65534");
        StringAssert.Contains(args, "--cap-drop=ALL");
        Assert.DoesNotContain("--cap-add", args);
        StringAssert.Contains(args, "--security-opt=no-new-privileges:true");
        StringAssert.Contains(args, "--read-only");
        StringAssert.Contains(args, "--tmpfs /tmp:rw,exec,nosuid,nodev,size=128m,mode=1777");
        StringAssert.Contains(args, "--pids-limit=256");
        StringAssert.Contains(args, "--ulimit nofile=1024:1024");
        StringAssert.Contains(args, "--log-driver=none");
        StringAssert.Contains(args, "--cpus=2");
        StringAssert.Contains(args, "--memory=512m --memory-swap=512m");
        StringAssert.Contains(args, "--network none");
        StringAssert.Contains(args, ":/app:ro");
        Assert.AreEqual(RunCodeService.DefaultCpuTimeout, commands.RunTimeouts.Single());
        commands.Started[0].TrySetResult();
        Assert.AreEqual(0, (await task.WaitAsync(TimeSpan.FromSeconds(10))).ResultCode);
    }

    [TestMethod]
    public async Task OversizedSourceCodeIsRejectedBeforeQueuingOrExecuting()
    {
        using var queue = CreateQueue();
        using var one = await queue.AcquireAsync(CancellationToken.None);
        using var two = await queue.AcquireAsync(CancellationToken.None);
        using var commands = new Commands();
        var images = new RuntimeImageWarmupTests.ImageClient { Available = true };
        var runner = CreateRunner(queue, commands, images: images);

        var hugeCode = new string('a', RunCodeService.MaxSourceCodeLength + 1);
        var result = await runner.RunCode(hugeCode, new BashLang()).WaitAsync(TimeSpan.FromSeconds(10));

        Assert.AreEqual(StatusCodes.Status413PayloadTooLarge, result.ResultCode);
        StringAssert.Contains(result.Error, "maximum allowed size");
        Assert.AreEqual(0, images.Inspections);
        Assert.IsEmpty(commands.Started);
    }

    [TestMethod]
    public async Task ExcessiveOutputAndErrorAreTruncated()
    {
        using var queue = CreateQueue();
        using var commands = new Commands
        {
            CustomOutput = new string('O', RunCodeService.MaxOutputLength + 500),
            CustomError = new string('E', RunCodeService.MaxOutputLength + 500)
        };
        var task = CreateRunner(queue, commands).RunCode("echo loud", new BashLang());
        await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        commands.Started[0].TrySetResult();
        var result = await task.WaitAsync(TimeSpan.FromSeconds(10));

        Assert.AreEqual(0, result.ResultCode);
        StringAssert.EndsWith(result.Output, "\n... [output truncated]");
        StringAssert.EndsWith(result.Error, "\n... [output truncated]");
        Assert.IsLessThan(RunCodeService.MaxOutputLength + 100, result.Output.Length);
        Assert.IsLessThan(RunCodeService.MaxOutputLength + 100, result.Error.Length);
    }

    [TestMethod]
    public async Task CustomBuildsPathConfigurationIsHonored()
    {
        var customPath = Path.Combine(Path.GetTempPath(), "cpprunner-custom-builds-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var queue = CreateQueue();
            using var commands = new Commands();
            var config = new ConfigurationBuilder()
                .AddInMemoryCollection(new Dictionary<string, string?>
                {
                    ["CodeRunner:BuildsPath"] = customPath
                })
                .Build();
            var task = CreateRunner(queue, commands, config: config).RunCode("echo custom", new BashLang());
            await commands.OneStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
            StringAssert.Contains(commands.RunArguments.Single(), $"-v {customPath}");
            commands.Started[0].TrySetResult();
            Assert.AreEqual(0, (await task.WaitAsync(TimeSpan.FromSeconds(10))).ResultCode);
        }
        finally
        {
            if (Directory.Exists(customPath))
            {
                Directory.Delete(customPath, recursive: true);
            }
        }
    }

    private static ExecutionQueue CreateQueue() => new(ExecutionQueue.DefaultGpuMaxRunsPerMinute);

    private static DefaultHttpContext CreateGpuAuthorizedContext(string userId) => new()
    {
        User = new ClaimsPrincipal(new ClaimsIdentity(
        [
            new Claim(ClaimTypes.NameIdentifier, userId),
            new Claim(AppPermissions.Type, AppPermissionNames.CanRunGpuCode)
        ], "test"))
    };

    private RunCodeService CreateRunner(ExecutionQueue queue, Commands commands,
        HttpContext? context = null, RuntimeImageWarmupTests.ImageClient? images = null,
        HasGpuService? gpu = null, IConfiguration? config = null)
    {
        var services = Server!.Services;
        return new RunCodeService(config ?? services.GetRequiredService<IConfiguration>(),
            gpu ?? services.GetRequiredService<HasGpuService>(), NullLogger<RunCodeService>.Instance,
            commands, services.GetRequiredService<CanonQueue>(),
            images ?? new RuntimeImageWarmupTests.ImageClient { Available = true },
            new RuntimeImageWarmupTests.WarmupScheduler(),
            services.GetRequiredService<IHostApplicationLifetime>(),
            services.GetRequiredService<IStringLocalizer<RunCodeService>>(), queue,
            new ContextAccessor(context ?? new DefaultHttpContext()));
    }

    private sealed class FakeTimeProvider(DateTimeOffset start) : TimeProvider
    {
        private DateTimeOffset _utcNow = start;

        public override DateTimeOffset GetUtcNow() => _utcNow;

        public void Advance(TimeSpan delta) => _utcNow = _utcNow.Add(delta);
    }

    private sealed class ContextAccessor(HttpContext context) : IHttpContextAccessor
    {
        public HttpContext? HttpContext { get; set; } = context;
    }

    private sealed class Commands : CommandService, IDisposable
    {
        public List<TaskCompletionSource> Started { get; } = [];
        public ConcurrentQueue<string> Code { get; } = new();
        public List<string> RunArguments { get; } = [];
        public List<TimeSpan?> RunTimeouts { get; } = [];
        public TaskCompletionSource OneStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource TwoStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource ThreeStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource FourStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public bool FailFirst { get; init; }
        public string? CustomOutput { get; init; }
        public string? CustomError { get; init; }
        private int _active;
        public int Peak { get; private set; }

        public override async Task<(int code, string output, string error)> RunCommandAsync(string bin, string arg,
            string path, TimeSpan? timeout = null, bool killTimeoutProcess = true,
            IDictionary<string, string?>? environmentVariables = null)
        {
            if (!arg.StartsWith("run ", StringComparison.Ordinal))
                return (0, "NVIDIA NVIDIA-SMI GPU-123 nvidia", string.Empty);
            var start = arg.IndexOf(" -v ", StringComparison.Ordinal) + 4;
            var end = arg.IndexOf(":/app", start, StringComparison.Ordinal);
            var folder = arg[start..end];
            Code.Enqueue(await File.ReadAllTextAsync(Directory.GetFiles(folder).Single(file => Path.GetFileName(file) is "main.sh" or "main.cu")));
            var release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var active = Interlocked.Increment(ref _active);
            int count;
            lock (Started)
            {
                Peak = Math.Max(Peak, active);
                Started.Add(release);
                RunArguments.Add(arg);
                RunTimeouts.Add(timeout);
                count = Started.Count;
            }
            if (count == 1) OneStarted.TrySetResult();
            if (count == 2) TwoStarted.TrySetResult();
            if (count == 3) ThreeStarted.TrySetResult();
            if (count == 4) FourStarted.TrySetResult();
            try
            {
                await release.Task;
                if (FailFirst && count == 1) throw new InvalidOperationException("Execution failed");
                return (0, CustomOutput ?? "done", CustomError ?? string.Empty);
            }
            finally { Interlocked.Decrement(ref _active); }
        }

        public void Dispose()
        {
            foreach (var release in Started) release.TrySetResult();
        }
    }
}
