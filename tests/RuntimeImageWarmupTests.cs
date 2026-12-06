using System.Collections.Concurrent;
using Aiursoft.Canon;
using Aiursoft.Canon.TaskQueue;
using Aiursoft.CppRunner.Configuration;
using Aiursoft.CppRunner.Lang;
using Aiursoft.CppRunner.Services;
using Aiursoft.CppRunner.Services.BackgroundJobs;
using Aiursoft.CSTools.Services;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;

namespace Aiursoft.CppRunner.Tests;

[TestClass]
public class RuntimeImageWarmupTests
{
    [TestMethod]
    public async Task CachedImagesDoNotRequireRegistryAuthentication()
    {
        var images = new ImageClient();
        images.Cached.Add("gcc:15.2.0");
        using var lifetime = new Lifetime();
        await Create(images, lifetime, new DockerImageSettings { RequireAuthentication = true }, new CLang()).ExecuteAsync();
        Assert.IsEmpty(images.Pulled);
        Assert.AreEqual(0, images.Inspections);
    }

    [TestMethod]
    public async Task CanonicalAliasesAreInspectedWithoutPulling()
    {
        var images = new ImageClient { Available = true };
        using var lifetime = new Lifetime();
        await Create(images, lifetime, new DockerImageSettings { RequireAuthentication = true }, new CLang()).ExecuteAsync();
        Assert.IsEmpty(images.Pulled);
        Assert.AreEqual(1, images.Inspections);
    }

    [TestMethod]
    public async Task TagsAreMatchedExactlyAndSharedImagesArePreparedOnce()
    {
        var images = new ImageClient();
        images.Cached.Add("gcc:15.2.0-extra");
        using var lifetime = new Lifetime();
        await Create(images, lifetime, new DockerImageSettings(), new CLang(), new CLang()).ExecuteAsync();
        CollectionAssert.AreEqual(new[] { "gcc:15.2.0" }, images.Pulled.ToArray());
    }

    [TestMethod]
    public async Task FailedImageDoesNotPreventOtherLanguagesAndManualRetrySkipsSuccesses()
    {
        var images = new ImageClient { FailImage = "bad:1" };
        using var lifetime = new Lifetime();
        var job = Create(images, lifetime, new DockerImageSettings(), new Language("bad:1"), new Language("good:1"));
        await Assert.ThrowsExactlyAsync<InvalidOperationException>(() => job.ExecuteAsync());
        CollectionAssert.AreEquivalent(new[] { "bad:1", "good:1" }, images.Pulled.ToArray());
        images.FailImage = null;
        await job.ExecuteAsync();
        Assert.AreEqual(1, images.Pulled.Count(image => image == "good:1"));
        Assert.AreEqual(2, images.Pulled.Count(image => image == "bad:1"));
    }

    [TestMethod]
    public async Task SlowPullsAreLimitedToTwoAndShutdownCancelsThem()
    {
        var images = new ImageClient { Block = true };
        using var lifetime = new Lifetime();
        var task = Create(images, lifetime, new DockerImageSettings(),
            new Language("one:1"), new Language("two:1"), new Language("three:1")).ExecuteAsync();
        await images.TwoStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.AreEqual(2, images.Pulled.Count);
        lifetime.StopApplication();
        await Assert.ThrowsAsync<OperationCanceledException>(() => task);
        Assert.AreEqual(2, images.Pulled.Count);
    }

    [TestMethod]
    public async Task AlreadyStoppingDoesNotStartPreparation()
    {
        var images = new ImageClient();
        using var lifetime = new Lifetime();
        lifetime.StopApplication();
        await Assert.ThrowsAsync<OperationCanceledException>(() =>
            Create(images, lifetime, new DockerImageSettings(), new CLang()).ExecuteAsync());
        Assert.IsEmpty(images.Pulled);
    }

    [TestMethod]
    [DataRow("gcc:15.2.0", "hub.aiursoft.com", "hub.aiursoft.com/gcc:15.2.0")]
    [DataRow("gcc:15.2.0", "hub.aiursoft.com/", "hub.aiursoft.com/gcc:15.2.0")]
    [DataRow("gcc:15.2.0", "hub.aiursoft.com/public_mirror/", "hub.aiursoft.com/public_mirror/gcc:15.2.0")]
    [DataRow("frolvlad/alpine-gxx:latest", "hub.aiursoft.com", "hub.aiursoft.com/frolvlad/alpine-gxx:latest")]
    [DataRow("rigetti/lisp", "hub.aiursoft.com/", "hub.aiursoft.com/rigetti/lisp")]
    [DataRow("imolein/lua:5.4", "hub.aiursoft.com", "hub.aiursoft.com/imolein/lua:5.4")]
    [DataRow("vminnovations/typescript-sdk:16-latest", "hub.aiursoft.com", "hub.aiursoft.com/vminnovations/typescript-sdk:16-latest")]
    [DataRow("pytorch/pytorch:2.7.0-cuda12.6-cudnn9-devel", "hub.aiursoft.com", "hub.aiursoft.com/pytorch/pytorch:2.7.0-cuda12.6-cudnn9-devel")]
    [DataRow("mcr.microsoft.com/dotnet/sdk:7.0", "hub.aiursoft.com", "mcr.microsoft.com/dotnet/sdk:7.0")]
    [DataRow("mcr.microsoft.com/powershell:7.5-ubuntu-24.04", "hub.aiursoft.com", "mcr.microsoft.com/powershell:7.5-ubuntu-24.04")]
    [DataRow("hub.aiursoft.com/aiursoft/internalimages/nvidia", "hub.aiursoft.com", "hub.aiursoft.com/aiursoft/internalimages/nvidia")]
    [DataRow("docker.io/library/ubuntu:25.10", "hub.aiursoft.com", "docker.io/library/ubuntu:25.10")]
    [DataRow("localhost:5000/custom/app:1.0", "hub.aiursoft.com", "localhost:5000/custom/app:1.0")]
    [DataRow("localhost/custom/app:1.0", "hub.aiursoft.com", "localhost/custom/app:1.0")]
    [DataRow("frolvlad/alpine-gxx:latest", null, "frolvlad/alpine-gxx:latest")]
    [DataRow("frolvlad/alpine-gxx:latest", "", "frolvlad/alpine-gxx:latest")]
    [DataRow("frolvlad/alpine-gxx:latest", "   ", "frolvlad/alpine-gxx:latest")]
    [DataRow("frolvlad/alpine-gxx:latest", "///", "frolvlad/alpine-gxx:latest")]
    public void PullEndpointPrefixesDockerHubImagesAndSkipsExplicitRegistries(
        string dockerImage,
        string? prefix,
        string expected)
    {
        var language = new Language(dockerImage);
        Assert.AreEqual(expected, language.GetDockerImagePullEndpoint(prefix));
    }

    [TestMethod]
    public void BuiltInLanguagesResolveExpectedEndpointsWithInternalRegistryPrefix()
    {
        const string prefix = "hub.aiursoft.com";
        Assert.AreEqual("hub.aiursoft.com/frolvlad/alpine-gxx:latest", new CppLang().GetDockerImagePullEndpoint(prefix));
        Assert.AreEqual("hub.aiursoft.com/rigetti/lisp", new LispLang().GetDockerImagePullEndpoint(prefix));
        Assert.AreEqual("hub.aiursoft.com/imolein/lua:5.4", new LuaLang().GetDockerImagePullEndpoint(prefix));
        Assert.AreEqual("hub.aiursoft.com/vminnovations/typescript-sdk:16-latest", new TypeScriptLang().GetDockerImagePullEndpoint(prefix));
        Assert.AreEqual("hub.aiursoft.com/pytorch/pytorch:2.7.0-cuda12.6-cudnn9-devel", new PythonWithPytorch().GetDockerImagePullEndpoint(prefix));
        Assert.AreEqual("mcr.microsoft.com/dotnet/sdk:7.0", new CSharpLang().GetDockerImagePullEndpoint(prefix));
        Assert.AreEqual("mcr.microsoft.com/powershell:7.5-ubuntu-24.04", new PowerShellLang().GetDockerImagePullEndpoint(prefix));
        Assert.AreEqual("hub.aiursoft.com/aiursoft/internalimages/nvidia", new CudaLang().GetDockerImagePullEndpoint(prefix));
    }

    [TestMethod]
    public void SchedulerEnqueuesWarmupAndSkipsWhilePending()
    {
        var queue = new ServiceTaskQueue();
        var time = new FakeTimeProvider(new DateTimeOffset(2026, 12, 6, 12, 0, 0, TimeSpan.Zero));
        var scheduler = new RuntimeImageWarmupScheduler(
            queue,
            NullLogger<RuntimeImageWarmupScheduler>.Instance,
            time,
            TimeSpan.FromMinutes(5));

        Assert.IsTrue(scheduler.TryEnqueueWarmup("hub.aiursoft.com/frolvlad/alpine-gxx:latest"));
        Assert.IsFalse(scheduler.TryEnqueueWarmup("hub.aiursoft.com/frolvlad/alpine-gxx:latest"));

        time.Advance(TimeSpan.FromMinutes(10));
        Assert.IsFalse(scheduler.TryEnqueueWarmup("hub.aiursoft.com/gcc:15.2.0"));

        var pending = queue.GetPendingTasks().ToList();
        Assert.HasCount(1, pending);
        Assert.AreEqual(nameof(RuntimeImageWarmupJob), pending[0].QueueName);
        Assert.AreEqual(typeof(RuntimeImageWarmupJob), pending[0].ServiceType);
        StringAssert.Contains(pending[0].TaskName, "hub.aiursoft.com/frolvlad/alpine-gxx:latest");
    }

    [TestMethod]
    public void SchedulerDebouncesDuringCooldownAndAllowsRetryAfterCooldown()
    {
        var queue = new ServiceTaskQueue();
        var time = new FakeTimeProvider(new DateTimeOffset(2026, 12, 6, 12, 0, 0, TimeSpan.Zero));
        var scheduler = new RuntimeImageWarmupScheduler(
            queue,
            NullLogger<RuntimeImageWarmupScheduler>.Instance,
            time,
            TimeSpan.FromMinutes(5));

        Assert.IsTrue(scheduler.TryEnqueueWarmup("hub.aiursoft.com/frolvlad/alpine-gxx:latest"));
        var firstTask = queue.GetPendingTasks().Single();
        Assert.IsTrue(queue.CancelTask(firstTask.TaskId));

        time.Advance(TimeSpan.FromMinutes(4));
        Assert.IsFalse(scheduler.TryEnqueueWarmup("hub.aiursoft.com/frolvlad/alpine-gxx:latest"));
        Assert.IsEmpty(queue.GetPendingTasks());

        time.Advance(TimeSpan.FromMinutes(1));
        Assert.IsTrue(scheduler.TryEnqueueWarmup("hub.aiursoft.com/frolvlad/alpine-gxx:latest"));
        Assert.HasCount(1, queue.GetPendingTasks().ToList());
    }

    [TestMethod]
    public void SchedulerSkipsWithoutConsumingCooldownWhenExternalWarmupIsQueued()
    {
        var queue = new ServiceTaskQueue();
        var time = new FakeTimeProvider(new DateTimeOffset(2026, 12, 6, 12, 0, 0, TimeSpan.Zero));
        var scheduler = new RuntimeImageWarmupScheduler(
            queue,
            NullLogger<RuntimeImageWarmupScheduler>.Instance,
            time,
            TimeSpan.FromMinutes(5));

        var externalTaskId = queue.QueueWithDependency<RuntimeImageWarmupJob>(job => job.ExecuteAsync());
        Assert.IsFalse(scheduler.TryEnqueueWarmup("hub.aiursoft.com/gcc:15.2.0"));

        Assert.IsTrue(queue.CancelTask(externalTaskId));
        Assert.IsTrue(scheduler.TryEnqueueWarmup("hub.aiursoft.com/gcc:15.2.0"));
        Assert.HasCount(1, queue.GetPendingTasks().ToList());
    }

    [TestMethod]
    public async Task SchedulerConcurrentTriggersEnqueueOnlyOnce()
    {
        var queue = new ServiceTaskQueue();
        var time = new FakeTimeProvider(new DateTimeOffset(2026, 12, 6, 12, 0, 0, TimeSpan.Zero));
        var scheduler = new RuntimeImageWarmupScheduler(
            queue,
            NullLogger<RuntimeImageWarmupScheduler>.Instance,
            time,
            TimeSpan.FromMinutes(5));

        var results = await Task.WhenAll(
            Enumerable.Range(0, 16)
                .Select(i => Task.Run(() => scheduler.TryEnqueueWarmup($"hub.aiursoft.com/image:{i}"))));

        Assert.AreEqual(1, results.Count(enqueued => enqueued));
        Assert.HasCount(1, queue.GetPendingTasks().ToList());
    }

    private static RuntimeImageWarmupJob Create(ImageClient images, Lifetime lifetime,
        DockerImageSettings settings, params ILang[] languages)
    {
        var gpu = new HasGpuService(new CommandService(),
            new CacheService(new Microsoft.Extensions.Caching.Memory.MemoryCache(new Microsoft.Extensions.Caching.Memory.MemoryCacheOptions()),
                NullLogger<CacheService>.Instance), NullLogger<HasGpuService>.Instance);
        return new RuntimeImageWarmupJob(images, languages, gpu,
            new DockerRegistryLoginService(NullLogger<DockerRegistryLoginService>.Instance),
            Options.Create(settings), lifetime, NullLogger<RuntimeImageWarmupJob>.Instance);
    }

    internal sealed class ImageClient : IDockerImageClient
    {
        public HashSet<string> Cached { get; } = new(StringComparer.Ordinal);
        public ConcurrentBag<string> Pulled { get; } = [];
        public ConcurrentDictionary<string, bool> Prepared { get; } = new();
        public TaskCompletionSource TwoStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public bool Available { get; init; }
        public bool Block { get; init; }
        public string? FailImage { get; set; }
        public int Inspections;

        public Task<HashSet<string>> ListCachedAsync(CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            return Task.FromResult(Cached.Concat(Prepared.Keys).ToHashSet(StringComparer.Ordinal));
        }

        public Task<bool> IsAvailableAsync(string image, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Interlocked.Increment(ref Inspections);
            return Task.FromResult(Available || Cached.Contains(image) || Prepared.ContainsKey(image));
        }

        public async Task PullAsync(string image, CancellationToken cancellationToken)
        {
            Pulled.Add(image);
            if (Pulled.Count == 2) TwoStarted.TrySetResult();
            if (Block) await Task.Delay(Timeout.Infinite, cancellationToken);
            if (image == FailImage) throw new InvalidOperationException("Registry unavailable for this image.");
            Prepared[image] = true;
        }
    }

    internal sealed class WarmupScheduler : IRuntimeImageWarmupScheduler
    {
        public ConcurrentQueue<string> Reasons { get; } = new();

        public bool TryEnqueueWarmup(string reason)
        {
            Reasons.Enqueue(reason);
            return true;
        }
    }

    internal sealed class Lifetime : IHostApplicationLifetime, IDisposable
    {
        private readonly CancellationTokenSource _stopping = new();
        public CancellationToken ApplicationStarted => CancellationToken.None;
        public CancellationToken ApplicationStopping => _stopping.Token;
        public CancellationToken ApplicationStopped => CancellationToken.None;
        public void StopApplication() => _stopping.Cancel();
        public void Dispose() => _stopping.Dispose();
    }

    private sealed class FakeTimeProvider(DateTimeOffset utcNow) : TimeProvider
    {
        private DateTimeOffset _utcNow = utcNow;

        public override DateTimeOffset GetUtcNow() => _utcNow;

        public void Advance(TimeSpan delta) => _utcNow += delta;
    }

    private sealed class Language(string image) : ILang
    {
        public string LangDisplayName => "Test language";
        public string LangName => "test";
        public string LangExtension => "txt";
        public string DefaultCode => "";
        public string EntryFileName => "main.txt";
        public string DockerImage => image;
        public string RunCommand => "true";
        public bool NeedGpu => false;
        public Dictionary<string, string> OtherFiles => [];
    }
}
