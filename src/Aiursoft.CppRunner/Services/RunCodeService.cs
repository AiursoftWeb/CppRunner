using System.Security.Claims;
using System.Text.RegularExpressions;
using Aiursoft.Canon;
using Aiursoft.CppRunner.Authorization;
using Aiursoft.CSTools.Services;
using Aiursoft.CppRunner.Models;
using Microsoft.Extensions.Localization;

namespace Aiursoft.CppRunner.Services;

public class RunCodeService(
    IConfiguration configuration,
    HasGpuService hasGpuService,
    ILogger<RunCodeService> logger,
    CommandService commandService,
    CanonQueue queue,
    IDockerImageClient images,
    IRuntimeImageWarmupScheduler warmupScheduler,
    IHostApplicationLifetime lifetime,
    IStringLocalizer<RunCodeService> localizer,
    ExecutionQueue executionQueue,
    IHttpContextAccessor httpContextAccessor)
{
    public const int MaxSourceCodeLength = 256 * 1024;
    public const int MaxOutputLength = 64 * 1024;
    public const string DefaultGpuDevice = "0";
    public static readonly TimeSpan DefaultCpuTimeout = TimeSpan.FromSeconds(30);
    public static readonly TimeSpan DefaultGpuTimeout = TimeSpan.FromSeconds(15);

    private static readonly Regex ValidGpuDeviceRegex =
        new(@"^(\d+|GPU-[0-9A-Fa-f-]+)$", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private readonly string _tempFolder =
        string.IsNullOrWhiteSpace(configuration["CodeRunner:BuildsPath"])
            ? Path.Combine(Path.GetTempPath(), "cpprunner", "builds")
            : configuration["CodeRunner:BuildsPath"]!;

    private readonly string? _prefix = configuration["DockerImageSettings:Prefix"];
    private readonly string _gpuDevice = ResolveGpuDevice(configuration);
    private readonly TimeSpan _gpuTimeout = ResolveGpuTimeout(configuration);

    public async Task<CodeResult> RunCode(string code, ILang lang, CancellationToken cancellationToken = default)
    {
        if (lang.NeedGpu)
        {
            var user = httpContextAccessor.HttpContext?.User;
            if (user?.Identity?.IsAuthenticated != true)
            {
                return new CodeResult
                {
                    ResultCode = StatusCodes.Status401Unauthorized,
                    Error = localizer["Sign in to run code that requires a GPU."].Value
                };
            }

            if (!user.HasClaim(AppPermissions.Type, AppPermissionNames.CanRunGpuCode))
            {
                return new CodeResult
                {
                    ResultCode = StatusCodes.Status403Forbidden,
                    Error = localizer["You do not have permission to run code that requires a GPU."].Value
                };
            }
        }

        if (code.Length > MaxSourceCodeLength)
        {
            return new CodeResult
            {
                ResultCode = StatusCodes.Status413PayloadTooLarge,
                Error = localizer["Source code exceeds the maximum allowed size of {0} bytes.", MaxSourceCodeLength].Value
            };
        }

        if (lang.NeedGpu)
        {
            var user = httpContextAccessor.HttpContext?.User;
            var userKey = user?.FindFirstValue(ClaimTypes.NameIdentifier)
                          ?? user?.Identity?.Name
                          ?? "authenticated";
            if (!executionQueue.TryConsumeGpuRateLimit(userKey))
            {
                return new CodeResult
                {
                    ResultCode = StatusCodes.Status429TooManyRequests,
                    Error = localizer["GPU execution rate limit exceeded. Maximum {0} runs per minute.", executionQueue.GpuMaxRunsPerMinute].Value
                };
            }
        }

        using var linkedCancellation = CancellationTokenSource.CreateLinkedTokenSource(
            cancellationToken, httpContextAccessor.HttpContext?.RequestAborted ?? CancellationToken.None,
            lifetime.ApplicationStopping);
        using var lease = await executionQueue.AcquireAsync(lang.NeedGpu, linkedCancellation.Token);
        linkedCancellation.Token.ThrowIfCancellationRequested();
        if (!lease.IsAcquired)
        {
            throw new InvalidOperationException("The execution queue is unavailable.");
        }
        var hasGpu = lang.NeedGpu && await hasGpuService.HasNvidiaGpuForDockerWithCache();
        var needGpu = lang.NeedGpu;
        if (needGpu && !hasGpu)
        {
            logger.LogWarning("Requested to run code with GPU, but no GPU is available.");
            return new CodeResult
            {
                ResultCode = 1,
                Output = "No GPU available!",
                Error = "No GPU available!"
            };
        }

        var image = lang.GetDockerImagePullEndpoint(_prefix);
        if (!await images.IsAvailableAsync(image, linkedCancellation.Token))
        {
            warmupScheduler.TryEnqueueWarmup(image);
            var message = localizer["The runtime image for {0} is not ready. Please retry after image warmup completes.", lang.LangDisplayName].Value;
            return new CodeResult { ResultCode = 75, Output = message, Error = message };
        }

        var buildId = Guid.NewGuid().ToString("N");
        var folder = Path.Combine(_tempFolder, buildId);
        Directory.CreateDirectory(folder);
        EnsureWorldReadableDirectory(folder);

        logger.LogInformation("Build ID: {BuildId}", buildId);
        var sourceFile = Path.Combine(folder, lang.EntryFileName);
        await File.WriteAllTextAsync(sourceFile, code);
        EnsureWorldReadableFile(sourceFile);

        foreach (var otherFile in lang.OtherFiles)
        {
            logger.LogInformation("Writing file {FileName} to {Folder}", otherFile.Key, folder);
            var otherPath = Path.Combine(folder, otherFile.Key);
            await File.WriteAllTextAsync(otherPath, otherFile.Value);
            EnsureWorldReadableFile(otherPath);
        }

        try
        {
            var tmpfsSize = lang.NeedGpu ? "256m" : "128m";
            var cpuLimit = lang.NeedGpu ? "4" : "2";
            var memoryLimit = lang.NeedGpu ? "2g" : "512m";
            var securityOptions =
                "--user 65534:65534 " +
                "--cap-drop=ALL " +
                "--security-opt=no-new-privileges:true " +
                "--read-only " +
                $"--tmpfs /tmp:rw,exec,nosuid,nodev,size={tmpfsSize},mode=1777 " +
                "--pids-limit=256 " +
                "--ulimit nofile=1024:1024 " +
                "--log-driver=none " +
                "-w /tmp " +
                "-e HOME=/tmp " +
                "-e DOTNET_CLI_HOME=/tmp " +
                "-e DOTNET_CLI_TELEMETRY_OPTOUT=1 " +
                "-e DOTNET_NOLOGO=1";
            var resourceOptions = lang.NeedGpu
                ? $"--gpus device={_gpuDevice},capabilities=compute -e NVIDIA_VISIBLE_DEVICES={_gpuDevice} -e NVIDIA_DRIVER_CAPABILITIES=compute --cpus={cpuLimit} --memory={memoryLimit} --memory-swap={memoryLimit}"
                : $"-e NVIDIA_VISIBLE_DEVICES=void --cpus={cpuLimit} --memory={memoryLimit} --memory-swap={memoryLimit}";
            var command =
                $"run --pull=never --rm --name {buildId} {securityOptions} {resourceOptions} --network none -v {folder}:/app:ro {image} sh -c \"{lang.RunCommand}\"";
            var (resultCode, output, error) = await commandService.RunCommandAsync(
                bin: "docker",
                arg: command,
                path: _tempFolder,
                timeout: lang.NeedGpu ? _gpuTimeout : DefaultCpuTimeout,
                killTimeoutProcess: true);
            logger.LogInformation("{Build} Code: {Code}", buildId, resultCode);

            return new CodeResult
            {
                ResultCode = resultCode,
                Output = TruncateOutput(output),
                Error = TruncateOutput(error)
            };
        }
        catch (TimeoutException e)
        {
            logger.LogError(e, "Timeout with build {Build}", buildId);
            return new CodeResult
            {
                ResultCode = 124,
                Output = "Timeout!",
                Error = e.Message
            };
        }
        finally
        {
            // Kill and remove the container.
            logger.LogInformation("Killing container {Build}", buildId);
            _ = await commandService.RunCommandAsync(
                bin: "docker",
                arg: $"kill {buildId}",
                path: _tempFolder,
                timeout: TimeSpan.FromSeconds(10));

            logger.LogInformation("Removing container {Build}", buildId);
            _ = await commandService.RunCommandAsync(
                bin: "docker",
                arg: $"rm -f {buildId}",
                path: _tempFolder,
                timeout: TimeSpan.FromSeconds(10));

            logger.LogInformation("Removing folder {Build}", buildId);
            queue.QueueNew(() =>
            {
                CSTools.Tools.FolderDeleter.DeleteByForce(folder);
                return Task.CompletedTask;
            });
        }
    }

    private static string ResolveGpuDevice(IConfiguration configuration)
    {
        var configured = configuration["CodeRunner:GpuDevice"]?.Trim();
        if (string.IsNullOrEmpty(configured))
        {
            return DefaultGpuDevice;
        }

        if (!ValidGpuDeviceRegex.IsMatch(configured))
        {
            throw new InvalidOperationException(
                $"Invalid CodeRunner:GpuDevice value '{configured}'. Must be a single GPU index (e.g. '0') or GPU UUID (e.g. 'GPU-...').");
        }

        return configured;
    }

    private static TimeSpan ResolveGpuTimeout(IConfiguration configuration)
    {
        var raw = configuration["CodeRunner:GpuTimeoutSeconds"];
        if (int.TryParse(raw, out var seconds) && seconds > 0)
        {
            return TimeSpan.FromSeconds(Math.Clamp(seconds, 1, 60));
        }

        return DefaultGpuTimeout;
    }

    private static string TruncateOutput(string value)
    {
        if (string.IsNullOrEmpty(value) || value.Length <= MaxOutputLength)
        {
            return value;
        }

        return value[..MaxOutputLength] + "\n... [output truncated]";
    }

    private static void EnsureWorldReadableDirectory(string path)
    {
        if (OperatingSystem.IsLinux())
        {
            File.SetUnixFileMode(
                path,
                UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute |
                UnixFileMode.GroupRead | UnixFileMode.GroupExecute |
                UnixFileMode.OtherRead | UnixFileMode.OtherExecute);
        }
    }

    private static void EnsureWorldReadableFile(string path)
    {
        if (OperatingSystem.IsLinux())
        {
            File.SetUnixFileMode(
                path,
                UnixFileMode.UserRead | UnixFileMode.UserWrite |
                UnixFileMode.GroupRead |
                UnixFileMode.OtherRead);
        }
    }
}
