using System.ComponentModel;
using System.Text.RegularExpressions;
using Aiursoft.Canon;
using Aiursoft.CSTools.Services;

namespace Aiursoft.CppRunner.Services;

public class HasGpuService(
    CommandService commandService,
    CacheService cacheService,
    ILogger<HasGpuService> logger)
{
    private static readonly Regex CliUuidRegex;

    static HasGpuService()
    {
        CliUuidRegex = new Regex(@"GPU UUID:\s*(GPU-[0-9A-Fa-f\-]+)", RegexOptions.Compiled);
    }

    public async Task<bool> HasNvidiaGpuForDockerWithCache()
    {
        return await cacheService.RunWithCache("HasNvidiaGpuForDocker",
            async () => await HasNvidiaGpuForDocker(),
            cachedMinutes: _ => TimeSpan.FromDays(3));
    }

    private async Task<bool> HasNvidiaGpuForDocker()
    {
        var t1 = LsPciHasNvidia();
        var t2 = NvidiaSmiReady();
        var t3 = HasNvidiaContainerToolkit();
        var t5 = IsDockerRuntimeNvidia();

        await Task.WhenAll(t1, t2, t3, t5);

        var lsPciHasNvidia = t1.Result;
        var nvidiaSmiReady = t2.Result;
        var hasNvidiaContainerToolkit = t3.Result;
        var isDockerRuntimeNvidia = t5.Result;
        var isGpuUuidConsistent = nvidiaSmiReady && hasNvidiaContainerToolkit && await IsGpuUuidConsistent();

        var finalResult =
            (lsPciHasNvidia &&
             nvidiaSmiReady &&
             hasNvidiaContainerToolkit &&
             isGpuUuidConsistent) || isDockerRuntimeNvidia;

        logger.LogInformation(
            "HasNvidiaGpuForDocker: {Result}, because: lspci has NVIDIA: {LsPciHasNvidia}, nvidia-smi is ready: {NvidiaSmiReady}, has nvidia-container-toolkit: {HasNvidiaContainerToolkit}, GPU UUIDs are consistent: {IsGpuUuidConsistent}",
            finalResult, lsPciHasNvidia, nvidiaSmiReady, hasNvidiaContainerToolkit, isGpuUuidConsistent);

        if (!lsPciHasNvidia)
            logger.LogWarning("lspci has no NVIDIA. Can you make sure you have an NVIDIA GPU installed?");

        if (!nvidiaSmiReady)
            logger.LogWarning("nvidia-smi is not ready. Can you make sure NVIDIA drivers are installed and working?");

        if (!hasNvidiaContainerToolkit)
            logger.LogWarning("nvidia-container-toolkit is not installed. Can you make sure it is installed and configured?");

        if (nvidiaSmiReady && hasNvidiaContainerToolkit && !isGpuUuidConsistent)
            logger.LogWarning("GPU UUIDs are not consistent between nvidia-smi and nvidia-container-cli. This may cause issues with GPU access.");

        if (!isDockerRuntimeNvidia)
            logger.LogWarning("Docker runtime is not set to NVIDIA. This may cause issues with GPU access in Docker containers.");

        return finalResult;
    }

    private async Task<bool> LsPciHasNvidia()
    {
        try
        {
            var (code, output, error) = await Run("lspci");
            return code == 0 && string.IsNullOrEmpty(error) && output.Contains("NVIDIA");
        }
        catch
        {
            return false;
        }
    }

    private async Task<bool> NvidiaSmiReady()
    {
        try
        {
            var (code, output, error) = await Run("nvidia-smi");
            return code == 0 && string.IsNullOrEmpty(error) && output.Contains("NVIDIA-SMI");
        }
        catch
        {
            return false;
        }
    }

    private async Task<bool> HasNvidiaContainerToolkit()
    {
        try
        {
            var (code, _, _) = await Run("nvidia-container-cli", "info");
            return code == 0;
        }
        catch
        {
            return false;
        }
    }

    private async Task<string> GetGpuUuidFromNvidiaSmi()
    {
        var (code, output, _) = await Run("nvidia-smi", "--query-gpu=uuid --format=csv,noheader");

        if (code != 0)
            throw new InvalidOperationException($"nvidia-smi exited with code {code}");

        return output
                   .Split('\n', StringSplitOptions.RemoveEmptyEntries)
                   .Select(line => line.Trim())
                   .FirstOrDefault()
               ?? throw new InvalidOperationException("Failed to read GPU UUID from nvidia-smi output");
    }

    private async Task<string> GetGpuUuidFromNvidiaContainerCli()
    {
        var (code, output, _) = await Run("nvidia-container-cli", "info");

        if (code != 0)
            throw new InvalidOperationException($"nvidia-container-cli exited with code {code}");

        foreach (var line in output.Split('\n'))
        {
            var m = CliUuidRegex.Match(line);
            if (m.Success)
                return m.Groups[1].Value;
        }

        throw new InvalidOperationException("Cannot find GPU UUID in nvidia-container-cli output");
    }

    private async Task<bool> IsGpuUuidConsistent()
    {
        try
        {
            var t1 = GetGpuUuidFromNvidiaSmi();
            var t2 = GetGpuUuidFromNvidiaContainerCli();
            await Task.WhenAll(t1, t2);

            return string.Equals(t1.Result, t2.Result, StringComparison.OrdinalIgnoreCase);
        }
        catch (Win32Exception ex)
        {
            logger.LogDebug(ex, "Skipping GPU UUID consistency check because NVIDIA CLI tools are not installed.");
            return false;
        }
        catch (Exception ex)
        {
            logger.LogWarning(ex, "Failed to check GPU UUID consistency.");
            return false;
        }
    }

    private async Task<bool> IsDockerRuntimeNvidia()
    {
        try
        {
            var (code, output, error) = await Run("docker", "info --format '{{.DefaultRuntime}}'");
            return code == 0 && string.IsNullOrEmpty(error) && output.Contains("nvidia");
        }
        catch
        {
            return false;
        }
    }

    private Task<(int code, string output, string error)> Run(string bin, string arg = "")
    {
        return commandService.RunCommandAsync(bin, arg, Directory.GetCurrentDirectory());
    }
}
