using Aiursoft.CppRunner.Models;
using Aiursoft.CppRunner.Services;
using Aiursoft.CSTools.Tools;
using Microsoft.AspNetCore.Mvc;
using Aiursoft.WebTools.Attributes;

namespace Aiursoft.CppRunner.Controllers;

[Route("{controller}")]
public class RunnerController(
    RunCodeService runCodeService,
    IEnumerable<ILang> langs)
    : ControllerBase
{
    [Route("run")]
    [HttpPost]
    [LimitPerMin(15)]
    [RequestSizeLimit(RunCodeService.MaxSourceCodeLength)]
    public Task<IActionResult> Run([FromQuery] string lang) =>
        langs.TryFindFirst(
            t => string.Equals(t.LangName, lang, StringComparison.CurrentCultureIgnoreCase),
            onFound: async langImplement =>
            {
                if (Request.ContentLength > RunCodeService.MaxSourceCodeLength)
                {
                    return StatusCode(StatusCodes.Status413PayloadTooLarge, new CodeResult
                    {
                        ResultCode = StatusCodes.Status413PayloadTooLarge,
                        Error = $"Source code exceeds the maximum allowed size of {RunCodeService.MaxSourceCodeLength} bytes."
                    });
                }

                string code;
                try
                {
                    code = await new StreamReader(Request.Body).ReadToEndAsync(HttpContext.RequestAborted);
                }
                catch (BadHttpRequestException ex) when (ex.StatusCode == StatusCodes.Status413PayloadTooLarge)
                {
                    return StatusCode(StatusCodes.Status413PayloadTooLarge, new CodeResult
                    {
                        ResultCode = StatusCodes.Status413PayloadTooLarge,
                        Error = $"Source code exceeds the maximum allowed size of {RunCodeService.MaxSourceCodeLength} bytes."
                    });
                }

                var result = await runCodeService.RunCode(code, langImplement, HttpContext.RequestAborted);
                IActionResult response = result.ResultCode switch
                {
                    StatusCodes.Status401Unauthorized => Unauthorized(result),
                    StatusCodes.Status403Forbidden => StatusCode(StatusCodes.Status403Forbidden, result),
                    StatusCodes.Status413PayloadTooLarge => StatusCode(StatusCodes.Status413PayloadTooLarge, result),
                    StatusCodes.Status429TooManyRequests => StatusCode(StatusCodes.Status429TooManyRequests, result),
                    _ => Ok(result)
                };
                return response;
            },
            onNotFound: () => Task.FromResult(NotFound() as IActionResult));
}
