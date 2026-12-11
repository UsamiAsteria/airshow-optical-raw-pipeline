param(
    [string]$PythonExe = "python",
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$CliArgs
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $RepoRoot
$env:AIRSHOW_VRAM_TARGET_UTIL = "0.95"
if (-not $CliArgs -or $CliArgs.Count -eq 0) {
    $CliArgs = @("ui", "--host", "127.0.0.1", "--port", "8765", "--data-dir", (Join-Path $RepoRoot "data"))
}
& $PythonExe -m airshow_pipeline.cli @CliArgs
