param(
    [string]$TarPath = "dist\airshow-optical-pipeline-v10-cuda-linux-amd64.tar",
    [string]$RawInputDir = (Join-Path (Get-Location) "data\input"),
    [string]$WorkDir = (Join-Path (Get-Location) "data\work"),
    [string]$OutputDir = (Join-Path (Get-Location) "data\output"),
    [int]$Port = 8765,
    [ValidateSet("cuda", "rocm", "intel", "cpu")]
    [string]$Vendor = "cuda"
)
$ErrorActionPreference = "Stop"
if (Test-Path $TarPath) {
    Write-Host ">>> Loading offline Docker image from $TarPath (ZERO internet required)..."
    docker load -i $TarPath
}
New-Item -ItemType Directory -Force -Path $RawInputDir, $WorkDir, $OutputDir | Out-Null
$Tag = "airshow-optical-pipeline:v10-$Vendor"
$GpuFlags = @()
if ($Vendor -eq "cuda") { $GpuFlags = @("--gpus", "all", "-e", "AIRSHOW_BACKEND=cuda", "-e", "AIRSHOW_VRAM_TARGET_UTIL=0.95") }
elseif ($Vendor -eq "intel") { $GpuFlags = @("-e", "AIRSHOW_BACKEND=auto") }
else { $GpuFlags = @("-e", "AIRSHOW_BACKEND=cpu") }

Write-Host ">>> Starting Airshow Optical RAW Pipeline v10 ($Vendor) -> http://localhost:$Port"
docker run --rm -it --ipc=host @GpuFlags `
  -p "${Port}:8765" `
  -v "${RawInputDir}:/data/input" `
  -v "${WorkDir}:/data/work" `
  -v "${OutputDir}:/data/output" `
  $Tag `
  ui --host 0.0.0.0 --port 8765 --data-dir /data
