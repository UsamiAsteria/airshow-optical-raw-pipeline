param(
    [ValidateSet("cuda", "rocm", "intel")]
    [string]$Vendor = "cuda",
    [switch]$WithWheelhouse
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path "dist" | Out-Null

$Map = @{
    cuda  = @{ df = "Dockerfile";       req = "requirements-cuda.txt"; tag = "airshow-optical-pipeline:v10-cuda" }
    rocm  = @{ df = "Dockerfile.rocm";  req = "requirements-rocm.txt"; tag = "airshow-optical-pipeline:v10-rocm" }
    intel = @{ df = "Dockerfile.intel"; req = "requirements-core.txt"; tag = "airshow-optical-pipeline:v10-intel" }
}
$Cfg = $Map[$Vendor]
$OutTar = "dist\airshow-optical-pipeline-v10-$Vendor-linux-amd64.tar"

if ($WithWheelhouse) {
    Write-Host ">>> Downloading offline Python wheels ($($Cfg.req)) into .\wheelhouse ..."
    if (Test-Path "wheelhouse") { Remove-Item -Recurse -Force "wheelhouse" }
    New-Item -ItemType Directory -Force -Path "wheelhouse" | Out-Null
    python -m pip download --dest wheelhouse -r $Cfg.req
    docker build -f $Cfg.df --build-arg OFFLINE_WHEELS=1 -t $Cfg.tag .
    Remove-Item -Recurse -Force "wheelhouse"
} else {
    Write-Host ">>> Building ultra-slim $Vendor Docker image $($Cfg.tag) ($($Cfg.df)) ..."
    docker build -f $Cfg.df -t $Cfg.tag .
}

Write-Host ">>> Saving portable offline Docker image -> $OutTar ..."
docker save -o $OutTar $Cfg.tag
Get-Item $OutTar | Select-Object FullName, @{N="SizeMB";E={[math]::Round($_.Length/1MB,1)}}
Write-Host ">>> DONE! Copy $OutTar to any air-gapped host and run scripts\load_and_run_offline.ps1 (or .sh)."
