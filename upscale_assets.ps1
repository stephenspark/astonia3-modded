param(
    [ValidateSet("fast", "ai")]
    [string]$Mode = "fast",
    [int]$Scale = 2,
    [string]$Model = "realesrgan-x4plus-anime"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pakTool = Join-Path $root "Astonia_3_Client\moac\pak_tool.exe"
$gfxDir  = Join-Path $root "Astonia_3_Client\gfx"
$rawDir  = Join-Path $root "Astonia_3_Client\gfx_raw"
$hdDir   = Join-Path $root "Astonia_3_Client\gfx_hd"

if (-not (Test-Path $pakTool)) {
    Write-Host "Building client + pak_tool first..." -ForegroundColor Cyan
    & (Join-Path $root "build_client.bat")
}

if ($Mode -eq "fast") {
    Write-Host "Running built-in 2x edge-aware HD upscaler on all .pak sprites..." -ForegroundColor Green
    & $pakTool upscale2x $gfxDir $hdDir
    Write-Host "Done! HD sprites written to: $hdDir" -ForegroundColor Green
    exit 0
}

# AI mode: portable realesrgan-ncnn-vulkan on Vulkan GPU (e.g. RTX 4080)
$esrganDir = Join-Path $root "tools\realesrgan"
$esrganExe = Join-Path $esrganDir "realesrgan-ncnn-vulkan.exe"

if (-not (Test-Path $esrganExe)) {
    New-Item -ItemType Directory -Force -Path $esrganDir | Out-Null
    $zipPath = Join-Path $esrganDir "realesrgan.zip"
    $url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip"
    Write-Host "Downloading portable realesrgan-ncnn-vulkan..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $url -OutFile $zipPath
    Expand-Archive -Path $zipPath -DestinationPath $esrganDir -Force
    Remove-Item $zipPath -Force
}

Write-Host "1/2 Extracting raw RGBA PNG sprites from .pak archives..." -ForegroundColor Cyan
& $pakTool extract $gfxDir $rawDir

Write-Host "2/2 Running Real-ESRGAN ($Model, ${Scale}x) on Vulkan GPU..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $hdDir | Out-Null
$buckets = Get-ChildItem -Path $rawDir -Directory | Sort-Object Name
$idx = 0
foreach ($b in $buckets) {
    $idx++
    $outBucket = Join-Path $hdDir $b.Name
    New-Item -ItemType Directory -Force -Path $outBucket | Out-Null
    Write-Host "[$idx/$($buckets.Count)] Upscaling bucket $($b.Name)..."
    & $esrganExe -i $b.FullName -o $outBucket -n $Model -s $Scale -f png
}

Write-Host "Done! AI-upscaled HD sprites written to: $hdDir" -ForegroundColor Green
