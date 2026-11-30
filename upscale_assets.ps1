param(
    [ValidateSet("fast", "ai")]
    [string]$Mode = "fast",
    [int]$Scale = 2,
    [string]$Model = "realesr-animevideov3",
    [string]$Gpu = "auto",
    [switch]$IncludeUI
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

# realesrgan-x4plus* models only ship 4x weights
if ($Model -like "realesrgan-x4plus*" -and $Scale -ne 4) {
    Write-Host "Note: $Model only supports 4x scale; setting -Scale 4." -ForegroundColor Yellow
    $Scale = 4
}

# AI mode: portable realesrgan-ncnn-vulkan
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

if (-not (Test-Path $rawDir) -or (Get-ChildItem -Path $rawDir -Directory -ErrorAction SilentlyContinue).Count -lt 130) {
    Write-Host "1/2 Extracting raw RGBA PNG sprites from .pak archives..." -ForegroundColor Cyan
    & $pakTool extract $gfxDir $rawDir
} else {
    Write-Host "1/2 Using already-extracted raw sprites in $rawDir" -ForegroundColor Cyan
}

# Auto-detect a Vulkan GPU that doesn't hit ncnn 2022's vkQueueSubmit -4 bug on Ada Lovelace
$gpuId = $Gpu
if ($gpuId -eq "auto") {
    $probeIn  = Join-Path $env:TEMP "a3_esrgan_probe_in"
    $probeOut = Join-Path $env:TEMP "a3_esrgan_probe_out"
    Remove-Item $probeIn, $probeOut -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path $probeIn, $probeOut | Out-Null
    Get-ChildItem (Join-Path $rawDir "00010000") -Filter "*.png" | Select-Object -First 8 | Copy-Item -Destination $probeIn

    $gpuId = "0"
    foreach ($candidate in @("0", "1", "2")) {
        Remove-Item (Join-Path $probeOut "*") -Force -ErrorAction SilentlyContinue
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $out = & $esrganExe -i $probeIn -o $probeOut -n $Model -s $Scale -g $candidate -j 2:1:2 -f png 2>&1 | Out-String
        $ErrorActionPreference = $prevPref
        $written = (Get-ChildItem $probeOut -Filter "*.png" -ErrorAction SilentlyContinue).Count
        if ($written -eq 8 -and ($out -notmatch "vkQueueSubmit failed")) {
            $gpuId = $candidate
            Write-Host "Selected stable Vulkan GPU index: $gpuId" -ForegroundColor Green
            break
        } else {
            Write-Host "Skipping GPU $candidate (vkQueueSubmit error or unavailable; wrote $written/8)" -ForegroundColor Yellow
        }
    }
    Remove-Item $probeIn, $probeOut -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "2/2 Running Real-ESRGAN ($Model, ${Scale}x, GPU $gpuId)..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $hdDir | Out-Null
$buckets = Get-ChildItem -Path $rawDir -Directory | Sort-Object Name
if (-not $IncludeUI) {
    $buckets = $buckets | Where-Object { $_.Name -ne "00000000" -and $_.Name -ne "00001000" }
    Write-Host "Keeping crisp UI buckets (00000000, 00001000); pass -IncludeUI to AI-upscale UI too." -ForegroundColor DarkGray
}

$idx = 0
foreach ($b in $buckets) {
    $idx++
    $outBucket = Join-Path $hdDir $b.Name
    New-Item -ItemType Directory -Force -Path $outBucket | Out-Null
    Write-Host "[$idx/$($buckets.Count)] Upscaling bucket $($b.Name)..."
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $esrganExe -i $b.FullName -o $outBucket -n $Model -s $Scale -g $gpuId -j 2:1:2 -f png
    $ErrorActionPreference = $prevPref
}

Write-Host "Done! AI-upscaled HD sprites written to: $hdDir" -ForegroundColor Green
