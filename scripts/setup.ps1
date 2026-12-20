# One-time setup on Windows (PowerShell). From the repo folder run:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    # winget installs ffmpeg under %LOCALAPPDATA%\Microsoft\WinGet, and the PATH can lag behind
    $wg = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet"
    $exe = Get-ChildItem -Path (Join-Path $wg "Links\ffmpeg.exe"), (Join-Path $wg "Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe") `
        -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($exe) {
        $env:Path = "$($exe.DirectoryName);$env:Path"   # this window only; the tool finds it by itself
        Write-Host "found ffmpeg: $($exe.FullName)"
    } else {
        Write-Host "ffmpeg is missing. Install it with:  winget install Gyan.FFmpeg"
        Write-Host "then close this window, open a new PowerShell and run this script again."
        exit 1
    }
}

# Prefer Python 3.12 or 3.11 through the py launcher (MediaPipe has wheels for them)
$pyExe = $null; $pyArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($v in @("3.12", "3.11", "3.10")) {
        & py "-$v" -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { $pyExe = "py"; $pyArgs = @("-$v"); break }
    }
}
if (-not $pyExe) {
    if (Get-Command python -ErrorAction SilentlyContinue) { $pyExe = "python" }
    else { Write-Host "Python is missing. Install it with:  winget install Python.Python.3.12"; exit 1 }
}
Write-Host "using: $pyExe $pyArgs"
& $pyExe @pyArgs -m venv .venv
$vpy = ".\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip -q
& $vpy -m pip install -r requirements.txt -q
& $vpy -c "from talkinghead.landmarks import ensure_model; print('face model:', ensure_model())"
& $vpy -m talkinghead.selftest
Write-Host ""
Write-Host "Ready. Next:  .\.venv\Scripts\Activate.ps1"
