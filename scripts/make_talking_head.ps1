# Photo + voice-over -> output\talking_head.mp4 (preview first, then the full video).
#   powershell -ExecutionPolicy Bypass -File scripts\make_talking_head.ps1 input\me.jpg input\voice.mp3 [output] [more options]
param(
    [Parameter(Mandatory = $true)][string]$Photo,
    [Parameter(Mandatory = $true)][string]$Audio,
    [string]$Out = "output",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Options
)
$ErrorActionPreference = "Stop"
$root = Join-Path $PSScriptRoot ".."
$vpy = Join-Path $root ".venv\Scripts\python.exe"
Push-Location $root
try {
    & $vpy -m talkinghead.make --photo $Photo --audio $Audio --out $Out --preview @Options
    Write-Host "preview: $Out\preview.jpg   key points: $Out\keypoints.png"
    & $vpy -m talkinghead.make --photo $Photo --audio $Audio --out $Out --keypoints "$Out\keypoints.json" @Options
} finally { Pop-Location }
