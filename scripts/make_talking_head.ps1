# Photo + voice-over -> talking_head.mp4 (preview first, then the full video).
# The photo and voice are read from input\ (or examples\); results go to output\.
#   powershell -ExecutionPolicy Bypass -File scripts\make_talking_head.ps1 me.jpg voice.mp3 [RunName] [more options]
# With RunName the results go to output\RunName\ instead.
param(
    [Parameter(Mandatory = $true)][string]$Photo,
    [Parameter(Mandatory = $true)][string]$Audio,
    [string]$Run = "",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Options
)
$ErrorActionPreference = "Stop"
$root = Join-Path $PSScriptRoot ".."
$vpy = Join-Path $root ".venv\Scripts\python.exe"
$outArgs = @()
if ($Run -ne "") { $outArgs = @("--out", $Run) }
Push-Location $root
try {
    & $vpy -m talkinghead.make --photo $Photo --audio $Audio @outArgs --preview @Options
    Write-Host "check preview.jpg and keypoints.png in output\$Run"
    & $vpy -m talkinghead.make --photo $Photo --audio $Audio @outArgs --keypoints keypoints.json @Options
} finally { Pop-Location }
