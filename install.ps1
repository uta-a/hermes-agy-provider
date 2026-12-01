param(
    [switch]$Copy,
    [string]$HermesHome = $(if ($env:HERMES_HOME) { $env:HERMES_HOME } else { Join-Path $env:USERPROFILE ".hermes" })
)

$ErrorActionPreference = "Stop"

$sourceDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$targetRoot = Join-Path $HermesHome "plugins\model-providers"
$targetDir = Join-Path $targetRoot "agy-acp"

New-Item -ItemType Directory -Force -Path $targetRoot | Out-Null

if (Test-Path $targetDir) {
    $item = Get-Item $targetDir -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        cmd /c rmdir "$targetDir" | Out-Null
    } else {
        Remove-Item -Recurse -Force $targetDir
    }
}

if ($Copy) {
    New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
    Copy-Item -Force (Join-Path $sourceDir "plugin.yaml") $targetDir
    Copy-Item -Force (Join-Path $sourceDir "__init__.py") $targetDir
    Copy-Item -Force (Join-Path $sourceDir "client.py") $targetDir
    Write-Host "Copied plugin files to $targetDir"
} else {
    New-Item -ItemType Junction -Path $targetDir -Target $sourceDir | Out-Null
    Write-Host "Linked plugin directory (junction): $targetDir -> $sourceDir"
}

Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. Ensure agy is signed in: agy acp --login"
Write-Host "  2. In $HermesHome\config.yaml, set:"
Write-Host "       model:"
Write-Host "         provider: agy-acp"
Write-Host "         default: gemini-4-neon   # or gemini-4-hydrogen / neon / hydrogen"
Write-Host "       agent:"
Write-Host "         reasoning_effort: medium # low | medium | high | xhigh"
