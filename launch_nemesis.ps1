[CmdletBinding()]
param(
    [switch]$Smoke,
    [switch]$SetupOnly,
    [switch]$SkipAdaptSetup
)
$ErrorActionPreference = 'Stop'

$candidates = @(
    (Join-Path $PSScriptRoot '.venv\Scripts\python.exe'),
    'D:\MLops\.venv\Scripts\python.exe'
)
$python = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $python) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notmatch 'WindowsApps') { $python = $cmd.Source }
}

$exe = Join-Path $PSScriptRoot 'NemesisSetup.exe'
$argList = @()
if ($Smoke) { $argList += '--smoke' }
if ($SetupOnly) { $argList += '--setup-only' }
if ($SkipAdaptSetup) { $argList += '--skip-adapt-setup' }

if ($python) {
    & $python (Join-Path $PSScriptRoot 'scripts\nemesis_launcher.py') @argList
    exit $LASTEXITCODE
}
elseif (Test-Path -LiteralPath $exe) {
    & $exe @argList
    exit $LASTEXITCODE
}
else {
    throw 'Neither Python nor NemesisSetup.exe was found. Run NemesisSetup.exe from the repository root.'
}
