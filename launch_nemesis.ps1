[CmdletBinding()]
param([switch]$Smoke)
$ErrorActionPreference = 'Stop'
$python = 'D:\MLops\.venv\Scripts\python.exe'
$exports = 'D:\MLops\nemesis_exports'
$model = Join-Path $exports 'adapted\nemesis_gemma3_1b_adapted_q4_k_m.gguf'
if (!(Test-Path -LiteralPath $model)) { $model = Join-Path $exports 'gguf\nemesis_gemma3_1b_q4_k_m.gguf' }
$game = Join-Path $PSScriptRoot 'Builds\Nemesis\Nemesis.exe'
$server = $null

function Invoke-NemesisRequest([string]$Command) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        if (!$client.ConnectAsync('127.0.0.1',5055).Wait(500)) { return }
        $stream = $client.GetStream()
        $stream.ReadTimeout = 5000
        $bytes = [Text.Encoding]::UTF8.GetBytes((@{cmd=$Command} | ConvertTo-Json -Compress) + "`n")
        $stream.Write($bytes,0,$bytes.Length)
        $reader = New-Object IO.StreamReader($stream)
        return ($reader.ReadLine() | ConvertFrom-Json)
    } catch { return } finally { $client.Dispose() }
}

if (!(Test-Path -LiteralPath $game)) { throw "Missing player $game" }
$logs = Join-Path $PSScriptRoot 'Logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
try {
    $health = Invoke-NemesisRequest health
    if (!$health) {
        foreach ($path in @($python,$model)) { if (!(Test-Path -LiteralPath $path)) { throw "Missing $path" } }
        $server = Start-Process -FilePath $python -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -PassThru -ArgumentList @('-m','ai_training.inference.server','--model',$model) -RedirectStandardOutput "$logs\nemesis-server.log" -RedirectStandardError "$logs\nemesis-server.err"
        $deadline = [DateTime]::UtcNow.AddSeconds(90)
        do {
            Start-Sleep -Milliseconds 300
            if ($server.HasExited) { throw "Server failed. See $logs\nemesis-server.err" }
            $health = Invoke-NemesisRequest health
        } until (($health.ok -and $health.loaded) -or [DateTime]::UtcNow -gt $deadline)
    }
    if (!$health.ok -or !$health.loaded) { throw 'AI health check failed on localhost port 5055' }
    Write-Host "AI ready $($health.model_path)"
    $options = @{FilePath=$game; WorkingDirectory=$PSScriptRoot; PassThru=$true}
    if ($Smoke) {
        $log = "$logs\phase7-player.log"
        $options.ArgumentList = "-nemesisSmoke -screen-fullscreen 0 -screen-width 1280 -screen-height 720 -logFile `"$log`""
    }
    $player = Start-Process @options
    $player.WaitForExit()
    if ($player.ExitCode -ne 0) { throw "Player exited with code $($player.ExitCode)" }
    if ($Smoke) {
        $result = Select-String -LiteralPath $log -Pattern 'NEMESIS_SMOKE PASS'
        if (!$result) { throw "Smoke failed. Inspect $log" }
        Write-Host $result.Line
    }
} finally {
    if ($server -and !$server.HasExited) {
        $null = Invoke-NemesisRequest shutdown
        if (!$server.WaitForExit(10000)) { $server.Kill() }
        Write-Host 'Stopped launcher server'
    }
}
