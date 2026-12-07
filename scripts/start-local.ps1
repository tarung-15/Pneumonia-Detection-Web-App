$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root '.venv/Scripts/python.exe'
$node = (Get-Command node.exe).Source
foreach ($port in @(8000, 5173)) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $port is already in use."
    }
}
$api = Start-Process -FilePath $python -ArgumentList 'backend/manage.py runserver 127.0.0.1:8000 --noreload' -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $root 'backend.log') -RedirectStandardError (Join-Path $root 'backend-errors.log')
try {
    $webRoot = Join-Path $root 'frontend'
    $web = Start-Process -FilePath $node -ArgumentList 'node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173 --strictPort' -WorkingDirectory $webRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $root 'frontend.log') -RedirectStandardError (Join-Path $root 'frontend-errors.log')
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($api.HasExited -or $web.HasExited) {throw 'A local process exited. Check the project logs.'}
        try {
            $health = Invoke-RestMethod http://127.0.0.1:5173/api/health/ -TimeoutSec 2
            if ($health.model -eq 'DenseNet121') {
                Write-Host 'Open http://127.0.0.1:5173/'
                if (-not $health.ready) {Write-Host $health.detail}
                return
            }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    throw 'The local stack did not become ready. Check backend-errors.log and frontend-errors.log.'
} catch {
    if ($web -and -not $web.HasExited) { Stop-Process -Id $web.Id }
    if (-not $api.HasExited) { Stop-Process -Id $api.Id }
    throw
}
