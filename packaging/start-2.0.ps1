$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Find-OfficialRoot {
    if ($env:SHIBI_OFFICIAL_ROOT -and (Test-Path -LiteralPath $env:SHIBI_OFFICIAL_ROOT)) {
        return $env:SHIBI_OFFICIAL_ROOT
    }
    $candidates = @(
        (Join-Path (Split-Path $PSScriptRoot -Parent) '壁画修复agent'),
        (Join-Path (Split-Path $PSScriptRoot -Parent) 'mural-restoration-agent'),
        (Join-Path (Split-Path $PSScriptRoot -Parent) 'shibi-1.0'),
        (Join-Path $PSScriptRoot 'official'),
        'D:\lyn\壁画修复agent'
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath (Join-Path $c 'mural_agent')) { return $c }
        if (Test-Path -LiteralPath (Join-Path $c '.venv\Scripts\python.exe')) { return $c }
    }
    return $null
}

function Find-Python {
    $local = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $local) { return $local }
    $official = Find-OfficialRoot
    if ($official) {
        $p = Join-Path $official '.venv\Scripts\python.exe'
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return $null
}

$exe = Find-Python
if (-not $exe) {
    $msg = "未找到 Python 环境。`n`n请先在本目录运行 setup.ps1，或安装拾壁 1.0 并设置环境变量 SHIBI_OFFICIAL_ROOT。"
    try {
        Add-Type -AssemblyName PresentationFramework
        [System.Windows.MessageBox]::Show($msg, '拾壁 2.0') | Out-Null
    } catch {
        Write-Error $msg
    }
    exit 1
}

$official = Find-OfficialRoot
if ($official) { $env:SHIBI_OFFICIAL_ROOT = $official }

$vendor = Join-Path $PSScriptRoot '_vendor'
if (-not (Test-Path -LiteralPath (Join-Path $vendor 'truststore'))) {
    New-Item -ItemType Directory -Force -Path $vendor | Out-Null
    try { & $exe -m pip install truststore -t $vendor --disable-pip-version-check | Out-Null } catch {}
}

New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'data') | Out-Null
$pyw = [IO.Path]::ChangeExtension($exe, $null)
# prefer pythonw if next to python.exe
$candidateW = Join-Path (Split-Path $exe) 'pythonw.exe'
if (Test-Path -LiteralPath $candidateW) { $launch = $candidateW } else { $launch = $exe }
Start-Process -FilePath $launch -ArgumentList '-m','shibi2.desktop' -WorkingDirectory $PSScriptRoot
