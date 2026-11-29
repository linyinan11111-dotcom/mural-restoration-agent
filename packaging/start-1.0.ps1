$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$pyw = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host '第一次启动：正在创建虚拟环境并安装基础依赖（可能需要几分钟）…'
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw '无法创建虚拟环境。请先安装 Python 3.11+ 并加入 PATH。' }
    & $py -m pip install --upgrade pip
    & $py -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw '基础依赖安装失败。请查看上方报错。' }
}
$exe = if (Test-Path -LiteralPath $pyw) { $pyw } else { $py }
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'data') | Out-Null
Start-Process -FilePath $exe -ArgumentList '-m','mural_agent.desktop' -WorkingDirectory $PSScriptRoot
