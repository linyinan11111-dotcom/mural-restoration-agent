$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
Write-Host '拾壁 2.0 环境安装（只需运行一次）'
Write-Host '所有结果都是对照片做的数字修补，不是历史原貌或文物定稿。'

$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host '创建虚拟环境 .venv …'
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw '无法创建虚拟环境。请先安装 Python 3.11+ 并加入 PATH。' }
}
Write-Host '安装基础依赖（Qt / OpenCV / NumPy 等）…'
& $py -m pip install --upgrade pip
& $py -m pip install -r (Join-Path $PSScriptRoot 'requirements-desktop.txt')
if ($LASTEXITCODE -ne 0) { throw '基础依赖安装失败。' }

Write-Host '尝试安装 GPU 版 PyTorch（壁画纹理网络和 LaMa 需要）…'
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) {
    Write-Host 'CUDA 12.8 轮子安装失败，改为默认源的 PyTorch…'
    & $py -m pip install torch torchvision
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch 安装失败。可稍后手动安装后再启动。' }
}

$vendor = Join-Path $PSScriptRoot '_vendor'
New-Item -ItemType Directory -Force -Path $vendor | Out-Null
& $py -m pip install truststore -t $vendor --disable-pip-version-check

Write-Host '安装完成。请运行 start.ps1 或双击 start.cmd 启动拾壁 2.0。'
