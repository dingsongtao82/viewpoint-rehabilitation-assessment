$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"
$Mirror = "https://mirrors.aliyun.com/pypi/simple/"

if (-not (Test-Path -LiteralPath $Python)) {
    & "C:\Python39\python.exe" -m venv $Venv
}
& $Python -m pip install --index-url $Mirror --upgrade pip
& $Python -m pip install --index-url $Mirror -r (Join-Path $Root "requirements.txt")
& $Python -m pip install -r (Join-Path $Root "requirements-tcn.txt")
& $Python -m pip freeze | Set-Content -LiteralPath (Join-Path $Root "requirements-lock.txt") -Encoding utf8
& $Python -c "import torch; print('torch='+torch.__version__); print('cuda='+str(torch.cuda.is_available()))"
Write-Output "Reusable environment ready: $Venv"
