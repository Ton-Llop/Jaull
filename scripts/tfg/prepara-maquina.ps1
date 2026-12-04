# Prepares a Windows machine for docs/TFG/preregistre-recomanacions.md: uv, Jaull, llama.cpp b11889,
# llmfit 1.1.10 and lm-evaluation-harness. Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts\tfg\prepara-maquina.ps1 -Backend cuda
param(
    [ValidateSet("cuda", "cpu")] [string] $Backend = "cuda",
    [string] $Venv = "C:\rec-venv",
    [string] $Models = "C:\rec-models"
)
$ErrorActionPreference = "Stop"
# Hard links from uv's cache fail when OneDrive manages the profile (os error 396).
$env:UV_LINK_MODE = "copy"

function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User") + ";$env:USERPROFILE\.local\bin"
}

if ($Backend -eq "cuda") {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        throw "nvidia-smi not found: install the NVIDIA driver first."
    }
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    winget install --id astral-sh.uv -e --accept-package-agreements --accept-source-agreements
    Refresh-Path
}
$llmfit = Get-Command llmfit -ErrorAction SilentlyContinue
if (-not $llmfit -or (& llmfit --version) -notmatch "1\.1\.10") {
    winget install --id AlexsJones.llmfit -e --version 1.1.10 --force `
        --accept-package-agreements --accept-source-agreements
    Refresh-Path
}

uv sync
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }
uv run jaull runtime install --backend $Backend
if ($LASTEXITCODE -ne 0) { throw "jaull runtime install failed" }

if (-not (Test-Path "$Venv\Scripts\python.exe")) { uv venv $Venv --python 3.12 }
uv pip install --python "$Venv\Scripts\python.exe" "lm-eval[ifeval,api]==0.4.13" httpx psutil huggingface_hub
if ($LASTEXITCODE -ne 0) { throw "lm-eval install failed" }
New-Item -ItemType Directory -Force $Models | Out-Null

$llama = Get-ChildItem "$env:LOCALAPPDATA\jaull\runtimes\llama.cpp" -Directory |
    Where-Object Name -like "b11889-windows-x86_64-$Backend*" | Select-Object -First 1
Write-Host ""
Write-Host "llmfit:     $(& llmfit --version)"
Write-Host "lm_eval:    $Venv\Scripts\lm_eval.exe"
Write-Host "llama.cpp:  $($llama.FullName)"
Write-Host "models:     $Models"
& "$($llama.FullName)\llama-server.exe" --version
