# Everything one machine runs overnight for docs/TFG/preregistre-recomanacions.md.
#   A and B (GPU): the first night, prepare the machine, collect the Jaull and llmfit lists, write
#                  Jaull's top 3 as candidates and measure them. Once the machine's folder has a
#                  candidats.csv (llmfit, canirun.ai, R1 and R2 added by hand), only measure.
#   C (CPU):       resume the measurement of validation/recomanacions-20261204/C.
# Run from the repository root, with every other program closed:
#   powershell -ExecutionPolicy Bypass -File scripts\tfg\nit.ps1 -Machine B
param([Parameter(Mandatory)] [ValidateSet("A", "B", "C")] [string] $Machine)

powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT

if ($Machine -eq "C") {
    wsl --shutdown
    $env:UV_LINK_MODE = "copy"
    uv pip install --python C:\lm-eval-venv\Scripts\python.exe httpx psutil huggingface_hub
    C:\lm-eval-venv\Scripts\python.exe scripts/tfg/mesura_recomanacions.py `
        --folder validation/recomanacions-20261204/C `
        --llama-dir "$env:LOCALAPPDATA\jaull\runtimes\llama.cpp\b11889-windows-x86_64-cpu" `
        --lm-eval C:\lm-eval-venv\Scripts\lm_eval.exe --models-dir C:\rec-models
    exit $LASTEXITCODE
}

$python = "C:\rec-venv\Scripts\python.exe"
# Lists already collected (and committed): only measure, never collect them again.
$existing = Get-ChildItem validation -Directory -Filter "recomanacions-*" |
    ForEach-Object { Join-Path $_.FullName $Machine } |
    Where-Object { Test-Path (Join-Path $_ "candidats.csv") } | Select-Object -Last 1
if ($existing) {
    $folder = Resolve-Path -Relative $existing
} else {
    & "$PSScriptRoot\prepara-maquina.ps1" -Backend cuda
    if (-not $?) { throw "prepara-maquina.ps1 failed" }

    $date = Get-Date -Format "yyyyMMdd"
    $folder = "validation\recomanacions-$date\$Machine"
    & "$PSScriptRoot\recull-recomanacions.ps1" -Machine $Machine -Date $date

    & $python scripts\tfg\candidats_jaull.py $folder
    if ($LASTEXITCODE -ne 0) { throw "candidats_jaull.py failed" }

    # The lists cannot be committed before measuring tonight: their hashes are frozen instead.
    $frozen = @("llistes congelades abans de mesurar: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
    $frozen += Get-ChildItem $folder -File | Where-Object Name -match '^(jaull|llmfit)-N\d' |
        ForEach-Object { "$((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower())  $($_.Name)" }
    $frozen | Out-File -Encoding utf8 "$folder\llistes.sha256"
}
Write-Host "Mesurant $folder"

& $python scripts\tfg\mesura_recomanacions.py --folder $folder `
    --llama-dir "$env:LOCALAPPDATA\jaull\runtimes\llama.cpp\b11889-windows-x86_64-cuda" `
    --lm-eval C:\rec-venv\Scripts\lm_eval.exe --models-dir C:\rec-models `
    --min-free-gib 0
Write-Host "Fet. Puja-ho demà: git add validation; git commit; git push"
