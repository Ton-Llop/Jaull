# Everything one machine runs overnight for docs/TFG/preregistre-recomanacions.md.
#   A and B (GPU): prepare the machine, collect the Jaull and llmfit lists, write Jaull's top 3
#                  as candidates and measure them. canirun.ai, llmfit, R1 and R2 come the next day.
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
    python scripts/tfg/mesura_recomanacions.py --folder validation/recomanacions-20261204/C `
        --llama-dir "$env:LOCALAPPDATA\jaull\runtimes\llama.cpp\b11889-windows-x86_64-cpu" `
        --lm-eval C:\lm-eval-venv\Scripts\lm_eval.exe --models-dir C:\rec-models
    exit $LASTEXITCODE
}

& "$PSScriptRoot\prepara-maquina.ps1" -Backend cuda
if (-not $?) { throw "prepara-maquina.ps1 failed" }

$date = Get-Date -Format "yyyyMMdd"
$folder = "validation\recomanacions-$date\$Machine"
& "$PSScriptRoot\recull-recomanacions.ps1" -Machine $Machine -Date $date

$python = "C:\rec-venv\Scripts\python.exe"
& $python scripts\tfg\candidats_jaull.py $folder
if ($LASTEXITCODE -ne 0) { throw "candidats_jaull.py failed" }

# The lists cannot be committed before measuring tonight: their hashes are frozen here instead.
$frozen = @("llistes congelades abans de mesurar: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
$frozen += Get-ChildItem $folder -File | Where-Object Name -match '^(jaull|llmfit)-N\d' |
    ForEach-Object { "$((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower())  $($_.Name)" }
$frozen | Out-File -Encoding utf8 "$folder\llistes.sha256"

& $python scripts\tfg\mesura_recomanacions.py --folder $folder `
    --llama-dir "$env:LOCALAPPDATA\jaull\runtimes\llama.cpp\b11889-windows-x86_64-cuda" `
    --lm-eval C:\rec-venv\Scripts\lm_eval.exe --models-dir C:\rec-models --keep-models `
    --min-free-gib 0
Write-Host "Fet. Puja-ho demà: git add validation; git commit; git push"
