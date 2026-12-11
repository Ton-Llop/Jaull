# Check outside docs/TFG/preregistre-recomanacions.md: the same six cases asked again to the Jaull of
# today (D133 and D134), its new top 3 measured as in the campaign but at Jaull's planning context
# (4096) and with D134's VRAM criterion (llama.cpp projects no more than what is free). A model already
# measured on this machine in the campaign or in recomanacions-posterior is copied instead.
# Run from the repository root, with every other program closed:
#   powershell -ExecutionPolicy Bypass -File scripts\tfg\actual.ps1 -Machine A
param([Parameter(Mandatory)] [ValidateSet("A", "B", "C")] [string] $Machine)

$inv = [Globalization.CultureInfo]::InvariantCulture
$campaign = if ($Machine -eq "C") { "validation\recomanacions-20261204\C" } else { "validation\recomanacions-20261205\$Machine" }
$sources = @($campaign, "validation\recomanacions-posterior\$Machine") | Where-Object { Test-Path $_ }
$folder = "validation\recomanacions-actual\$Machine"
$backend = if ($Machine -eq "C") { "cpu" } else { "cuda" }
$venv = @("C:\rec-venv", "C:\lm-eval-venv") | Where-Object { Test-Path "$_\Scripts\lm_eval.exe" } | Select-Object -First 1
if (-not $venv) { throw "No lm-evaluation-harness venv (C:\rec-venv or C:\lm-eval-venv): run prepara-maquina.ps1" }
$python = "$venv\Scripts\python.exe"
if (Test-Path "$folder\candidats.csv") { throw "$folder ja té candidats.csv: per continuar la mesura, esborra'l només si no s'ha mesurat res" }
New-Item -ItemType Directory -Force $folder | Out-Null

powercfg /change standby-timeout-ac 0
if ($Machine -eq "C") { wsl --shutdown }

$times = @("commit de Jaull: $(git rev-parse --short HEAD)")
foreach ($n in @(@("N1", "general_chat"), @("N2", "coding"))) {
    $t = Measure-Command {
        uv run jaull recommend --use-case $n[1] --priority balanced --language English `
            --commercial-use no --json 2>$null | Out-File -Encoding utf8 "$folder\jaull-$($n[0]).jsonl"
    }
    $times += "jaull $($n[0]): $($t.TotalSeconds.ToString('0.0', $inv)) s"
}
$times | Out-File -Encoding utf8 "$folder\temps.txt"

& $python scripts\tfg\candidats_jaull.py $folder
if ($LASTEXITCODE -ne 0) { throw "candidats_jaull.py failed" }
$frozen = @("llistes congelades abans de mesurar: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
$frozen += Get-ChildItem $folder -File | Where-Object Name -match '^jaull-N\d' |
    ForEach-Object { "$((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower())  $($_.Name)" }
$frozen | Out-File -Encoding utf8 "$folder\llistes.sha256"

# Only a model measured before for every need it has here: the measurement script skips a folder
# with resultat.json, so a partial copy would leave a need unmeasured.
$rows = Import-Csv "$folder\candidats.csv" | Where-Object fitxer
$copied = @()
foreach ($group in $rows | Group-Object { [IO.Path]::GetFileNameWithoutExtension($_.fitxer) + $(if ($_.ngl) { "-ngl$($_.ngl)" } else { "" }) }) {
    $name = $group.Name
    foreach ($source in $sources) {
        $old = "$source\mesures\$name"
        if (-not (Test-Path "$old\resultat.json") -or (Test-Path "$folder\mesures\$name")) { continue }
        $quality = (Get-Content -Raw "$old\resultat.json" | ConvertFrom-Json).quality
        if (@($group.Group.necessitat | Where-Object { -not ($quality -and $quality.$_) }).Count -eq 0) {
            New-Item -ItemType Directory -Force "$folder\mesures" | Out-Null
            Copy-Item -Recurse $old "$folder\mesures\$name"
            $copied += "copiat de $source\mesures: $name"
        }
    }
}
$copied | Out-File -Encoding utf8 "$folder\copiats.txt"

# The machine must be as free as when Jaull recommended: its own reading, from the report.
$report = (Get-Content "$folder\jaull-N1.jsonl" | Select-Object -Last 1 | ConvertFrom-Json).report
$ramGib = [math]::Floor($report.hardware.ram_available_bytes / 1GB * 10) / 10 - 0.3
$gpu = @($report.hardware.gpus)[0]
$vramMib = if ($gpu) { [int]($gpu.vram_available_bytes / 1MB) - 100 } else { 0 }

Write-Host "Mesurant $folder (RAM lliure mínima $ramGib GiB, VRAM lliure mínima $vramMib MiB)"
& $python scripts\tfg\mesura_recomanacions.py --folder $folder `
    --llama-dir "$env:LOCALAPPDATA\jaull\runtimes\llama.cpp\b11889-windows-x86_64-$backend" `
    --lm-eval "$venv\Scripts\lm_eval.exe" --models-dir C:\rec-models `
    --context 4096 --vram-margin-mib 0 --min-free-gib $ramGib --min-vram-free-mib $vramMib
& $python scripts\tfg\puntua_recomanacions.py $folder | Out-File -Encoding utf8 "$folder\resultats.md"
Write-Host "Fet. Puja-ho: git add validation scripts; git commit; git push"
