# docs/TFG/preregistre-ordenacio.md on one machine: four new cases asked to Jaull with the
# current policy (P0) and the experimental P1 and P3, their lists frozen, then the union of
# their top 3 measured at 4096 tokens with each plan's own fit target. A model already
# measured on this machine in recomanacions-actual is copied instead.
# Historical: D136 and D137 made P3 the default and removed JAULL_EXPERIMENTAL_RANKING, so it
# only runs on a checkout of the campaign commit (14e29b8) or another one with the switch.
# Run from the repository root, with every other program closed:
#   powershell -ExecutionPolicy Bypass -File scripts\tfg\ordenacio.ps1 -Machine A
param([Parameter(Mandatory)] [ValidateSet("A", "B")] [string] $Machine)

if (-not (Select-String -Quiet -SimpleMatch "JAULL_EXPERIMENTAL_RANKING" src\jaull\recommendation\policies.py)) {
    throw "Aquest Jaull no té l'interruptor de P0, P1 i P3: les tres llistes serien P3. Fes-ho sobre el commit 14e29b8."
}

$inv = [Globalization.CultureInfo]::InvariantCulture
$folder = "validation\ordenacio\$Machine"
$sources = @("validation\recomanacions-actual\$Machine") | Where-Object { Test-Path $_ }
$venv = @("C:\rec-venv", "C:\lm-eval-venv") | Where-Object { Test-Path (Join-Path $_ "Scripts\lm_eval.exe") } | Select-Object -First 1
if (-not $venv) { throw "No lm-evaluation-harness venv (C:\rec-venv or C:\lm-eval-venv): run prepara-maquina.ps1" }
$python = Join-Path $venv "Scripts\python.exe"
if (Test-Path (Join-Path $folder "candidats.csv")) { throw "$folder ja té candidats.csv: per continuar la mesura, executa només mesura_recomanacions.py" }
New-Item -ItemType Directory -Force $folder | Out-Null
powercfg /change standby-timeout-ac 0

$variants = @{
    "V1" = @("--commercial-use", "yes", "--concurrency", "single");
    "V2" = @("--commercial-use", "no", "--concurrency", "small")
}
$needs = @{ "N1" = "general_chat"; "N2" = "coding" }
$policies = @{ "P0" = ""; "P1" = "p1"; "P3" = "p3" }

$times = @("commit de Jaull: $(git rev-parse --short HEAD)")
foreach ($variant in "V1", "V2") {
    foreach ($need in "N1", "N2") {
        foreach ($policy in "P0", "P1", "P3") {
            $env:JAULL_EXPERIMENTAL_RANKING = $policies[$policy]
            $out = Join-Path $folder "jaull-$variant-$need-$policy.jsonl"
            $t = Measure-Command {
                uv run jaull recommend --use-case $needs[$need] --priority balanced --language English `
                    @($variants[$variant]) --json 2>$null | Out-File -Encoding utf8 $out
            }
            $times += "jaull $variant-$need-${policy}: $($t.TotalSeconds.ToString('0.0', $inv)) s"
        }
    }
}
Remove-Item Env:JAULL_EXPERIMENTAL_RANKING -ErrorAction SilentlyContinue
$times | Out-File -Encoding utf8 (Join-Path $folder "temps.txt")

& $python scripts\tfg\candidats_ordenacio.py $folder
if ($LASTEXITCODE -ne 0) { throw "candidats_ordenacio.py failed" }
$frozen = @("llistes congelades abans de mesurar: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
$frozen += Get-ChildItem $folder -File | Where-Object Name -match '^jaull-V' |
    ForEach-Object { "$((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower())  $($_.Name)" }
$frozen | Out-File -Encoding utf8 (Join-Path $folder "llistes.sha256")

# Only a model measured before for every need it has here: the measurement script skips a folder
# with resultat.json, so a partial copy would leave a need unmeasured.
$rows = Import-Csv (Join-Path $folder "candidats.csv") | Where-Object fitxer
$copied = @()
foreach ($group in $rows | Group-Object { [IO.Path]::GetFileNameWithoutExtension($_.fitxer) + $(if ($_.ngl) { "-ngl$($_.ngl)" } else { "" }) }) {
    $name = $group.Name
    foreach ($source in $sources) {
        $old = Join-Path $source "mesures\$name"
        $new = Join-Path $folder "mesures\$name"
        if (-not (Test-Path (Join-Path $old "resultat.json")) -or (Test-Path $new)) { continue }
        $quality = (Get-Content -Raw (Join-Path $old "resultat.json") | ConvertFrom-Json).quality
        if (@($group.Group.necessitat | Where-Object { -not ($quality -and $quality.$_) }).Count -eq 0) {
            New-Item -ItemType Directory -Force (Join-Path $folder "mesures") | Out-Null
            Copy-Item -Recurse $old $new
            $copied += "copiat de $source\mesures: $name"
        }
    }
}
$copied | Out-File -Encoding utf8 (Join-Path $folder "copiats.txt")

# The machine must be as free as when Jaull recommended: its own reading, from the first report.
$report = (Get-Content (Join-Path $folder "jaull-V1-N1-P0.jsonl") | Select-Object -Last 1 | ConvertFrom-Json).report
$ramGib = [math]::Floor($report.hardware.ram_available_bytes / 1GB * 10) / 10 - 0.3
$gpu = @($report.hardware.gpus)[0]
$vramMib = if ($gpu) { [int]($gpu.vram_available_bytes / 1MB) - 100 } else { 0 }

Write-Host "Mesurant $folder (RAM lliure mínima $ramGib GiB, VRAM lliure mínima $vramMib MiB)"
$llama = Join-Path $env:LOCALAPPDATA "jaull\runtimes\llama.cpp\b11889-windows-x86_64-cuda"
& $python scripts\tfg\mesura_recomanacions.py --folder $folder --llama-dir $llama `
    --lm-eval (Join-Path $venv "Scripts\lm_eval.exe") --models-dir C:\rec-models `
    --context 4096 --vram-margin-mib 0 --min-free-gib $ramGib --min-vram-free-mib $vramMib
Write-Host "Fet. Puja-ho: git add $folder; git commit; git pull --rebase --autostash; git push"
