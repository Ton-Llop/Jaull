# Post-hoc check, outside docs/TFG/preregistre-recomanacions.md: Jaull's lists again with the 3-bit
# tie-break, its new top 3 measured as in the campaign. A model already measured on this machine in
# the campaign (same file and -ngl) is copied from there instead of measured again.
# Run from the repository root, with every other program closed:
#   powershell -ExecutionPolicy Bypass -File scripts\tfg\posterior.ps1 -Machine A
param([Parameter(Mandatory)] [ValidateSet("A", "B")] [string] $Machine)

$inv = [Globalization.CultureInfo]::InvariantCulture
$python = "C:\rec-venv\Scripts\python.exe"
$campaign = "validation\recomanacions-20261205\$Machine"
$folder = "validation\recomanacions-posterior\$Machine"
if (Test-Path "$folder\candidats.csv") { throw "$folder ja té candidats.csv" }
New-Item -ItemType Directory -Force $folder | Out-Null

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

# Only a model measured in the campaign for every need it has here: the measurement script skips a
# folder with resultat.json, so a partial copy would leave a need unmeasured.
$rows = Import-Csv "$folder\candidats.csv" | Where-Object fitxer
$copied = @()
foreach ($group in $rows | Group-Object { [IO.Path]::GetFileNameWithoutExtension($_.fitxer) + $(if ($_.ngl) { "-ngl$($_.ngl)" } else { "" }) }) {
    $name = $group.Name
    $old = "$campaign\mesures\$name"
    $measured = $false
    if (Test-Path "$old\resultat.json") {
        $quality = (Get-Content -Raw "$old\resultat.json" | ConvertFrom-Json).quality
        $measured = @($group.Group.necessitat | Where-Object { -not $quality.$_ }).Count -eq 0
    }
    if ($measured -and -not (Test-Path "$folder\mesures\$name")) {
        New-Item -ItemType Directory -Force "$folder\mesures" | Out-Null
        Copy-Item -Recurse $old "$folder\mesures\$name"
        $copied += $name
    }
}
$copied | ForEach-Object { "copiat de $campaign\mesures: $_" } | Out-File -Encoding utf8 "$folder\copiats.txt"

Write-Host "Mesurant $folder"
& $python scripts\tfg\mesura_recomanacions.py --folder $folder `
    --llama-dir "$env:LOCALAPPDATA\jaull\runtimes\llama.cpp\b11889-windows-x86_64-cuda" `
    --lm-eval C:\rec-venv\Scripts\lm_eval.exe --models-dir C:\rec-models `
    --min-free-gib 0
Write-Host "Fet. Puja-ho: git add validation; git commit; git push"
