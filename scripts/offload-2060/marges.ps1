# Measurements of the reserve campaign (docs/TFG/preregistre-marges-2060.md), after its predictions are committed.
# Every distinct case and -ngl of predicciones-marges.csv gets a run with the context ~90 % full and a llama-bench.
# Run from the repository root on native Windows, with nothing else on the GPU:
#   powershell -ExecutionPolicy Bypass -File scripts\offload-2060\marges.ps1 -Folder validation\marges-2060-<date>
param([Parameter(Mandatory)] [string] $Folder)

$m = "$Folder\mediciones"
New-Item -ItemType Directory -Force $m | Out-Null
$runs = Import-Csv "$Folder\predicciones\predicciones-marges.csv" | Where-Object ngl |
    Sort-Object id, ngl -Unique
foreach ($r in $runs) {
    if (-not (Test-Path "$m\$($r.id)-ngl$($r.ngl)-fill\summary.json")) {
        Write-Host "== $($r.id) -ngl $($r.ngl), context ple"
        uv run --locked python scripts/offload-2060/measure.py run $r.id $r.ngl --fill --out $m
    }
    if (-not (Test-Path "$m\$($r.id)-ngl$($r.ngl)-bench")) {
        Write-Host "== $($r.id) -ngl $($r.ngl), llama-bench"
        uv run --locked python scripts/offload-2060/measure.py bench $r.id $r.ngl --out $m
    }
}
Write-Host "Fet. Puja-ho: git add validation; git commit; git push"
