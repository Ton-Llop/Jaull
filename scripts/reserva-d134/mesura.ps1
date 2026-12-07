# Measurements of the D134 validation (docs/TFG/preregistre-reserva-d134.md), after the predictions are committed.
# Every distinct case and -ngl of prediccions.csv (D134 and 1 GiB) gets a run with the context ~90 % full and a
# llama-bench. A plan with every layer on the GPU (-ngl -1) is measured with -ngl 99, because llama.cpp reads -1 as
# "fit it yourself" and keeps its own 1 GiB.
# Run from the repository root on native Windows with an NVIDIA GPU, with nothing else on the GPU:
#   powershell -ExecutionPolicy Bypass -File scripts\reserva-d134\mesura.ps1 -Folder validation\reserva-d134-<date>\A -Cases scripts\reserva-d134\casos-A.csv
param([Parameter(Mandatory)] [string] $Folder, [Parameter(Mandatory)] [string] $Cases)

$m = "$Folder\mesures"
New-Item -ItemType Directory -Force $m | Out-Null
$runs = foreach ($row in Import-Csv "$Folder\prediccions\prediccions.csv") {
    foreach ($ngl in @($row.d134_ngl, $row."1gib_ngl")) {
        if ($ngl -and $ngl -ne "0") { [pscustomobject]@{ id = $row.id; ngl = $(if ($ngl -eq "-1") { "99" } else { $ngl }) } }
    }
}
foreach ($r in $runs | Sort-Object id, ngl -Unique) {
    if (-not (Test-Path "$m\$($r.id)-ngl$($r.ngl)-fill\summary.json")) {
        Write-Host "== $($r.id) -ngl $($r.ngl), context ple"
        uv run --locked python scripts/offload-2060/measure.py run $r.id $r.ngl --fill --out $m --cases $Cases
    }
    if (-not (Test-Path "$m\$($r.id)-ngl$($r.ngl)-bench")) {
        Write-Host "== $($r.id) -ngl $($r.ngl), llama-bench"
        uv run --locked python scripts/offload-2060/measure.py bench $r.id $r.ngl --out $m --cases $Cases
    }
}
Write-Host "Fet. Puja-ho: git add validation; git commit; git push"
