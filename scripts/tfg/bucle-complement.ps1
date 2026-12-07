# Completes the loop of validation/bucle-<date>/C: in the first run the first `jaull benchmark` of each model died
# printing the download bar, so every GGUF plan has two calls instead of three. This adds the third (the files are
# already on disk) and asks for the lists again as despres2-*.jsonl.
#   powershell -ExecutionPolicy Bypass -File scripts\tfg\bucle-complement.ps1 -Date 20261207
param([Parameter(Mandatory)] [string] $Date)

# The comparison prints arrows and dashes; a console piped to a file is cp1252 otherwise.
$env:PYTHONIOENCODING = "utf-8"

$inv = [Globalization.CultureInfo]::InvariantCulture
$out = "validation\bucle-$Date\C"
if (Test-Path "$out\despres2-speed.jsonl") { throw "$out ja té despres2" }

$plans = uv run python scripts/tfg/compara_bucle.py $out --top3
foreach ($plan in $plans) {
    $repo, $quant = $plan -split " "
    if ($quant -eq "n/a") { continue }
    Write-Host "== $repo $quant (3/3)"
    uv run jaull benchmark $repo -q $quant 2>&1 | Out-File -Append -Encoding utf8 "$out\benchmark-complement.log"
}

foreach ($priority in @("speed", "balanced")) {
    $t = Measure-Command {
        uv run jaull recommend --use-case general_chat --priority $priority --language English `
            --commercial-use no --json 2>$null | Out-File -Encoding utf8 "$out\despres2-$priority.jsonl"
    }
    "jaull despres2 $priority`: $($t.TotalSeconds.ToString('0.0', $inv)) s" | Out-File -Append -Encoding utf8 "$out\temps.txt"
}
uv run python scripts/tfg/compara_bucle.py $out --despres despres2 | Out-File -Encoding utf8 "$out\comparacio2.md"
Get-Content "$out\comparacio2.md"
Write-Host "Fet. Puja-ho: git add validation; git commit; git push"
