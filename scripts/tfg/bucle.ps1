# The recommendation loop of docs/TFG/preregistre-bucle-portatil.md on the CPU laptop: lists, benchmarks, lists again.
# Run from the repository root, with every other program closed:
#   powershell -ExecutionPolicy Bypass -File scripts\tfg\bucle.ps1
param([string] $Date = (Get-Date -Format "yyyyMMdd"))

$inv = [Globalization.CultureInfo]::InvariantCulture
$out = "validation\bucle-$Date\C"
if (Test-Path "$out\abans-speed.jsonl") { throw "$out ja té les llistes d'abans" }
New-Item -ItemType Directory -Force $out | Out-Null

$os = Get-CimInstance Win32_OperatingSystem
@(
    "data: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    "commit de Jaull: $(git rev-parse --short HEAD)"
    "ram_lliure_mib: $([int]($os.FreePhysicalMemory / 1024))"
) | Out-File -Encoding utf8 "$out\estat-maquina.txt"

function Lists([string] $When) {
    foreach ($priority in @("speed", "balanced")) {
        $t = Measure-Command {
            uv run jaull recommend --use-case general_chat --priority $priority --language English `
                --commercial-use no --json 2>$null | Out-File -Encoding utf8 "$out\$When-$priority.jsonl"
        }
        "jaull $When $priority`: $($t.TotalSeconds.ToString('0.0', $inv)) s" | Out-File -Append -Encoding utf8 "$out\temps.txt"
    }
}

Lists "abans"
Get-ChildItem $out -Filter "abans-*.jsonl" |
    ForEach-Object { "$((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower())  $($_.Name)" } |
    Out-File -Encoding utf8 "$out\llistes.sha256"

$plans = uv run python scripts/tfg/compara_bucle.py $out --top3
foreach ($plan in $plans) {
    $repo, $quant = $plan -split " "
    foreach ($i in 1..3) {
        Write-Host "== $repo $quant ($i/3)"
        uv run jaull benchmark $repo -q $quant --download 2>&1 | Out-File -Append -Encoding utf8 "$out\benchmark.log"
    }
}

Lists "despres"
uv run python scripts/tfg/compara_bucle.py $out | Out-File -Encoding utf8 "$out\comparacio.md"
Get-Content "$out\comparacio.md"
Write-Host "Fet. Puja-ho: git add validation; git commit; git push"
