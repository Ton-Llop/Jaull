# The recommendation loop of docs/TFG/preregistre-bucle-b60.md on the B60 PC: lists, benchmarks, lists again,
# then the Jaull data folder is put back as it was. Run on native Windows, in a window agreed with the person
# who uses the server there:
#   powershell -NoProfile -ExecutionPolicy Bypass -File bucle-b60.ps1
param(
    [string] $Date = (Get-Date -Format "yyyyMMdd"),
    [string] $Commit = "837272563f85cd8518f6b5ef27bd98ddcc871977",
    [int] $MinFreeGiB = 8
)

# Native tools write progress to stderr; failures are checked by hand below.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$work = Join-Path $env:USERPROFILE "jaull-bucle"
$out = Join-Path $env:USERPROFILE "jaull-bucle-resultats\bucle-$Date\B60"
$data = Join-Path $env:LOCALAPPDATA "jaull"
$backup = Join-Path $out "copia-dades"

function Log([string] $Text) {
    $line = "$(Get-Date -Format 'HH:mm:ss') $Text"
    Write-Host $line
    $line | Out-File -Append -Encoding utf8 (Join-Path $out "registre.txt")
}

function FreeGiB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1) }

function GpuInUse { @(Get-Process -Name "llama-server", "llama-bench" -ErrorAction SilentlyContinue).Count -gt 0 }

if (Test-Path (Join-Path $out "abans-speed.jsonl")) { throw "$out ja té les llistes d'abans" }
New-Item -ItemType Directory -Force $out | Out-Null
if (GpuInUse) { throw "Hi ha un llama-server o un llama-bench en marxa: no es comença." }
if ((FreeGiB) -lt $MinFreeGiB) { throw "Només hi ha $(FreeGiB) GiB de RAM lliures (cal $MinFreeGiB)." }

# What the data folder holds now, and a copy of everything but the model files, to put it back at the end.
$before = @{}
$beforeDirs = @{}
if (Test-Path $data) {
    Get-ChildItem $data -Recurse -File | ForEach-Object { $before[$_.FullName] = $_.Length }
    Get-ChildItem $data -Recurse -Directory | ForEach-Object { $beforeDirs[$_.FullName] = $true }
    robocopy $data $backup /E /XF *.gguf gpu-busy.lock /NFL /NDL /NJH /NJS /NP | Out-Null
}
Log "dades de Jaull: $($before.Count) fitxers abans de la prova"

if (-not (Test-Path $work)) { git clone --quiet https://github.com/Ton-Llop/Jaull.git $work }
git -C $work checkout --quiet $Commit
if ($LASTEXITCODE -ne 0) { throw "No s'ha pogut posar la còpia de Jaull al commit $Commit." }
Set-Location $work
@(
    "data: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    "commit de Jaull: $(git rev-parse --short HEAD)"
    "ram_lliure_gib: $(FreeGiB)"
) | Out-File -Encoding utf8 (Join-Path $out "estat-maquina.txt")
uv run jaull doctor 2>&1 | Out-File -Encoding utf8 (Join-Path $out "doctor.txt")

function Lists([string] $When) {
    foreach ($priority in @("speed", "balanced")) {
        uv run jaull recommend --use-case coding --priority $priority --language English `
            --commercial-use yes --json 2>$null | Out-File -Encoding utf8 (Join-Path $out "$When-$priority.jsonl")
        Log "llista $When $priority feta"
    }
}

$stopped = $false
try {
    Lists "abans"
    Get-ChildItem $out -Filter "abans-*.jsonl" |
        ForEach-Object { "$((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower())  $($_.Name)" } |
        Out-File -Encoding utf8 (Join-Path $out "llistes.sha256")

    $plans = uv run python scripts/tfg/compara_bucle.py $out --top3
    Log "plans a mesurar: $($plans -join '; ')"
    foreach ($plan in $plans) {
        $repo, $quant = $plan -split " "
        foreach ($i in 1..3) {
            if (GpuInUse) { $stopped = $true; Log "algú ha engegat un servidor: s'atura la prova"; break }
            Log "benchmark $repo $quant ($i/3)"
            uv run jaull benchmark $repo -q $quant --download 2>&1 |
                Out-File -Append -Encoding utf8 (Join-Path $out "benchmark.log")
            if ($LASTEXITCODE -ne 0) { Log "ha fallat (codi $LASTEXITCODE): es passa al pla següent"; break }
        }
        if ($stopped) { break }
    }

    if (-not $stopped) {
        Lists "despres"
        uv run python scripts/tfg/compara_bucle.py $out | Out-File -Encoding utf8 (Join-Path $out "comparacio.md")
    }
} finally {
    Set-Location $env:USERPROFILE
    # Keep what the run wrote (records, not models), then remove every file it created and restore the rest.
    $created = Get-ChildItem $data -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { -not $before.ContainsKey($_.FullName) -and $_.Name -ne "gpu-busy.lock" }
    foreach ($file in $created) {
        if ($file.Extension -ne ".gguf") {
            $target = Join-Path (Join-Path $out "registres") $file.FullName.Substring($data.Length + 1)
            New-Item -ItemType Directory -Force (Split-Path $target) | Out-Null
            Copy-Item $file.FullName $target
        }
        Remove-Item $file.FullName -Force
    }
    Log "fitxers creats per la prova i esborrats: $(@($created).Count) ($(@($created | Where-Object Extension -eq '.gguf').Count) models)"
    if (Test-Path $backup) { robocopy $backup $data /E /NFL /NDL /NJH /NJS /NP | Out-Null }
    Get-ChildItem $data -Recurse -Directory | Where-Object { -not $beforeDirs.ContainsKey($_.FullName) } |
        Sort-Object { $_.FullName.Length } -Descending |
        Where-Object { @(Get-ChildItem $_.FullName -Force).Count -eq 0 } | Remove-Item -Force
    $after = @{}
    Get-ChildItem $data -Recurse -File | Where-Object Name -ne "gpu-busy.lock" |
        ForEach-Object { $after[$_.FullName] = $_.Length }
    $missing = @($before.Keys | Where-Object { $_ -notlike "*gpu-busy.lock" -and $after[$_] -ne $before[$_] })
    Log "dades de Jaull restaurades: $($after.Count) fitxers, $($missing.Count) diferents de l'inici"
    Remove-Item -Recurse -Force $backup
    Remove-Item -Recurse -Force $work
    Log "còpia de Jaull de la prova esborrada. Resultats a $out"
}
