# The B60 speeds of the memoria, measured again with Jaull's own protocol (llama_bench_v2: -fa off, fixed batches,
# five repetitions) on native Windows: three calls for each of the five models measured by hand in November. Then the
# Jaull data folder is put back as it was. Same safeguards as bucle-b60.ps1; run in a window agreed with the person
# who uses the server there:
#   powershell -NoProfile -ExecutionPolicy Bypass -File mesura-estricta-b60.ps1
param(
    [string] $Date = (Get-Date -Format "yyyyMMdd"),
    [string] $Commit = "837272563f85cd8518f6b5ef27bd98ddcc871977",
    [int] $MinFreeGiB = 8
)

# Native tools write progress to stderr; failures are checked by hand below.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$work = Join-Path $env:USERPROFILE "jaull-mesura"
$out = Join-Path $env:USERPROFILE "jaull-bucle-resultats\mesura-estricta-$Date\B60"
$data = Join-Path $env:LOCALAPPDATA "jaull"
$backup = Join-Path $out "copia-dades"

# The models already in Jaull's store go first; the rest are downloaded and removed at the end.
$plans = @(
    "unsloth/Qwen3.6-35B-A3B-GGUF IQ4_XS",
    "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF Q4_K_M",
    "ornith-ai/Ornith-1.5-9B-GGUF Q8_0",
    "unsloth/Qwen3.8-27B-GGUF Q4_K_M",
    "bartowski/Qwen2.5-32B-Instruct-GGUF Q4_K_M"
)

function Log([string] $Text) {
    $line = "$(Get-Date -Format 'HH:mm:ss') $Text"
    Write-Host $line
    $line | Out-File -Append -Encoding utf8 (Join-Path $out "registre.txt")
}

function FreeGiB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1) }

function GpuInUse { @(Get-Process -Name "llama-server", "llama-bench" -ErrorAction SilentlyContinue).Count -gt 0 }

if (Test-Path (Join-Path $out "registre.txt")) { throw "$out ja té una mesura" }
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

try {
    foreach ($plan in $plans) {
        $repo, $quant = $plan -split " "
        foreach ($i in 1..3) {
            if (GpuInUse) { Log "algú ha engegat un servidor: s'atura la prova"; break }
            Log "benchmark $repo $quant ($i/3)"
            uv run jaull benchmark $repo -q $quant --download 2>&1 |
                Out-File -Append -Encoding utf8 (Join-Path $out "benchmark.log")
            if ($LASTEXITCODE -ne 0) { Log "ha fallat (codi $LASTEXITCODE): es passa al pla següent"; break }
        }
        if (GpuInUse) { break }
        uv run jaull benchmark $repo -q $quant --history 2>&1 |
            Out-File -Append -Encoding utf8 (Join-Path $out "historial.txt")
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
