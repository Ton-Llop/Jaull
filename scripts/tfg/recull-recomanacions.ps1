# Collects the Jaull and llmfit lists of docs/TFG/preregistre-recomanacions.md (section 4.1) on one
# machine, before anything is downloaded or measured. canirun.ai stays manual (screenshots).
#   powershell -ExecutionPolicy Bypass -File scripts\tfg\recull-recomanacions.ps1 -Machine B
param(
    [Parameter(Mandatory)] [ValidateSet("A", "B", "C")] [string] $Machine,
    [string] $Date = (Get-Date -Format "yyyyMMdd")
)
$ErrorActionPreference = "Stop"
$inv = [Globalization.CultureInfo]::InvariantCulture
$out = "validation\recomanacions-$Date\$Machine"
New-Item -ItemType Directory -Force $out | Out-Null

$os = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$state = @(
    "# Màquina $Machine, abans de recollir les recomanacions"
    "data: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    "sistema: $($os.Caption) $($os.Version)"
    "cpu: $($cpu.Name.Trim()) ($($cpu.NumberOfCores) nuclis, $($cpu.NumberOfLogicalProcessors) fils)"
    "ram_total_mib: $([int]($os.TotalVisibleMemorySize / 1024))"
    "ram_lliure_mib: $([int]($os.FreePhysicalMemory / 1024))"
)
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $state += "gpu (nom, controlador, total MiB, lliure MiB): " + (nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader)
}
$state += "JAULL_GPU_MEMORY_GIB: $(if ($env:JAULL_GPU_MEMORY_GIB) { $env:JAULL_GPU_MEMORY_GIB } else { '(no definida)' })"
$state += ""
$state += "processos amb més memòria (MiB):"
$state += Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First 12 |
    ForEach-Object { "  {0,-30} {1,6}" -f $_.ProcessName, [int]($_.WorkingSet64 / 1MB) }
$state | Out-File -Encoding utf8 "$out\estat-maquina.txt"

$times = @("commit de Jaull: $(git rev-parse --short HEAD)", "$(llmfit --version)")
foreach ($n in @(@("N1", "general_chat", "chat"), @("N2", "coding", "coding"))) {
    $t = Measure-Command {
        uv run jaull recommend --use-case $n[1] --priority balanced --language English `
            --commercial-use no --json 2>$null | Out-File -Encoding utf8 "$out\jaull-$($n[0]).jsonl"
    }
    $times += "jaull $($n[0]): $($t.TotalSeconds.ToString('0.0', $inv)) s"
    $t = Measure-Command {
        llmfit --max-context 8192 recommend -n 3 --use-case $n[2] --runtime llamacpp `
            --output-llamacpp 2>$null | Out-File -Encoding utf8 "$out\llmfit-$($n[0]).json"
    }
    $times += "llmfit $($n[0]): $($t.TotalSeconds.ToString('0.0', $inv)) s"
}
$times | Out-File -Encoding utf8 "$out\temps.txt"
Get-Content "$out\temps.txt"
Write-Host "Fet: $out. Ara canirun.ai al navegador (captures a $out) i tanca'l abans de mesurar."
