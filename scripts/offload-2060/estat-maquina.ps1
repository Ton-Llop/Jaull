# Record the machine state for the RTX 2060 offload campaign (native Windows PowerShell).
# usage: .\estat-maquina.ps1 -Out <folder>
# No user name, machine name or IP is written: paths under the profile become <user>.
param([Parameter(Mandatory = $true)][string]$Out)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force $Out | Out-Null
$runtime = Join-Path $env:LOCALAPPDATA "jaull\runtimes\llama.cpp\b11889-windows-x86_64-cuda"
$models = Join-Path $env:LOCALAPPDATA "jaull\models"
function Anon([string]$text) { $text.Replace($env:USERPROFILE, "C:\Users\<user>") }

$os = Get-CimInstance Win32_OperatingSystem
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
$smi = nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv,noheader,nounits
$cuda = (nvidia-smi | Select-String "CUDA UMD Version:\s*([\d.]+)").Matches.Groups[1].Value
# llama-server prints its version on stderr; cmd merges it so PowerShell does not stop on it.
$server = (cmd /c "`"$(Join-Path $runtime 'llama-server.exe')`" --version 2>&1" | Out-String).Trim() -replace "\s*\r?\n\s*", " | "
$apps = nvidia-smi --query-compute-apps=process_name --format=csv,noheader | ForEach-Object { Split-Path $_ -Leaf } | Sort-Object -Unique

$lines = @(
    "fecha=$(Get-Date -Format s)",
    "windows=$($os.Caption) build $($os.BuildNumber)",
    "cpu=$cpu",
    "ram_total_mib=$([int]($os.TotalVisibleMemorySize / 1024))",
    "ram_free_mib=$([int]($os.FreePhysicalMemory / 1024))"
)
Get-CimInstance Win32_PhysicalMemory | ForEach-Object { $lines += "dimm=$([int]($_.Capacity / 1GB)) GB $($_.ConfiguredClockSpeed) MT/s" }
Get-CimInstance Win32_PageFileUsage | ForEach-Object { $lines += "pagefile=$($_.Name) tam=$($_.AllocatedBaseSize) MiB" }
$lines += "plan_energia=$((powercfg /getactivescheme) -join ' ')"
$lines += "gpu(name, driver, total MiB, used MiB, free MiB)=$smi"
$lines += "cuda_umd=$cuda"
$lines += "llama_server=$server"
$lines += "llama_server_path=$(Anon $runtime)"
$lines += "gpu_apps_at_rest=$($apps -join ', ')"
$lines += "--- sha256 (hash, bytes, fichero)"
Get-ChildItem $models -Recurse -Filter *.gguf | Where-Object { $_.FullName -match "Qwen2\.5" } | ForEach-Object {
    $lines += "$((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower())  $($_.Length)  $($_.Name)"
}
$lines | Set-Content -Encoding utf8 (Join-Path $Out "estat-maquina.txt")
Get-Content (Join-Path $Out "estat-maquina.txt")
