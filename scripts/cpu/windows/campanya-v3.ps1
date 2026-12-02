# Campaign CPU 3 on this laptop, all in one: download, Windows half, WSL half, zip.
#   powershell -ExecutionPolicy Bypass -File C:\Users\Antoni\Desktop\Jaull\scripts\cpu\windows\campanya-v3.ps1
# Run it from a Windows terminal, not from WSL or a Claude session inside WSL: it shuts WSL down.
# It can be relaunched: downloads and finished halves are skipped.
param([string]$Root = 'C:\cpu-bench', [string]$Distro = 'Ubuntu-24.04', [switch]$OnlyWindows,
      [switch]$OnlyWsl)
$ErrorActionPreference = 'Stop'
$repo = Resolve-Path (Join-Path $PSScriptRoot '..\..\..')
$scripts = Join-Path $Root 'scripts'
New-Item -ItemType Directory -Force $scripts | Out-Null
Copy-Item (Join-Path $repo 'scripts\cpu\windows\*.ps1') $scripts -Force
Copy-Item (Join-Path $repo 'scripts\cpu\cases-v3.csv') $scripts -Force
Start-Transcript -Path (Join-Path $Root ("transcript-v3-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmm'))) -Append | Out-Null

Add-Type -Namespace Win -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Win.Power]::SetThreadExecutionState([uint32]2147483651) | Out-Null

try {
  Write-Host '=== 1/4 Download llama.cpp and the models ===' -ForegroundColor Green
  & (Join-Path $scripts '2-preparar.ps1') -Cases 'cases-v3.csv'

  if (-not $OnlyWsl) {
    if (Test-Path "$Root\resultats-v3-windows\resum.csv") {
      Write-Host 'Windows half already done (resultats-v3-windows\resum.csv): skipped.' -ForegroundColor Yellow
    } else {
      Write-Host '=== 2/4 Windows half (WSL off) ===' -ForegroundColor Green
      wsl --shutdown
      Start-Sleep -Seconds 10
      & (Join-Path $scripts '4-campanya.ps1') -Cases 'cases-v3.csv' -Out 'resultats-v3-windows'
    }
  }

  if (-not $OnlyWindows) {
    if (Test-Path "$Root\resultats-v3-wsl\resum.csv") {
      Write-Host 'WSL half already done (resultats-v3-wsl\resum.csv): skipped.' -ForegroundColor Yellow
    } else {
      Write-Host '=== 3/4 WSL half (fresh WSL, nothing else open in it) ===' -ForegroundColor Green
      wsl --shutdown
      Start-Sleep -Seconds 10
      $linux = '/mnt/c/' + ($repo.Path.Substring(3) -replace '\\', '/') + '/scripts/cpu/linux'
      wsl -d $Distro -- bash "$linux/campanya.sh" "$linux/../cases-v3.csv" /mnt/c/cpu-bench/resultats-v3-wsl
      wsl --shutdown
    }
  }

  Write-Host '=== 4/4 Zip ===' -ForegroundColor Green
  $zip = "$Root\cpu-v3-$(Get-Date -Format 'yyyyMMdd-HHmm').zip"
  Compress-Archive -Path "$Root\resultats-v3-windows", "$Root\resultats-v3-wsl", "$Root\estat-maquina.txt" -DestinationPath $zip -Force
  Write-Host "DONE: $zip" -ForegroundColor Green
  try { [console]::Beep(880, 400); [console]::Beep(1175, 600) } catch { }
} finally {
  [Win.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
  Stop-Transcript | Out-Null
}
