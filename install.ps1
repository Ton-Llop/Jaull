# Installs the Jaull desktop app on Windows, for this user and without administrator rights:
# the latest installer from GitHub Releases, checked against its published SHA-256, run silently.
#
#   powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/Ton-Llop/Jaull/master/install.ps1 -OutFile ([IO.Path]::GetTempPath() + 'jaull-install.ps1'); & ([IO.Path]::GetTempPath() + 'jaull-install.ps1')"
#
# Saved to a file and run, not piped into iex: on some PCs `irm ... | iex` got an empty string.
#
# Reading this file first is a good idea; it only downloads and runs Jaull-Setup.exe.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is much slower with the progress bar
$base = 'https://github.com/Ton-Llop/Jaull/releases/latest/download'
if ($env:JAULL_RELEASE_URL) { $base = $env:JAULL_RELEASE_URL }   # to test a build before publishing it
$setup = Join-Path $env:TEMP 'Jaull-Setup.exe'

Write-Host 'Downloading the Jaull installer (about 140 MB)...'
Invoke-WebRequest "$base/Jaull-Setup.exe" -OutFile $setup -UseBasicParsing
$raw = (Invoke-WebRequest "$base/SHA256SUMS.txt" -UseBasicParsing).Content
# GitHub serves release files as binary, so Windows PowerShell hands back bytes, not text.
$sums = if ($raw -is [byte[]]) { [Text.Encoding]::ASCII.GetString($raw) } else { [string]$raw }
$pattern = '^\s*([0-9a-f]{64})\s+\*?Jaull-Setup\.exe\s*$'
$line = ($sums -split "`r?`n") | Where-Object { $_ -match $pattern } | Select-Object -First 1
if (-not $line -or $line -notmatch $pattern) { throw 'SHA256SUMS.txt has no entry for Jaull-Setup.exe; nothing was installed.' }
$expected = $Matches[1]
$actual = (Get-FileHash $setup -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $expected) {
    Remove-Item $setup -Force
    throw "The download does not match its SHA-256 ($actual, expected $expected); nothing was installed."
}

Write-Host 'Installing for this user...'
$process = Start-Process $setup -ArgumentList '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART' -Wait -PassThru
Remove-Item $setup -Force
if ($process.ExitCode -ne 0) { throw "The installer ended with code $($process.ExitCode)." }
Write-Host 'Jaull is installed: open it from the Start menu.' -ForegroundColor Green
