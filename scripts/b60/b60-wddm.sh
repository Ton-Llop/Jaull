#!/bin/bash
# VRAM of llama-server read from Windows' WDDM counters, against llama.cpp's own buffer report.
# docs/TFG/vram-wddm-b60.md has the results of 2026-12-01.
#
# usage: bash b60-wddm.sh <context> [extra llama-server flags]
#   bash b60-wddm.sh 8192             # llama.cpp's default slots (4)
#   bash b60-wddm.sh 8192 -np 1 -v    # one slot, with the buffer breakdown in the log
#
# Run it from WSL2 on the Windows PC with the B60. It starts llama-server.exe (native Windows,
# Vulkan) through WSL interop, waits until it listens, reads the counters for its pid (one row
# per adapter), prints llama.cpp's buffer lines and stops it. It never touches a llama-server
# it did not start, and stops its own on Ctrl+C, on exit, or when free RAM drops below 2 GiB.
# It leaves C:\Users\Public\wddm.ps1 behind (the counter reader); remove it when done.
set -u
cd /mnt/c
PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
TL=/mnt/c/Windows/System32/tasklist.exe
TK=/mnt/c/Windows/System32/taskkill.exe
MODEL='C:\llama-win\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf'
CTX=${1:-8192}
shift || true
LOG=/tmp/b60-wddm-$CTX.log
LPID=""
# Windows in Spanish writes 4,8: awk wants 4.8.
free_gib() { $PS -NoProfile -Command "[math]::Round((Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue/1024,1)" | tr -d '\r' | tr ',' '.'; }
# Ctrl+C or any exit: stop the llama-server this script started, and only that one.
cleanup() { if [ -n "$LPID" ]; then $TK /PID "$LPID" /F >/dev/null 2>&1; echo "llama-server $LPID stopped."; fi; }
trap cleanup EXIT
trap 'exit 130' INT
if $TL | grep -qi llama-server; then echo "A llama-server is already running: nothing done."; exit 1; fi
echo "=== context $CTX $* === free RAM before: $(free_gib) GiB"
nohup /mnt/c/llama-win/llama-server.exe -m "$MODEL" -dev Vulkan1 -ngl 999 -c "$CTX" -lm dio "$@" --port 8099 \
    > "$LOG" 2>&1 < /dev/null &
sleep 3
LPID=$($TL /FI "IMAGENAME eq llama-server.exe" /FO CSV /NH | head -1 | cut -d'"' -f4)
echo "pid $LPID"
for _ in $(seq 1 36); do
  sleep 5
  F=$(free_gib); echo "  free RAM: $F GiB"
  if awk "BEGIN{exit !($F < 2)}"; then echo "Free RAM too low: stopping it."; exit 1; fi
  grep -qi "listening" "$LOG" && break
done
grep -i "listening\|error" "$LOG" | tail -2
sleep 3
cat > /mnt/c/Users/Public/wddm.ps1 <<'PS1'
param([int]$Id)
Get-Counter "\GPU Process Memory(pid_$($Id)_*)\Dedicated Usage","\GPU Process Memory(pid_$($Id)_*)\Shared Usage" | ForEach-Object { $_.CounterSamples } | Select-Object InstanceName, @{n='Counter';e={($_.Path -split '\\')[-1]}}, @{n='MiB';e={[math]::Round($_.CookedValue/1MB)}} | Format-Table -AutoSize | Out-String -Width 200
PS1
echo "--- WDDM (Windows) ---"
$PS -NoProfile -ExecutionPolicy Bypass -File 'C:\Users\Public\wddm.ps1' -Id "$LPID"
echo "--- llama.cpp ---"
grep -iE "buffer size|offloaded" "$LOG"
