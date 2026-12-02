#!/usr/bin/env bash
# The campaign inside WSL/Linux, with the models the Windows half downloaded to C:\cpu-bench\models.
# Usage: campanya.sh [CASES_CSV] [OUT_DIR]
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cases=${1:-$here/../cases-v3.csv}
out=${2:-/mnt/c/cpu-bench/resultats-v3-wsl}
models=${MODELS_DIR:-/mnt/c/cpu-bench/models}
mkdir -p "$out"
{
  echo "data=$(date -Is)"
  echo "kernel=$(uname -r)"
  grep -m1 'model name' /proc/cpuinfo
  grep -E 'MemTotal|SwapTotal' /proc/meminfo
} > "$out/estat-maquina.txt"

tail -n +2 "$cases" | while IFS=, read -r id repo quant file ctx modes; do
  [[ -f $models/$file ]] || { echo "[$id] missing $file, skipped"; continue; }
  bash "$here/caso.sh" "$id" "$models/$file" "$ctx" "$out" || pkill -x llama-server
  echo "   pause of 15 s so the memory comes back ..."
  sleep 15
done
echo "WSL campaign finished: $out/resum.csv"
