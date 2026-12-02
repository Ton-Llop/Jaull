#!/usr/bin/env bash
# One case on Linux/WSL: llama-server on the CPU, wait for the load, generate 128 tokens, save everything.
# Same columns as scripts/cpu/windows/3-caso.ps1; the swap stands for the Windows page file.
# Usage: caso.sh ID MODEL CTX OUT_DIR
set -uo pipefail
id=$1 model=$2 ctx=$3 out=$4
tokens=128 min_free=400 max_swap_grow=3000 load_timeout=400 gen_timeout=300 port=8099
server=${LLAMA_SERVER:-$(find "$HOME/.local/share/jaull/runtimes/llama.cpp" -name llama-server -path '*b11889*' | head -1)}
[[ -x $server ]] || { echo "llama-server b11889 not found"; exit 2; }
pgrep -x llama-server >/dev/null && { echo "a llama-server is already running"; exit 2; }
[[ -f $model ]] || { echo "missing model: $model"; exit 2; }

avail() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
swap_used() { awk '/SwapTotal/ {t=$2} /SwapFree/ {f=$2} END {print int((t-f)/1024)}' /proc/meminfo; }

dir="$out/$id-nommap-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$dir"
echo "seg,disponible_mib,swap_mib,servidor_rss_mib" > "$dir/ram.csv"
avail0=$(avail) swap0=$(swap_used)
min_avail=$avail0 max_swap=$swap0 max_rss=0 abort="" pid="" t0=$(date +%s)
echo "[$id nommap ctx=$ctx] available before: $avail0 MiB"

sample() {
  local a s r=0
  a=$(avail); s=$(swap_used)
  [[ -n $pid && -r /proc/$pid/status ]] && r=$(awk '/VmRSS/ {print int($2/1024)}' "/proc/$pid/status")
  echo "$(( $(date +%s) - t0 )),$a,$s,${r:-0}" >> "$dir/ram.csv"
  (( a < min_avail )) && min_avail=$a
  (( s > max_swap )) && max_swap=$s
  (( ${r:-0} > max_rss )) && max_rss=${r:-0}
  if (( a < min_free )); then abort="disponible $a MiB < $min_free MiB"
  elif (( s - swap0 > max_swap_grow )); then abort="swap +$(( s - swap0 )) MiB"; fi
}

loaded=0 generated=0 load_s=""
"$server" -m "$model" -c "$ctx" -np 1 -t 6 -lv 4 --host 127.0.0.1 --port "$port" -lm none \
  > "$dir/stdout.log" 2> "$dir/server.log" &
pid=$!
while (( $(date +%s) - t0 < load_timeout )); do
  sample
  [[ -n $abort ]] && break
  kill -0 "$pid" 2>/dev/null || break
  curl -sf -m 3 "http://127.0.0.1:$port/health" >/dev/null && { loaded=1; break; }
  sleep 1
done
(( loaded == 0 )) && [[ -z $abort ]] && kill -0 "$pid" 2>/dev/null && abort="load timeout (${load_timeout} s)"
(( loaded == 1 )) && load_s=$(( $(date +%s) - t0 ))

if (( loaded == 1 )) && [[ -z $abort ]]; then
  body='{"prompt":"Explain in detail how a transformer language model generates text, step by step.","n_predict":'$tokens',"temperature":0,"ignore_eos":true,"cache_prompt":false}'
  curl -s -m "$gen_timeout" -X POST -H 'Content-Type: application/json' -d "$body" \
    "http://127.0.0.1:$port/completion" > "$dir/response.json" &
  cpid=$!
  while kill -0 "$cpid" 2>/dev/null; do
    sample
    [[ -n $abort ]] && { kill "$cpid" 2>/dev/null; break; }
    sleep 1
  done
  sample
fi
exit_code=""
if kill -0 "$pid" 2>/dev/null; then kill "$pid"; wait "$pid" 2>/dev/null; else wait "$pid"; exit_code=$?; fi
sleep 3

read -r tok tg pp < <(python3 - "$dir/response.json" <<'PY'
import json, sys
try:
    j = json.load(open(sys.argv[1]))
    t = j["timings"]
    print(j["tokens_predicted"], f"{t['predicted_per_second']:.2f}", f"{t['prompt_per_second']:.2f}")
except Exception:
    print("", "", "")
PY
)
[[ -n ${tok:-} && ${tok:-0} -ge 1 ]] && generated=1
(( loaded == 0 )) && [[ -z $abort ]] && abort="server exited without loading (exit $exit_code)"
(( loaded == 1 && generated == 0 )) && [[ -z $abort ]] && abort="no generation (timeout or crash)"

read -r bm bk bc bt < <(python3 - "$dir/server.log" <<'PY'
import re, sys
sums = {"model": 0.0, "KV": 0.0, "compute": 0.0, "RS": 0.0}
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"(model|KV|compute|RS) buffer size\s*=\s*([0-9.]+)\s*MiB", line)
    if m:
        sums[m.group(1)] += float(m.group(2))
total = sum(sums.values())
print(f"{sums['model']:.1f} {sums['KV'] + sums['RS']:.1f} {sums['compute']:.1f} {total:.1f}")
PY
)
grep -E 'buffer size|n_ctx|error|failed|out of memory' "$dir/server.log" > "$dir/memlines.txt"

cat > "$dir/summary.txt" <<EOF
id=$id
mode=nommap
ctx=$ctx
model=$(basename "$model")
disponible_abans_mib=$avail0
disponible_min_mib=$min_avail
swap_abans_mib=$swap0
swap_max_mib=$max_swap
servidor_rss_max_mib=$max_rss
carregat=$loaded
generat=$generated
tokens=${tok:-}
tok_s_generacio=${tg:-}
tok_s_prompt=${pp:-}
carrega_s=$load_s
buffer_model_mib=$bm
buffer_kv_mib=$bk
buffer_compute_mib=$bc
buffer_total_mib=$bt
aturat=$abort
exit_code=$exit_code
EOF
csv="$out/resum.csv"
[[ -f $csv ]] || echo "id,mode,ctx,disponible_abans,disponible_min,pagefile_abans,pagefile_max,carregat,generat,tok_s_generacio,tok_s_prompt,buffer_model,buffer_kv,buffer_compute,buffer_total,aturat,carpeta" > "$csv"
echo "$id,nommap,$ctx,$avail0,$min_avail,$swap0,$max_swap,$loaded,$generated,${tg:-},${pp:-},$bm,$bk,$bc,$bt,\"$abort\",$dir" >> "$csv"
echo "[$id] loaded=$loaded generated=$generated tok/s=${tg:-} buffers=$bt MiB min available=$min_avail MiB $abort"
