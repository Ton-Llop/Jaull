# RTX 2060 offload evidence (offload-2060-20261129)

Evidence behind [`preregistre-offload-2060.md`](../../docs/TFG/preregistre-offload-2060.md). Hardware: Ryzen 5 3600,
16 GiB RAM, RTX 2060 6 GiB, native Windows 11, llama.cpp b11889 CUDA. Scripts: [`scripts/offload-2060/`](../../scripts/offload-2060/README.md).

## Files

| File | Contents |
|---|---|
| `estat-maquina.txt` | OS, CPU, RAM, driver, CUDA, llama.cpp build, free VRAM at rest, processes on the GPU, GGUF SHA-256. |
| `predicciones/commit.txt` | Jaull commit used for the predictions, and whether `src/` had local changes. |
| `predicciones/<case>-estimate.json` | `jaull estimate --device gpu --json`. |
| `predicciones/<case>-estimate-auto.json` | `jaull estimate --device auto --json`, with the `-ngl` Jaull recommends. |
| `predicciones/<case>-plan.json` | What `jaull serve start` would launch, or why it refuses. |
| `predicciones/predicciones.csv` | One row per case with the numbers above. |

| `mediciones/C0-serve-start/` | Output of a real `jaull serve start` for C0, free VRAM before, and the 32-token request. |
| `mediciones/serve-refusals/` | Output and exit code of `jaull serve start` for O1 to O5 (all refused, exit 6). |
| `mediciones/<case>-ngl<N>[-fill\|-serve]/` | One llama-server run: `server.log` (`-lv 4`, memory breakdown), `vram.csv` (nvidia-smi each second), `ram.csv` (available RAM and server private memory each second), `summary.json`. `-fill` is level 3; `-serve` is C0 with the `serve start` argv. |
| `mediciones/<case>-ngl<N>-bench/` | `llama-bench -p 512 -n 128 -r 3 -o json` and its stderr. One per distinct `-ngl`; the `-ngl 29` bench is filed under O1 and serves O1 to O4 (llama-bench ignores the case context). |

Measured 2026-11-30 on the same machine, after the preregistration commit `0f5b8eb`. Results:
[`resultados-offload-2060.md`](../../docs/TFG/resultados-offload-2060.md). Paths are anonymized as `C:\Users\<user>`.
