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

Measurements are added here after the preregistration commit.
