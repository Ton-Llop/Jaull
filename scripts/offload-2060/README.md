# RTX 2060 offload campaign

Scripts for measuring how Jaull places a GGUF model that does not fit whole on a 6 GiB RTX 2060 (partial offload), with the
code and formula as they are at the preregistration commit. Preregistration:
[`docs/TFG/preregistre-offload-2060.md`](../../docs/TFG/preregistre-offload-2060.md). Evidence:
`validation/offload-2060-<date>/`.

## Cases

[`cases.csv`](cases.csv): a control that fits (C0, Qwen2.5-3B Q4_K_M at 4,096), the B001-R8/R9 reference model at four
contexts (O1 to O4, Qwen2.5-7B Q4_K_M at 4,096 to 32,768) and a heavy offload (O5, Qwen2.5-14B Q4_K_M at 4,096). The 7B and
14B come from bartowski because the official Qwen Q4_K_M files are split in parts, which Jaull cannot download for serving.

## Requirements

- Native Windows with an NVIDIA GPU and nothing else using it (close games, browsers and chat apps).
- llama.cpp b11889 CUDA, installed with `uv run jaull runtime install --backend cuda`.
- A Windows virtual environment for Jaull. Running from a WSL checkout works if the environment lives on the Windows side:
  `$env:UV_PROJECT_ENVIRONMENT = "$env:LOCALAPPDATA\jaull-offload-venv"`.

## Steps

1. Machine state, from the repository root in PowerShell:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\offload-2060\estat-maquina.ps1 -Out validation\offload-2060-<date>
   ```

   It writes OS, CPU, RAM, driver, CUDA, llama.cpp build, free VRAM at rest, the processes on the GPU and the SHA-256 of the
   GGUF files. Paths under the user profile are written as `C:\Users\<user>`.

2. Predictions, before measuring anything:

   ```powershell
   uv run --locked python scripts/offload-2060/predict.py --out validation/offload-2060-<date>/predicciones
   ```

   For each case it saves `jaull estimate --device gpu --json`, the same with `--device auto` (its runtime recommendation holds
   the `-ngl` Jaull picks when the model needs offload) and the plan `jaull serve start` would launch, taken from
   `AdvisorService.plan_server` without starting anything. Planning needs the GGUF on disk, so it downloads and verifies the
   file if missing. `predicciones.csv` sums it up, with the free VRAM right before each case.

3. Measurements: one case at a time, after the preregistration is committed. The method is in the preregistration.

## Notes

- `jaull serve start` has no JSON output and only plans models that fit whole on the GPU (or CPU-only), so for O1 to O5 it
  refuses the model. The `-ngl` under test is the one from `jaull estimate --device auto`.
- The `-ngl` Jaull emits is not its count of transformer blocks on the GPU (23 blocks give `-ngl 26` for the 7B at 4,096).
  Measurements record llama.cpp's own `offloaded N/M layers` line.
