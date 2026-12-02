# CPU validation evidence (cpu-v3-20261202)

Raw measurements behind [`resultados-cpu-3.md`](../../docs/TFG/resultados-cpu-3.md),
preregistered in [`preregistre-cpu-3.md`](../../docs/TFG/preregistre-cpu-3.md).
Each `resultats-*.txt` holds one section per run, headed `==== <case>-<mode>-<date>-<time> ====`.
Hardware: Ryzen 5 5500U, 15.7 GiB RAM, llama.cpp b11889 CPU only, `-lm none`.
The predictions (Jaull and llmfit, committed before measuring) are in
[`predicciones/`](predicciones/), the machine state and model SHA-256 values in
[`estat-maquina.txt`](estat-maquina.txt). Score with `uv run python scripts/cpu/score_v3.py`.

## Files

| File | Contents |
|---|---|
| `resultats-windows.txt` | native Windows, WSL shut down; free RAM is Windows AvailableMBytes (13 runs) |
| `resultats-wsl.txt` | WSL2 Ubuntu 24.04 (7.6 GiB limit), fresh; free RAM is Linux MemAvailable (13 runs); `pagefile` columns hold the swap |

## Index

All values in MiB except tok/s. **Stopped** means the script stopped the server at its own
safety limit (free RAM below 400 MiB), which the authors set; it does not prove the model could
not run.

| Run | Free before | Min free | Loaded | Generated | tok/s | Buffers | Stopped |
|---|---:|---:|:-:|:-:|---:|---:|---|
| windows: M01 (ctx 32768) | 9366 | 7501 | 1 | 1 | 39.24 | 1,886.8 |  |
| windows: M02 (ctx 8192) | 9415 | 6663 | 1 | 1 | 11.28 | 2,362.7 |  |
| windows: M03 (ctx 8192) | 9037 | 6162 | 1 | 1 | 10.87 | 2,900.4 |  |
| windows: M04 (ctx 4096) | 9093 | 5290 | 1 | 1 | 9.00 | 3,899.7 |  |
| windows: M05 (ctx 32768) | 9276 | 3733 | 1 | 1 | 10.86 | 5,612.4 |  |
| windows: M06 (ctx 8192) | 9347 | 4081 | 1 | 1 | 5.19 | 5,325.5 |  |
| windows: M07 (ctx 8192) | 9384 | 3540 | 1 | 1 | 4.83 | 5,841.3 |  |
| windows: M08 (ctx 2048) | 9339 | 1952 | 1 | 1 | 3.07 | 7,510.5 |  |
| windows: M09 (ctx 65536) | 9534 | 515 | 1 | 1 | 10.71 | 9,228.4 |  |
| windows: M10 (ctx 32768) | 9769 | 1497 | 1 | 1 | 5.17 | 8,421.5 |  |
| windows: M11 (ctx 32768) | 9814 | 968 | 1 | 1 | 4.84 | 8,937.3 |  |
| windows: M12 (ctx 16384) | 9880 | 91 | 0 | 0 |  | 10,212.5 | disponible 91 MiB < 400 MiB |
| windows: M13 (ctx 65536) | 10013 | 3 | 0 | 0 |  | 12,877.3 | disponible 3 MiB < 400 MiB |
| wsl: M01 (ctx 32768) | 7020 | 5206 | 1 | 1 | 24.41 | 1886.8 |  |
| wsl: M02 (ctx 8192) | 7081 | 4732 | 1 | 1 | 10.39 | 2362.7 |  |
| wsl: M03 (ctx 8192) | 7077 | 4140 | 1 | 1 | 10.07 | 2900.4 |  |
| wsl: M04 (ctx 4096) | 7066 | 3198 | 1 | 1 | 8.68 | 3899.7 |  |
| wsl: M05 (ctx 32768) | 7069 | 1469 | 1 | 1 | 10.02 | 5612.4 |  |
| wsl: M06 (ctx 8192) | 7068 | 1815 | 1 | 1 | 4.73 | 5325.5 |  |
| wsl: M07 (ctx 8192) | 7064 | 1238 | 1 | 1 | 4.60 | 5841.3 |  |
| wsl: M08 (ctx 2048) | 7067 | 355 | 0 | 0 |  | 6993.5 | disponible 355 MiB < 400 MiB |
| wsl: M09 (ctx 65536) | 7076 | 221 | 0 | 0 |  | 9086.4 | disponible 221 MiB < 400 MiB |
| wsl: M10 (ctx 32768) | 7075 | 133 | 0 | 0 |  | 8265.5 | disponible 133 MiB < 400 MiB |
| wsl: M11 (ctx 32768) | 7077 | 90 | 0 | 0 |  | 8781.3 | disponible 90 MiB < 400 MiB |
| wsl: M12 (ctx 16384) | 7085 | 392 | 0 | 0 |  | 6993.5 | disponible 392 MiB < 400 MiB |
| wsl: M13 (ctx 65536) | 7071 | 103 | 0 | 0 |  | 12877.3 | disponible 103 MiB < 400 MiB |
