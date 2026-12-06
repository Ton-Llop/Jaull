# Recomanacions a la màquina B (5 de desembre de 2026)

Màquina B del [preregistre](../../../docs/TFG/preregistre-recomanacions.md): AMD Ryzen 7 5800X, 32 GiB de RAM, NVIDIA
RTX 4060 de 8 GiB, Windows 11 natiu, llama.cpp b11889 CUDA. Estat de la màquina a `estat-maquina.txt`.

Els fitxers, la manera de generar-los i els aclariments 1 a 7 són els mateixos que a la
[màquina A](../A/README.md). Les mesures de la primera nit també es van fer a la CPU per l'error del `-1` i són a
`mesures-invalides/cpu-per-error-ngl/`.

## canirun.ai

La web va detectar sola la RTX 4060 de 8 GB (~272 GB/s); la RAM la mostra arrodonida a 32 GB, no la xifra exacta
(31,9 GiB). La llista és la mateixa que a A (Qwen 3.5 9B Q4_K_M,
Qwen3-VL 8B Q4_K_M i Bonsai 27B Q1_0, tots tres a la GPU), i els fitxers també.

## Substitucions de fitxer (llmfit)

| Recomanació | Fitxer mesurat | Per què |
|---|---|---|
| `mlx-community/Qwen2.5-14B-Instruct-1M-bf16` (Q2_K) | bartowski Qwen2.5-14B-Instruct-1M Q2_K | Pesos MLX; mateix model en GGUF |
| `nico248000000000/Qwen2.5-14B-Instruct-cyber` (Q2_K) | cap | L'únic GGUF públic només té BF16 i Q4_K_M (8,4 GiB): no hi ha Q2_K. Compta com que no funciona |
| `mlx-community/Qwen2.5-14B-Instruct-4bit` (Q2_K) | bartowski Qwen2.5-14B-Instruct Q2_K | Pesos MLX; mateix model en GGUF |
| `Qwen/Qwen2.5-Coder-3B-Instruct` | unsloth Q8_0 | El de l'ordre del mateix llmfit |
| `unsloth/Qwen2.5-Coder-3B-bnb-4bit` | bartowski Qwen2.5-Coder-3B Q8_0 | bnb-4bit del model base (no instruct); unsloth no en té GGUF |
| `ryzdfm/qwen2.5-coder-3b-claude_opus_4.6-distilled` | cap | Només safetensors |

R1 i R2 coincideixen amb el tercer de Jaull (Qwen3.5-9B Q3_K_M): a 9B hi ha també un pla IQ2_M, i l'empat es resol pel
fitxer més gran.
