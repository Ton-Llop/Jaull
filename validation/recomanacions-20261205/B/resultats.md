# Resultats de B

## N1

Millor observat: Qwen3-VL-8B-Instruct-Q4_K_M.gguf · 42/50 (71 a 92 %)

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Meta-Llama-3.1-8B-Instruct-Q3_K_M.gguf | funciona | 52.8 | 36/50 (58 a 83 %) |
| Jaull | 2 | qwen2.5-7b-instruct-q3_k_m.gguf | funciona | 53.3 | 34/50 (54 a 79 %) |
| Jaull | 3 | Qwen3.5-9B-Q3_K_M.gguf | funciona | 46.4 | 40/50 (67 a 89 %) |
| llmfit | 1 | Qwen2.5-14B-Instruct-1M-Q2_K.gguf | sense marge de VRAM | — | — |
| llmfit | 2 | nico248000000000/Qwen2.5-14B-Instruct-cyber | sense GGUF | — | — |
| llmfit | 3 | Qwen2.5-14B-Instruct-Q2_K.gguf | sense marge de VRAM | — | — |
| R1 | 1 | Qwen3.5-9B-Q3_K_M.gguf | funciona | 46.4 | 40/50 (67 a 89 %) |
| R2 | 1 | Qwen3.5-9B-Q3_K_M.gguf | funciona | 46.4 | 40/50 (67 a 89 %) |
| canirun.ai | 1 | Qwen3.5-9B-Q4_K_M.gguf | funciona | 42.0 | 41/50 (69 a 90 %) |
| canirun.ai | 2 | Qwen3-VL-8B-Instruct-Q4_K_M.gguf | funciona | 48.2 | 42/50 (71 a 92 %) |
| canirun.ai | 3 | Bonsai-27B-Q1_0.gguf | funciona | 45.1 | 37/50 (60 a 84 %) |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 3 de 3 | sí | 52.8 | 36/50 (58 a 83 %) | tan bo | fitxer | 49.9 s |
| llmfit | 0 de 3 | no | — | — | no | quantització | 8.0 s |
| canirun.ai | 3 de 3 | sí | 42.0 | 41/50 (69 a 90 %) | tan bo | quantització | — |
| R1 | 1 de 1 | sí | 46.4 | 40/50 (67 a 89 %) | tan bo | fitxer | — |
| R2 | 1 de 1 | sí | 46.4 | 40/50 (67 a 89 %) | tan bo | fitxer | — |

## N2

Millor observat: Qwen3.5-9B-Q3_K_M.gguf · 39/40 (87 a 100 %)

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Meta-Llama-3.1-8B-Instruct-Q3_K_M.gguf | funciona | 52.8 | 33/40 (68 a 91 %) |
| Jaull | 2 | qwen2.5-coder-7b-instruct-q3_k_m.gguf | funciona | 53.3 | 38/40 (83 a 99 %) |
| Jaull | 3 | Qwen3.5-9B-Q3_K_M.gguf | funciona | 46.4 | 39/40 (87 a 100 %) |
| llmfit | 1 | Qwen2.5-Coder-3B-Instruct-Q8_0.gguf | funciona | 65.3 | 39/40 (87 a 100 %) |
| llmfit | 2 | Qwen2.5-Coder-3B-Q8_0.gguf | funciona | 65.0 | 34/40 (71 a 93 %) |
| llmfit | 3 | ryzdfm/qwen2.5-coder-3b-claude_opus_4.6-distilled | sense GGUF | — | — |
| R1 | 1 | Qwen3.5-9B-Q3_K_M.gguf | funciona | 46.4 | 39/40 (87 a 100 %) |
| R2 | 1 | Qwen3.5-9B-Q3_K_M.gguf | funciona | 46.4 | 39/40 (87 a 100 %) |
| canirun.ai | 1 | Qwen3.5-9B-Q4_K_M.gguf | funciona | 42.0 | 38/40 (83 a 99 %) |
| canirun.ai | 2 | Qwen3-VL-8B-Instruct-Q4_K_M.gguf | funciona | 48.2 | 37/40 (80 a 97 %) |
| canirun.ai | 3 | Bonsai-27B-Q1_0.gguf | funciona | 45.1 | 38/40 (83 a 99 %) |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 3 de 3 | sí | 52.8 | 33/40 (68 a 91 %) | tan bo | fitxer | 23.2 s |
| llmfit | 2 de 3 | sí | 65.3 | 39/40 (87 a 100 %) | tan bo | fitxer | 8.1 s |
| canirun.ai | 3 de 3 | sí | 42.0 | 38/40 (83 a 99 %) | tan bo | quantització | — |
| R1 | 1 de 1 | sí | 46.4 | 39/40 (87 a 100 %) | tan bo | fitxer | — |
| R2 | 1 de 1 | sí | 46.4 | 39/40 (87 a 100 %) | tan bo | fitxer | — |

## Hipòtesis en aquesta màquina

- H1 (tots els tres primers de Jaull funcionen): es compleix
- H2 (llmfit o canirun.ai en recomanen algun que no funciona): es compleix
- H3 (el primer de Jaull és tan bo com el millor): 2 de 2 necessitats; la hipòtesi en demana 4 de 6 sumant les tres màquines
- H4 (R2 recomana algun model que no funciona): no es compleix
