# Resultats de A

## N1

Millor observat: Qwen3.5-4B-Q5_K_M.gguf · 43/50 (74 a 93 %)

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Yi-1.5-6B-Chat.Q3_K_M.gguf | funciona | 58.5 | 17/50 (22 a 48 %) |
| Jaull | 2 | Qwen3.5-4B-Q5_K_M.gguf | funciona | 68.1 | 43/50 (74 a 93 %) |
| Jaull | 3 | qwen2.5-3b-instruct-q5_k_m.gguf | funciona | 93.5 | 28/50 (42 a 69 %) |
| llmfit | 1 | Llama-3.3-70B-Instruct-Q2_K.gguf | no carrega | — | — |
| llmfit | 2 | r-karra/gemma-4-kjv-bible-instruct | sense GGUF | — | — |
| llmfit | 3 | llama3.2-typhoon2-3b-instruct.Q8_0.gguf | funciona | 72.7 | 32/50 (50 a 76 %) |
| R1 | 1 | Yi-1.5-6B-Chat.Q3_K_M.gguf | funciona | 58.5 | 17/50 (22 a 48 %) |
| R2 | 1 | Yi-1.5-6B-Chat.Q3_K_M.gguf | funciona | 58.5 | 17/50 (22 a 48 %) |
| canirun.ai | 1 | Qwen3.5-9B-Q4_K_M.gguf | sense marge de VRAM | — | — |
| canirun.ai | 2 | Qwen3-VL-8B-Instruct-Q4_K_M.gguf | sense marge de VRAM | — | — |
| canirun.ai | 3 | Bonsai-27B-Q1_0.gguf | funciona | 25.6 | 36/50 (58 a 83 %) |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 3 de 3 | sí | 58.5 | 17/50 (22 a 48 %) | 52 punts per sota | fitxer | 59.1 s |
| llmfit | 1 de 3 | no | — | — | no | quantització | 6.0 s |
| canirun.ai | 1 de 3 | no | — | — | no | quantització | — |
| R1 | 1 de 1 | sí | 58.5 | 17/50 (22 a 48 %) | 52 punts per sota | fitxer | — |
| R2 | 1 de 1 | sí | 58.5 | 17/50 (22 a 48 %) | 52 punts per sota | fitxer | — |

## N2

Millor observat: Qwen2.5-Coder-3B-Instruct-Q8_0.gguf · 39/40 (87 a 100 %)

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Qwen3.5-4B-Q5_K_M.gguf | funciona | 68.1 | 36/40 (77 a 96 %) |
| Jaull | 2 | qwen2.5-3b-instruct-q5_k_m.gguf | funciona | 93.5 | 33/40 (68 a 91 %) |
| Jaull | 3 | MiniCPM5-2B-Q4_K_M.gguf | funciona | 122.8 | 38/40 (83 a 99 %) |
| llmfit | 1 | Qwen2.5-Coder-3B-Q8_0.gguf | funciona | 73.5 | 34/40 (71 a 93 %) |
| llmfit | 2 | ryzdfm/qwen2.5-coder-3b-claude_opus_4.6-distilled | sense GGUF | — | — |
| llmfit | 3 | Qwen2.5-Coder-3B-Instruct-Q8_0.gguf | funciona | 74.2 | 39/40 (87 a 100 %) |
| R1 | 1 | Qwen3.5-4B-Q5_K_M.gguf | funciona | 68.1 | 36/40 (77 a 96 %) |
| R2 | 1 | Spark-X2.6-4B-Q4_K_M.gguf | funciona | 74.9 | 35/40 (74 a 95 %) |
| canirun.ai | 1 | Qwen3.5-9B-Q4_K_M.gguf | sense marge de VRAM | — | — |
| canirun.ai | 2 | Qwen3-VL-8B-Instruct-Q4_K_M.gguf | sense marge de VRAM | — | — |
| canirun.ai | 3 | Bonsai-27B-Q1_0.gguf | funciona | 25.6 | 38/40 (83 a 99 %) |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 3 de 3 | sí | 68.1 | 36/40 (77 a 96 %) | tan bo | fitxer | 17.4 s |
| llmfit | 2 de 3 | sí | 73.5 | 34/40 (71 a 93 %) | tan bo | quantització | 5.9 s |
| canirun.ai | 1 de 3 | no | — | — | no | quantització | — |
| R1 | 1 de 1 | sí | 68.1 | 36/40 (77 a 96 %) | tan bo | fitxer | — |
| R2 | 1 de 1 | sí | 74.9 | 35/40 (74 a 95 %) | tan bo | fitxer | — |

## Hipòtesis en aquesta màquina

- H1 (tots els tres primers de Jaull funcionen): es compleix
- H2 (llmfit o canirun.ai en recomanen algun que no funciona): es compleix
- H3 (el primer de Jaull és tan bo com el millor): 1 de 2 necessitats; la hipòtesi en demana 4 de 6 sumant les tres màquines
- H4 (R2 recomana algun model que no funciona): no es compleix
