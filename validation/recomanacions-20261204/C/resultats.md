# Resultats de C

## N1

Millor observat: Qwen3.5-0.8B-Q4_K_M.gguf · 23/50 (33 a 60 %)

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Qwen3.5-9B-Q4_K_M.gguf | no acaba la prova en 30 min | 5.9 | — |
| Jaull | 2 | DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_S.gguf | no acaba la prova en 30 min | 6.3 | — |
| Jaull | 3 | Qwen3VL-8B-Instruct-Q4_K_M.gguf | no acaba la prova en 30 min | 7.6 | — |
| llmfit | 1 | taobao-mnn/Qwen3-VL-8B-Instruct-Eagle3 | sense GGUF | — | — |
| llmfit | 2 | ketiswp/meta-Llama-3.2-1B-Instruct-bilinear | sense GGUF | — | — |
| llmfit | 3 | Llama-3.2-1B-Instruct-APIGen-FC-v0.1.Q8_0.gguf | funciona | 26.6 | 18/50 (24 a 50 %) |
| canirun.ai | 1 | Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf | aturat per RAM | — | — |
| canirun.ai | 2 | Qwen3.5-0.8B-Q4_K_M.gguf | funciona | 38.9 | 23/50 (33 a 60 %) |
| canirun.ai | 3 | Bonsai-27B-Q1_0.gguf | no acaba la prova en 30 min | 3.8 | — |
| R1 | 1 | Ornith-1.5-9B-Q5_K_M.gguf | no acaba la prova en 30 min | 5.5 | — |
| R2 | 1 | Ornith-1.5-9B-Q5_K_M.gguf | no acaba la prova en 30 min | 5.5 | — |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 3 de 3 | sí | 5.9 | — | no | fitxer | 48.4 s |
| llmfit | 1 de 3 | no | — | — | no | quantització | 6,5 s |
| canirun.ai | 2 de 3 | no | — | — | no | quantització | — |
| R1 | 1 de 1 | sí | 5.5 | — | no | fitxer | — |
| R2 | 1 de 1 | sí | 5.5 | — | no | fitxer | — |

## N2

Millor observat: Qwen3.5-9B-Q4_K_S.gguf · 39/40 (87 a 100 %)

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Qwen3.5-9B-Q4_K_S.gguf | funciona | 5.6 | 39/40 (87 a 100 %) |
| Jaull | 2 | Qwen3VL-8B-Instruct-Q4_K_M.gguf | funciona | 7.6 | 36/40 (77 a 96 %) |
| Jaull | 3 | Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf | funciona | 7.8 | 36/40 (77 a 96 %) |
| llmfit | 1 | ShahriarFerdoush/llama-3.2-1b-code-instruct | sense GGUF | — | — |
| llmfit | 2 | Qwen2.5-Coder-1.5B-Instruct_MATH_training_Qwen_QwQ_32B_Preview.Q8_0.gguf | funciona | 21.0 | 34/40 (71 a 93 %) |
| llmfit | 3 | Qwen2.5-Coder-1.5B-Instruct-Q8_0.gguf | funciona | 21.1 | 36/40 (77 a 96 %) |
| canirun.ai | 1 | Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf | aturat per RAM | — | — |
| canirun.ai | 2 | Qwen3.5-0.8B-Q4_K_M.gguf | funciona | 38.9 | 17/40 (29 a 58 %) |
| canirun.ai | 3 | Bonsai-27B-Q1_0.gguf | no acaba la prova en 30 min | 3.8 | — |
| R1 | 1 | Ornith-1.5-9B-Q5_K_M.gguf | no acaba la prova en 30 min | 5.5 | — |
| R2 | 1 | DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_S.gguf | funciona | 6.3 | 36/40 (77 a 96 %) |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 3 de 3 | sí | 5.6 | 39/40 (87 a 100 %) | tan bo | fitxer | 18.8 s |
| llmfit | 2 de 3 | no | — | — | no | quantització | 6,3 s |
| canirun.ai | 2 de 3 | no | — | — | no | quantització | — |
| R1 | 1 de 1 | sí | 5.5 | — | no | fitxer | — |
| R2 | 1 de 1 | sí | 6.3 | 36/40 (77 a 96 %) | tan bo | fitxer | — |

## Hipòtesis en aquesta màquina

- H1 (tots els tres primers de Jaull funcionen): es compleix
- H2 (llmfit o canirun.ai en recomanen algun que no funciona): es compleix
- H3 (el primer de Jaull és tan bo com el millor): 1 de 2 necessitats; la hipòtesi en demana 4 de 6 sumant les tres màquines
- H4 (R2 recomana algun model que no funciona): no es compleix
