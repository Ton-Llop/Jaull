# Resultats de A

## N1

Millor observat: Qwen3.5-4B-Q5_K_M.gguf À 43/50 (74 a 93 %)

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Yi-1.5-6B-Chat.Q4_K_M.gguf | la prova falla als 20 min | 7.3 | ù |
| Jaull | 2 | Qwen3.5-4B-Q5_K_M.gguf | funciona | 68.1 | 43/50 (74 a 93 %) |
| Jaull | 3 | qwen2.5-3b-instruct-q5_k_m.gguf | funciona | 93.5 | 28/50 (42 a 69 %) |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 3 de 3 | sÝ | 7.3 | ù | no | fitxer | 83.7 s |

## N2

Millor observat: MiniCPM5-2B-Q4_K_M.gguf À 38/40 (83 a 99 %)

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Qwen3.5-4B-Q5_K_M.gguf | funciona | 68.1 | 36/40 (77 a 96 %) |
| Jaull | 2 | qwen2.5-3b-instruct-q5_k_m.gguf | funciona | 93.5 | 33/40 (68 a 91 %) |
| Jaull | 3 | MiniCPM5-2B-Q4_K_M.gguf | funciona | 122.8 | 38/40 (83 a 99 %) |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 3 de 3 | sÝ | 68.1 | 36/40 (77 a 96 %) | tan bo | fitxer | 15.1 s |

## Hip‗tesis en aquesta mÓquina

- H1 (tots els tres primers de Jaull funcionen): es compleix
- H2 (llmfit o canirun.ai en recomanen algun que no funciona): no es compleix
- H3 (el primer de Jaull Ús tan bo com el millor): 1 de 2 necessitats; la hip‗tesi en demana 4 de 6 sumant les tres mÓquines
- H4 (R2 recomana algun model que no funciona): no es compleix
