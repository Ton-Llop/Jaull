# Resultats de C

## N1

Millor observat: cap

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Ornith-1.5-9B-Q4_K_M.gguf | aturat per RAM a la prova de qualitat | 5.2 | ù |
| Jaull | 2 | Qwen3.5-9B-Q4_K_M.gguf | no acaba la prova en 30 min | 6.0 | ù |
| Jaull | 3 | Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf | no acaba la prova en 30 min | 6.6 | ù |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 2 de 3 | no | 5.2 | ù | no | fitxer | 166.6 s |

## N2

Millor observat: Qwen3.5-9B-Q5_K_M.gguf À 38/40 (83 a 99 %)

| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |
|---|---:|---|---|---:|---|
| Jaull | 1 | Ornith-1.5-9B-Q5_K_M.gguf | no acaba la prova en 30 min | 5.4 | ù |
| Jaull | 2 | Qwen3.5-9B-Q5_K_M.gguf | funciona | 5.3 | 38/40 (83 a 99 %) |
| Jaull | 3 | Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf | funciona | 6.6 | 36/40 (77 a 96 %) |

| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---|---:|---|---|---|---:|
| Jaull | 3 de 3 | sÝ | 5.4 | ù | no | fitxer | 28.4 s |

## Hip‗tesis en aquesta mÓquina

- H1 (tots els tres primers de Jaull funcionen): no es compleix
- H2 (llmfit o canirun.ai en recomanen algun que no funciona): no es compleix
- H3 (el primer de Jaull Ús tan bo com el millor): 0 de 2 necessitats; la hip‗tesi en demana 4 de 6 sumant les tres mÓquines
- H4 (R2 recomana algun model que no funciona): no es compleix
