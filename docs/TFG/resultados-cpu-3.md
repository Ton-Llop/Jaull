# Resultats de la campanya CPU 3

Mesurat el 2026-12-02 (de les 11:57 a les 12:23) contra `preregistre-cpu-3.md`, comitejat abans de mesurar (`f35549b`), amb les
prediccions de Jaull (commit `0584fe9`, `src/` net) i de llmfit 1.1.10 a `validation/cpu-v3-20261202/predicciones/`.
Mateix portàtil de les campanyes 1 i 2 (Ryzen 5 5500U, 15,7 GiB), llama.cpp b11889 només CPU, `-lm none`, una execució per cas.
Puntuació: `uv run python scripts/cpu/score_v3.py`. Mesures (resum, línies de memòria de llama.cpp, RAM i temps de cada execució): `validation/cpu-v3-20261202/resultats-windows.txt` i `resultats-wsl.txt`.

## En resum

- **La regla nova de CPU (D131) no ha aprovat res que no funcionés, en models que no s'havien fet servir per calibrar:** 12 de 12
  a Windows i 12 de 12 a WSL, sense cap fals positiu ni fals negatiu.
- **Les aprovacions més justes van funcionar:** a WSL, M07 tenia només 67 MiB de marge previst i va quedar amb 1.238 MiB lliures; a
  Windows, M10 en tenia 223 i va quedar amb 1.497.
- **Jaull s'acosta tres vegades més que llmfit al que reserva llama.cpp:** 153 MiB d'error mitjà contra 479, en els mateixos 11
  casos. Abans de D131 era al revés (780 contra 488, campanya 2).
- **La regla simple (GGUF × 1,2) aprova 4 configuracions que no funcionen a cada sistema**, perquè no mira el KV.
- **Windows i WSL reserven exactament el mateix** amb el mateix build i el mateix fitxer.
- **El Phi-3.5 (M04) Jaull no el prediu** (arquitectura marcada com a personalitzada); llmfit sí, amb +418 MiB.

## Ha encertat Jaull?

«Funciona» vol dir que genera i queden almenys 1.024 MiB lliures durant l'execució, sense créixer la paginació ni la swap. Els
casos que no funcionen es van parar al nostre límit de seguretat (400 MiB lliures) o, a Windows, M09 i M11 van generar amb 515 i
968 MiB lliures, per sota del marge. MiB.

| Cas | Model | Context | Total de Jaull | Windows: lliure → mínim | Jaull | Regla simple | WSL: lliure → mínim | Jaull | Regla simple |
|---|---|---:|---:|---|---|---|---|---|---|
| M01 | Llama 3.2 1B Q4_K_M | 32.768 | 3.074 | 9.366 → 7.501 | ✅ cap | ✅ | 7.020 → 5.206 | ✅ cap | ✅ |
| M02 | gemma-2 2B Q4_K_M | 8.192 | 3.741 | 9.415 → 6.663 | ✅ cap | ✅ | 7.081 → 4.732 | ✅ cap | ✅ |
| M03 | Llama 3.2 3B Q4_K_M | 8.192 | 4.102 | 9.037 → 6.162 | ✅ cap | ✅ | 7.077 → 4.140 | ✅ cap | ✅ |
| M04 | Phi-3.5-mini Q4_K_M | 4.096 | no prediu | 9.093 → 5.290 | — | ✅ | 7.066 → 3.198 | — | ✅ |
| M05 | Llama 3.2 3B Q4_K_M | 32.768 | 6.790 | 9.276 → 3.733 | ✅ cap | ✅ | 7.069 → 1.469 | ✅ cap | ✅ |
| M06 | Mistral 7B Q4_K_M | 8.192 | 6.474 | 9.347 → 4.081 | ✅ cap | ✅ | 7.068 → 1.815 | ✅ cap | ✅ |
| M07 | Llama 3.1 8B Q4_K_M | 8.192 | 6.997 | 9.384 → 3.540 | ✅ cap | ✅ | 7.064 → 1.238 | ✅ cap | ✅ |
| M08 | Qwen2.5 14B Q3_K_M | 2.048 | 8.663 | 9.339 → 1.952 | ✅ cap | ✅ | 7.067 → parat | ✅ no | ✅ |
| M09 | Llama 3.2 3B Q4_K_M | 65.536 | 10.374 | 9.534 → 515 | ✅ no | ❌ FP | 7.076 → parat | ✅ no | ❌ FP |
| M10 | Mistral 7B Q4_K_M | 32.768 | 9.546 | 9.769 → 1.497 | ✅ cap | ✅ | 7.075 → parat | ✅ no | ❌ FP |
| M11 | Llama 3.1 8B Q4_K_M | 32.768 | 10.069 | 9.814 → 968 | ✅ no | ❌ FP | 7.077 → parat | ✅ no | ❌ FP |
| M12 | Qwen2.5 14B Q3_K_M | 16.384 | 11.351 | 9.880 → parat | ✅ no | ❌ FP | 7.085 → parat | ✅ no | ✅ |
| M13 | Llama 3.1 8B Q4_K_M | 65.536 | 14.165 | 10.013 → parat | ✅ no | ❌ FP | 7.071 → parat | ✅ no | ❌ FP |
| **Encerts** | | | | | **12 de 12** | **9 de 13** | | **12 de 12** | **9 de 13** |

## Memòria: Jaull, llmfit i llama.cpp

Error = predicció física − el que reserva llama.cpp (pesos, KV i còmput), en MiB, als 11 casos de Windows on llama.cpp va arribar a
reservar el còmput i Jaull prediu. Els valors de WSL són idèntics als casos que hi van carregar (M01 a M07).

| Cas | llama.cpp | Jaull | Error de Jaull | llmfit | Error de llmfit | Còmput de llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| M01 | 1.887 | 2.050 | +164 | 2.270 | +383 | 100 |
| M02 | 2.363 | 2.717 | +355 | 2.897 | +534 | 89 |
| M03 | 2.900 | 3.078 | +177 | 3.316 | +416 | 86 |
| M05 | 5.612 | 5.766 | +153 | 6.004 | +392 | 110 |
| M06 | 5.326 | 5.450 | +125 | 5.841 | +515 | 132 |
| M07 | 5.841 | 5.973 | +132 | 6.305 | +464 | 132 |
| M08 | 7.511 | 7.639 | +129 | 8.156 | +645 | 133 |
| M09 | 9.228 | 9.350 | +121 | 9.588 | +360 | 142 |
| M10 | 8.422 | 8.522 | +101 | 8.913 | +491 | 156 |
| M11 | 8.937 | 9.045 | +108 | 9.377 | +440 | 156 |
| M12 | 10.213 | 10.327 | +115 | 10.844 | +631 | 147 |
| **Mitjana** | | | **+153** | | **+479** | |

- Pesos i KV de Jaull coincideixen amb llama.cpp a tots els models densos. L'error és gairebé només la diferència entre els
  256 MiB d'overhead i el còmput real (82 a 156 MiB).
- **M02 (gemma-2):** llama.cpp reserva 650 MiB de KV i Jaull i llmfit en preveuen 832. La meitat de les capes tenen finestra
  lliscant i Jaull no la modela; l'error és prudent.

## Hipòtesis del preregistre

| # | Hipòtesi | Resultat |
|---|---|---|
| H1 | Sense mmap, Jaull no aprova res que no funcioni | **Complerta** als dos sistemes: 0 falsos positius (i 0 falsos negatius). |
| H2 | Jaull s'acosta més a llama.cpp que llmfit | **Complerta:** 153 contra 479 MiB d'error mitjà, i a cada un dels 11 casos. |
| H3 | Jaull continua sent prudent | **Complerta:** l'error és de +101 a +355 MiB, sempre del costat prudent. |
| H4 | Windows i WSL reserven el mateix | **Complerta:** buffers idèntics (0,0 MiB de diferència) als 7 casos que van carregar als dos. |
| H5 | El KV del gemma-2 és menor que 832 MiB | **Complerta:** 650 MiB. |
| H6 | La regla simple té més errors que Jaull | **Complerta:** 4 falsos positius a cada sistema; Jaull, cap. |

## Què se'n pot concloure i què no

**Es pot concloure** que, en aquest portàtil i carregant sense mmap, la regla de D131 encerta tots els casos, també a WSL i amb
models que no es van fer servir per triar-la, i que l'estimació de Jaull s'acosta més a llama.cpp que la de llmfit.

**No es pot concloure:**
- Res d'altres màquines, CPU o builds de llama.cpp: una màquina i una execució per cas.
- Res amb mmap: D131 només val per a la càrrega sense mmap, la que fa servir `jaull serve`.
- Que la regla no falli mai: M07 a WSL va acabar només 214 MiB per sobre del marge, i un cas que caigui entre la reserva i el
  marge real pot fallar.
- Res del Phi-3.5 ni de models amb arquitectura que Jaull no coneix.

## Incidències

- El `resum.csv` de Windows escriu els números amb separador de milers (`1,024.0`) dins de les columnes; passava ja a les
  campanyes 1 i 2. La puntuació llegeix els `summary.txt` de cada cas.
- A WSL els models es van llegir des de `/mnt/c`. La velocitat no es compara.
