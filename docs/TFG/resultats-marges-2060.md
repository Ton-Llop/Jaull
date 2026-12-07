# Resultats: quina reserva de VRAM cal a la RTX 2060

Campanya del [preregistre](preregistre-marges-2060.md), feta el 7 de desembre de 2026 a la màquina A (RTX 2060 de 6 GiB,
Windows 11, llama.cpp b11889 CUDA) amb el Qwen2.5-7B Q4_K_M de bartowski. Dades a
`validation/marges-2060-20261207/`; la taula surt de `scripts/offload-2060/resum_marges.py`.

## En resum

- **H1 es compleix.** Amb 1.024 MiB funcionen els quatre casos.
- **H2 es compleix.** Amb 512 MiB també funcionen els quatre, i Jaull hi posa més capes a la GPU en tots quatre. Amb el
  context ple, la generació passa de 41,6 a 55,5 tok/s a 4.096 tokens, de 24,6 a 38,6 a 8.192, de 9,4 a 23,0 a 16.384 i
  de 2,8 a 3,5 a 32.768.
- **H3 es compleix.** Amb 0 i 256 MiB, a 32.768 tokens llama.cpp preveu més memòria de la que queda lliure i Windows en
  passa una part a la RAM (desbordament).
- **La reserva candidata és de 512 MiB**, en aquesta targeta, amb aquest model i a Windows. Com diu el preregistre, el valor
  per defecte de Jaull no es canvia amb una sola campanya.
- **Per què 1 GiB per defecte.** llama.cpp b11889, quan no se li diu `-ngl`, ajusta el model per deixar 1.024 MiB lliures
  («free memory target of 1024 MiB»). La reserva de Jaull és la mateixa; per anar per sota cal forçar el `-ngl`.

## Taula

| Reserva (MiB) | 4.096 tokens | 8.192 | 16.384 | 32.768 | Casos que funcionen |
|---:|---|---|---|---|---|
| 0 | 29 capes, 55,5 tok/s | 29, 54,3 | 28, 32,9 | 25, **desborda** | 3 de 4 |
| 256 | 29, 55,5 | 29, 54,3 | 28, 32,9 | 24, **desborda** | 3 de 4 |
| 512 | 29, 55,5 | 28, 38,6 | 27, 23,0 | 22, 3,5 | 4 de 4 |
| 768 | 28, 41,6 | 28, 38,6 | 25, 14,1 | 21, 3,1 | 4 de 4 |
| 1.024 | 28, 41,6 | 26, 24,6 | 24, 9,4 | 20, 2,8 | 4 de 4 |

Cada casella dona el `-ngl` que tria Jaull amb aquella reserva (de 29 capes de llama.cpp) i la velocitat de generació amb
el context ple al voltant del 90 % i 512 tokens generats. La taula completa, amb la memòria lliure després de carregar i
el `tg128` de llama-bench, és a la sortida de `resum_marges.py`.

## Desviacions

- **`-ngl -1` no vol dir «tot a la GPU» a llama.cpp b11889.** Quan Jaull calcula que el model hi cap sencer, escriu
  `--n-gpu-layers -1`. llama.cpp ho llegeix com «ajusta-ho tu» i treu capes fins a deixar 1 GiB lliure: a O1 en va
  carregar 25 de 29 i a O2, 24. Aquestes execucions mesuraven l'ajust de llama.cpp i no la reserva. Es van repetir O1 i
  O2 amb `-ngl 29`, que és el que volia dir Jaull, i són les que puntuen. Les de `-1` es conserven.
- **Nom d'usuari al JSON de llama-bench.** `measure.py` no anonimitzava la ruta escapada del `bench.json`. Es va
  corregir abans de les repeticions i els fitxers ja comitejats es van anonimitzar.

## Què no diu

- Res fora d'aquesta GPU, aquest model dens i Windows natiu. A la B60, l'ablació de l'estimador (taula 24) troba un fals
  positiu sense la reserva.
- La memòria lliure canvia d'una execució a l'altra (5.502 MiB en repòs abans de les prediccions).
- A 32.768 tokens amb 512 MiB el model funciona, però a 3,5 tok/s no serveix per a un ús interactiu.
