# Resultats: reserva de VRAM segons la targeta (D134)

Validació del [preregistre](preregistre-reserva-d134.md). Ara mateix només hi ha la màquina A. La RTX 4060 (B) i la B60
s'afegiran aquí quan es mesurin.

## Màquina A, RTX 2060 de 6 GiB

Mesurada el 7 de desembre de 2026: Windows 11, llama.cpp b11889 CUDA, Jaull a 9531e0b. Les prediccions es van comitejar
(d19ed85) abans de començar les mesures (fb24936). Dades a `validation/reserva-d134-20261207/A/`. La taula surt de
`scripts/reserva-d134/puntua.py` i la figura, de `scripts/reserva-d134/plot.py`.

### En resum

- **H1 es compleix.** Les vuit configuracions que tria Jaull amb D134 funcionen: el servidor arrenca, respon amb el
  context ple i genera els 512 tokens. En cap cas no s'atura per RAM, i llama.cpp preveu sempre menys memòria que la
  que hi ha lliure, amb un marge d'entre 251 i 554 MiB. La VRAM lliure més baixa que s'ha vist durant una execució és de
  379 MiB (A8, Qwen3.5-4B a 32.768 tokens).
- **H2 es compleix, 8 de 8.** Amb D134, Jaull posa entre 5 i 6 capes més a la GPU que amb la reserva d'1 GiB en tots els
  casos. Amb el context ple, la generació va entre 1,44 i 2,90 vegades més de pressa. Amb llama-bench (`tg128`, context
  buit), entre 1,45 i 2,51 vegades.
- Les configuracions amb 1 GiB també funcionen totes. D134 no arregla cap fallada: aprofita la VRAM que l'1 GiB deixava
  sense fer servir.

### Taula

| Cas | Model | Context | Capes D134 / 1 GiB | Generació amb el context ple (tok/s) | `tg128` (tok/s) | VRAM lliure mínima (MiB) |
|---|---|---:|---|---|---|---|
| A1 | Llama-3.1-8B Q4_K_M | 4.096 | 30 / 24 | 27,1 / 11,5 | 32,6 / 15,1 | 533 / 1.316 |
| A2 | Llama-3.1-8B Q4_K_M | 8.192 | 27 / 21 | 12,6 / 6,8 | 22,2 / 12,0 | 527 / 1.435 |
| A3 | Llama-3.1-8B Q4_K_M | 16.384 | 23 / 18 | 3,9 / 2,7 | 14,1 / 9,7 | 460 / 1.369 |
| A4 | Mistral-7B-v0.3 Q4_K_M | 4.096 | 32 / 26 | 41,8 / 14,4 | 48,1 / 19,1 | 580 / 1.440 |
| A5 | Mistral-7B-v0.3 Q4_K_M | 8.192 | 30 / 24 | 23,2 / 8,4 | 33,7 / 15,2 | 412 / 1.334 |
| A6 | Mistral-7B-v0.3 Q4_K_M | 16.384 | 25 / 20 | 4,6 / 3,0 | 17,5 / 11,0 | 388 / 1.324 |
| A7 | Qwen3.5-4B Q8_0 | 8.192 | 32 / 27 | 40,5 / 18,5 | 43,1 / 20,5 | 632 / 1.230 |
| A8 | Qwen3.5-4B Q8_0 | 32.768 | 28 / 23 | 11,6 / 6,3 | 23,9 / 13,1 | 379 / 1.029 |

Cada casella dona primer el valor amb D134 (512 MiB en aquesta targeta) i després el valor amb `--device-reserve-gib 1`.
Els tres models tenen 33 capes per a llama.cpp. La sortida de `puntua.py` afegeix la línia `projected` de llama.cpp de
cada execució.

![Generació amb el context ple a la RTX 2060, amb la reserva d'1 GiB i amb D134](figures/d134-rtx2060-ca.png)

### Desviacions

- **Context ple al 86–87 %, no al 90 %.** `measure.py` demana un prompt del 90 % del context menys els 512 tokens que
  després genera, i el calcula en paraules. El tokenitzador en compta menys, així que el prompt es queda al 74–85 % i,
  sumant-hi els 512 tokens generats, el context acaba al 86–87 %. És la mateixa eina i el mateix comportament que a la
  campanya de reserves (3.025 tokens de prompt a 4.096, aquí 3.026).
- **Cap pla no era `-1`.** Tots els casos van sortir amb capes a la CPU, de manera que no ha calgut mesurar cap `-1` amb
  `-ngl 99`. El `--fit-target` de 30a864b, que és posterior a aquestes mesures, no s'ha fet servir.

### Què no diu

- Res fora d'aquesta targeta, aquests tres models densos i Windows natiu.
- El marge més petit, 379 MiB lliures, és a 32.768 tokens. Amb altres programes oberts que facin servir la GPU, el marge
  podria quedar curt. Durant les mesures, la GPU tenia 900 MiB ocupats en repòs per les aplicacions de l'escriptori.
- Als casos de 16.384 tokens la millora és real però petita en valor absolut (de 2,7 a 3,9 tok/s i de 3,0 a 4,6), i
  aquestes velocitats no serveixen per a un ús interactiu.
