# Resultats: reserva de VRAM segons la targeta (D134)

Validació del [preregistre](preregistre-reserva-d134.md) a les tres màquines: la RTX 2060 (A), la RTX 4060 (B) i la
B60. La B60 es presenta a part perquè el preregistre hi fixa un criteri diferent: no s'omple el context.

**H1 i H2 es compleixen a totes les màquines on s'han mesurat.** Les 19 configuracions que tria Jaull amb D134 funcionen
(8 a la RTX 2060, 7 a la RTX 4060 i 4 a la B60), i a les dues RTX D134 posa més capes a la GPU i genera més de pressa
en tots els casos (15 de 15).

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

## Màquina B, RTX 4060 de 8 GiB

Mesurada el 9 de desembre de 2026: Windows 11, llama.cpp b11889 CUDA. Les prediccions es van comitejar (7d7183d i
7b81389) abans de les mesures (19228d6). Dades a `validation/reserva-d134-20261209/B/`. La taula surt de
`scripts/reserva-d134/puntua.py` i la figura, de `scripts/reserva-d134/plot.py`.

### En resum

- **H1 es compleix.** Les set configuracions que tria Jaull amb D134 funcionen: arrenquen, responen amb el context ple i
  generen els 512 tokens, sense aturar-se per RAM. llama.cpp preveu sempre menys memòria que la lliure, amb un marge
  d'entre 960 i 1.828 MiB. La VRAM lliure més baixa durant una execució és de 713 MiB (B7, Mistral-7B Q6_K a 16.384
  tokens).
- **H2 es compleix, 7 de 7.** Amb D134 hi ha entre 3 i 5 capes més a la GPU. Amb el context ple, la generació va entre
  1,46 i 2,19 vegades més de pressa, i amb `tg128`, entre 1,33 i 1,75.
- Als dos primers casos (Qwen3.5-9B a 8.192 i 16.384 tokens), D134 hi posa el model sencer i l'1 GiB no. Són els dos casos
  de tota la validació on la diferència és entre tenir el model sencer a la GPU o no.

### Taula

| Cas | Model | Context | Capes D134 / 1 GiB | Generació amb el context ple (tok/s) | `tg128` (tok/s) | VRAM lliure mínima (MiB) |
|---|---|---:|---|---|---|---|
| B1 | Qwen3.5-9B Q4_K_M | 8.192 | 33 / 30 | 42,3 / 27,0 | 44,6 / 29,1 | 1.590 / 1.854 |
| B2 | Qwen3.5-9B Q4_K_M | 16.384 | 33 / 28 | 40,7 / 20,5 | 44,6 / 25,5 | 1.317 / 2.032 |
| B3 | Qwen3.5-9B Q4_K_M | 32.768 | 31 / 26 | 30,2 / 13,8 | 34,5 / 22,4 | 1.049 / 1.751 |
| B4 | Llama-3.1-8B Q5_K_M | 8.192 | 31 / 26 | 26,6 / 15,1 | 35,1 / 22,8 | 933 / 1.831 |
| B5 | Llama-3.1-8B Q5_K_M | 16.384 | 27 / 23 | 12,3 / 7,9 | 24,5 / 18,4 | 813 / 1.649 |
| B6 | Mistral-7B-v0.3 Q6_K | 8.192 | 30 / 26 | 21,8 / 13,8 | 28,6 / 20,3 | 727 / 1.535 |
| B7 | Mistral-7B-v0.3 Q6_K | 16.384 | 26 / 22 | 9,8 / 6,7 | 20,4 / 14,0 | 713 / 1.649 |

Cada casella dona primer el valor amb D134 (512 MiB en aquesta targeta) i després el valor amb `--device-reserve-gib 1`.
Els tres models tenen 33 capes per a llama.cpp.

![Generació amb el context ple a la RTX 4060, amb la reserva d'1 GiB i amb D134](figures/d134-rtx4060-ca.png)

### Desviacions

- **Més VRAM lliure que a les prediccions.** Les prediccions es van fer amb 6.719–6.763 MiB lliures i les mesures, amb
  6.978–6.986 (segons `nvidia-smi`), uns 230–260 MiB més, perquè hi havia menys aplicacions obertes. Els plans són els de
  les prediccions, de manera que durant les mesures sobrava aquesta diferència. Si es resta, la VRAM lliure més baixa
  seria d'uns 465 MiB (B7), encara per sobre de zero.
- **Els plans `-1` es van mesurar amb `-ngl 99`**, com fixa `mesura.ps1`. Per tant, aquí tampoc no s'ha fet servir el
  `--fit-target` de 30a864b.
- **Context ple al 86–87 %**, pel mateix motiu que a la RTX 2060.

### Què no diu

- Res fora d'aquesta targeta, aquests tres models i Windows natiu.
- Els marges més petits (713 i 727 MiB lliures) són als dos casos del Mistral-7B en Q6_K, el fitxer més gran dels tres.

## B60 de 24 GiB a Biosfer

Mesurada el 9 de desembre de 2026, entre les 10:47 i les 10:52: Windows, llama.cpp b11889 Vulkan, dispositiu `Vulkan1`
(Intel Arc Pro B60, 23.613 MiB lliures a tots els casos, la mateixa xifra que fan servir les prediccions). Les
prediccions són a `scripts/reserva-d134/prediccions-B60.csv` (1c8ad20) i les dades, a
`validation/reserva-d134-20261209/B60/`. La taula surt de `scripts/reserva-d134/puntua_b60.py`.

Com fixa el preregistre per a aquesta màquina, una configuració funciona si la línia `projected` de llama.cpp no supera
la VRAM lliure, el model carrega i genera 512 tokens a partir d'un prompt curt. El context no s'omple, i per això el
veredicte d'H1 amb el context gairebé ple queda limitat a les RTX. llama.cpp reserva el KV sencer en carregar, de manera
que la càrrega sí que comprova que hi cap. L'ordinador el feia servir una altra persona: no hi havia cap `llama-server`
en marxa, la RAM disponible no va baixar d'11.269 MiB i les sis proves van durar cinc minuts.

### En resum

- **H1 es compleix a la B60.** Les quatre configuracions que Jaull aprova amb D134 (D1, D2, D3 i D5) carreguen i generen,
  amb entre 1.058 i 1.877 MiB lliures segons llama.cpp.
- **La reserva d'1 GiB les rebutjava totes sis, i totes sis funcionen.** D134 en recupera quatre.
- **D4 i D6 són falsos negatius.** Jaull diu que no hi caben i sí que hi caben, amb 1.177 i 837 MiB de marge. L'error va
  pel costat prudent.

### Taula

| Cas | Model | Context | Jaull D134 / 1 GiB | Previst per llama.cpp / lliure (MiB) | Hi queda (MiB) | Funciona | Generació (tok/s) | Jaull − llama.cpp (MiB) |
|---|---|---:|---|---|---:|---|---:|---:|
| D1 | Qwen3-Coder-30B-A3B Q4_K_M | 50.176 | sí / no | 22.361 / 23.613 | 1.252 | sí | 95,8 | 296 |
| D2 | Qwen3-Coder-30B-A3B Q4_K_M | 52.224 | sí / no | 22.555 / 23.613 | 1.058 | sí | 95,9 | 294 |
| D3 | Qwen2.5-32B Q4_K_M | 13.824 | sí / no | 22.179 / 23.613 | 1.434 | sí | 18,1 | 465 |
| D4 | Qwen2.5-32B Q4_K_M | 14.848 | no / no | 22.436 / 23.613 | 1.177 | sí | 18,1 | 464 |
| D5 | Qwen3.8-27B Q4_K_M | 106.496 | sí / no | 21.736 / 23.613 | 1.877 | sí | 15,4 | 1.031 |
| D6 | Qwen3.8-27B Q4_K_M | 122.880 | no / no | 22.776 / 23.613 | 837 | sí | 15,4 | 1.015 |

L'última columna és la memòria que Jaull preveu sense la reserva menys la que preveu llama.cpp.

### D'on surt la diferència

El KV coincideix: 4.704 i 4.896 MiB al Coder, 3.456 i 3.712 al Qwen2.5-32B, i al 27B el KV més l'estat recurrent
(149,6 MiB) dona 6.805,6 i 7.829,6 MiB, a 4 MiB dels 6.809 i 7.833 de Jaull. La diferència és als pesos:

- **L'embedding d'entrada es queda a la RAM.** llama.cpp el deixa a `Vulkan_Host` (167 MiB al Coder, 418 al Qwen2.5-32B
  i 682 al 27B) i Jaull compta tot el fitxer a la GPU.
- **El 27B porta una capa que llama.cpp no carrega.** És una capa de predicció de diversos tokens (`blk.64`,
  `nextn_predict_layers = 1`) que el log marca com a «unused tensor -- ignoring». Són uns 346 MiB del fitxer.
- **El buffer de còmput va de 133 a 272 MiB**, contra els 256 MiB fixos de Jaull. Al 27B a 122.880 tokens el supera en
  16 MiB; als altres casos en queda per sota.

Al 27B, l'embedding i la capa ignorada sumen uns 1.028 MiB, pràcticament tota la diferència. Comptar aquests pesos a la RAM
quan llama.cpp els hi deixa faria que D4 i D6 sortissin com a configuracions que hi caben. No es canvia res ara: és una
observació d'aquesta campanya i no s'ha validat amb models nous.

### Què no diu

- No prova el context ple a la B60, només que el model carrega amb tot el KV reservat i genera amb un prompt curt.
- Són tres models i sis contextos, triats a prop del límit d'aquesta targeta, amb un sol build de llama.cpp.
