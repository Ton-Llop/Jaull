# Preregistre de la campanya d'offload a la RTX 2060

Escrit el 2026-11-29 **abans de fer cap mesura d'aquesta campanya**. Les prediccions són a
`validation/offload-2060-20261129/predicciones/` i es van generar amb Jaull al commit `e6f2199`, amb `src/` sense canvis
locals. L'estat de la màquina és a `validation/offload-2060-20261129/estat-maquina.txt`.

Cada xifra porta etiqueta: **MESURAT** (lectura d'una eina en aquesta màquina), **CALCULAT** (sortida de Jaull o aritmètica
sobre aquesta sortida) i **UNVERIFIED**.

## Què es vol comprovar

A `prediccio-contra-realitat.md` (apartat 3) queda obert què fa Jaull ara a la 2060 amb un model que no hi cap sencer.
B001-R8 i R9 es van mesurar a WSL2 amb llama.cpp b10357, abans de D120, D123 i D125: Jaull va triar `-ngl` 24 a 26 i el
full offload (29/29) arrencava amb 196 a 366 MiB lliures, entre 1,4 i 3 vegades més ràpid. Aquesta campanya repeteix la
pregunta amb el codi i la fórmula d'ara, a Windows natiu.

1. Quin `-ngl` tria Jaull per a cada cas, i si arrenca i genera.
2. Quanta VRAM fa servir llama.cpp amb aquest `-ngl`, contra la que prediu el `hardware_fit`, i quanta RAM fa servir la part
   que queda a la CPU.
3. Quin és el `-ngl` més alt que arrenca, i quina velocitat dona contra el de Jaull.
4. **Nivell 3**: si el `-ngl` més alt que arrenca deixant menys de 1.024 MiB lliures aguanta omplint el context al voltant del
   90 % i generant 512 tokens.

## Dues coses que han canviat respecte a l'encàrrec, trobades en fer les prediccions

**El `-ngl` no surt de `jaull serve start`.** `serve start` no té `--json` ni cap esdeveniment «plan», i el seu planificador només
accepta una col·locació `gpu_resident` o només CPU (`_fits_for_serving`, `src/jaull/application/serving/planner.py`). Amb els
casos O1 a O5 **rebutja el model** («The model does not fit for serving 1 user on this machine, even with 4096 tokens of
context», CALCULAT, `O*-plan.json`). Per tant, a `serve` no hi ha cap `-ngl` parcial a mesurar. El `-ngl` que Jaull tria per a
un offload és el de la recomanació de runtime de `jaull estimate --device auto` (`O*-estimate-auto.json`). Amb
`--device gpu`, tal com demanava l'encàrrec, Jaull demana residència completa, diu `insufficient` i no recomana cap `-ngl`
(`O*-estimate.json`). Es desen tots dos.

**Els casos del 7B i el 14B fan servir els fitxers de bartowski.** Els Q4_K_M de `Qwen/Qwen2.5-7B-Instruct-GGUF` i
`Qwen/Qwen2.5-14B-Instruct-GGUF` estan partits en diversos fitxers, i Jaull no els pot descarregar per servir-los
(«Multipart GGUF is not supported in this phase»). Es fan servir `bartowski/Qwen2.5-7B-Instruct-GGUF` (el mateix fitxer de
B001-R8 i R9 i de la campanya CPU 2, SHA-256 `65b8fcd9…`) i `bartowski/Qwen2.5-14B-Instruct-GGUF`. El 3B és l'oficial de Qwen,
d'un sol fitxer. La RAM d'aquest PC (16 GiB, 10,0 GiB lliures en repòs) arriba per a tots els casos: no s'ha tret cap cas.

## La màquina

Ryzen 5 3600, 16 GiB de RAM (2 × 8 GB a 2.133 MT/s), Windows 11 Pro build 26300, RTX 2060 6 GiB amb el driver 621.14
(CUDA 13.5), llama.cpp b11889 CUDA instal·lat amb `jaull runtime install --backend cuda`. En repòs, amb el monitor connectat i
les aplicacions tancades, la GPU té **674 MiB usats i 5.272 MiB lliures** (MESURAT, `nvidia-smi`). Hi queden processos del
sistema i alguns en segon pla (explorador, OneDrive, WhatsApp, `vgtray`), llistats a `estat-maquina.txt`.

## Els casos i les prediccions

Totes les xifres són CALCULAT, en MiB, amb 5.271 MiB de VRAM lliure llegida per Jaull. «A GPU» és pesos + KV + overhead que
Jaull col·loca a la targeta (el `gpu_physical_bytes`); «cal a GPU» hi afegeix la reserva de 1.024 MiB (`gpu_required_bytes`).
«A RAM» és la part de pesos, KV i overhead que queda a la CPU.

| Cas | Model | Context | `--device gpu` | `serve start` | Blocs a GPU | `-ngl` de Jaull | A GPU | Cal a GPU | A RAM |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| C0 | Qwen2.5-3B Q4_K_M | 4.096 | `comfortable` | arrenca, `-ngl -1` | 36/36 | −1 (tot) | 2.407,4 | 3.431,4 | 0,0 |
| O1 | Qwen2.5-7B Q4_K_M | 4.096 | `insufficient` | **rebutja** | 23/28 | 26 | 4.183,3 | 5.207,3 | 762,9 |
| O2 | Qwen2.5-7B Q4_K_M | 8.192 | `insufficient` | **rebutja** | 22/28 | 25 | 4.206,4 | 5.230,4 | 963,7 |
| O3 | Qwen2.5-7B Q4_K_M | 16.384 | `insufficient` | **rebutja** | 20/28 | 22 | 4.204,3 | 5.228,3 | 1.413,8 |
| O4 | Qwen2.5-7B Q4_K_M | 32.768 | `insufficient` | **rebutja** | 17/28 | 19 | 4.216,4 | 5.240,4 | 2.297,7 |
| O5 | Qwen2.5-14B Q4_K_M | 4.096 | `insufficient` | **rebutja** | 18/48 | 20 | 4.178,7 | 5.202,7 | 5.417,0 |

Una observació que no s'explica aquí: el `-ngl` que Jaull emet no és el nombre de blocs que col·loca (23 blocs donen
`-ngl 26` a O1). Es mesura el que emet, que és el que rebria llama.cpp, i es llegeix a cada tirada la línia de llama.cpp
`offloaded N/M layers to GPU`.

## Què es mesura

Un cas cada vegada, amb un sol `llama-server` i res més a la GPU. Una tirada per punt, excepte `llama-bench`, amb 3
repeticions. Tots els arrencaments fan servir `-lv 4` (el desglossament de memòria de llama.cpp, com a la campanya de la B60),
`-np 1`, el context del cas i, per a O1 a O5, els flags de la recomanació de Jaull (`--model`, `--ctx-size`,
`--n-gpu-layers`) sense afegir-ne cap altre. VRAM mostrejada amb `nvidia-smi` cada segon durant tota la tirada.

1. **El `-ngl` de Jaull.** C0 s'arrenca amb `jaull serve start` (l'argv es llegeix de l'estat desat) i, a més, amb el mateix argv
   i `-lv 4`. O1 a O5 s'arrenquen amb el `-ngl` de la recomanació. També s'executa `jaull serve start` a O1 a O5 per registrar
   el rebuig real (codi de sortida i missatge), sense que arrenqui res.
2. **Arrenca** vol dir que `/health` respon `ok` i una petició de 32 tokens acaba sense error. Es registra la línia
   `offloaded N/M`, el desglossament de memòria de CUDA0 i del host (pesos, KV, còmput), la VRAM lliure després de carregar i
   la memòria privada del procés.
3. **El `-ngl` més alt que arrenca**, per bisecció entre el de Jaull i el màxim del model (29 al 7B, 49 al 14B; a C0 no cal).
   Després, `llama-bench -p 512 -n 128 -r 3` amb el `-ngl` de Jaull i amb el més alt que arrenca. `llama-bench` fa servir el
   seu context propi (512 + 128), no el del cas.
4. **Nivell 3**, només per als casos on el `-ngl` més alt que arrenca deixa menys de 1.024 MiB lliures després de carregar:
   un prompt sintètic que ompli al voltant del 90 % del context (comptat amb `/tokenize`), i 512 tokens generats amb
   `ignore_eos`. **Aguanta** si la petició acaba amb els 512 tokens, el servidor segueix viu i el log no té cap error de memòria.

Llindars de seguretat (els posem nosaltres): si la RAM disponible baixa de 1.024 MiB es para el servidor i el cas compta com a
«parat», no com a fallada del model.

## Regles de veredicte (fixades abans de mesurar)

- **Fals positiu de Jaull**: una configuració que Jaull aprova (C0 a `serve start`, o el `-ngl` de la recomanació a O1 a O5)
  que no arrenca o no genera.
- **Fals negatiu de `--device gpu`**: Jaull diu `insufficient` per a residència completa i el full offload (el `-ngl` màxim)
  arrenca. Es classifica al **nivell 2** («carrega») i, si s'ha fet la prova, al **nivell 3**.
- **El rebuig de `serve start` amb offload** no compta com a fals negatiu de la fórmula: és una política del producte
  (només serveix models sencers a la GPU). Es presenta a part, amb el que costa.
- **Cost de la prudència**: la velocitat `tg128` i `pp512` del `-ngl` més alt que arrenca dividida per la del `-ngl` de Jaull.
- **Error de VRAM**: VRAM de CUDA0 que imprimeix llama.cpp (model + context + còmput) menys la columna «A GPU».

## Hipòtesis (escrites abans de mesurar)

| # | Hipòtesi | Es considera complerta si... |
|---|---|---|
| H1 | Amb el `-ngl` de Jaull, tot arrenca | C0 (via `serve start`) i O1 a O5 arrenquen i generen. **Si una no ho fa, és un fals positiu i s'investiga abans de res.** |
| H2 | Amb el `-ngl` de Jaull queda el marge que Jaull reserva | La VRAM lliure després de carregar és d'almenys 1.024 MiB a O1 a O5. |
| H3 | Jaull sobreestima la VRAM a la GPU | L'error de VRAM és negatiu a tots els casos (llama.cpp fa servir menys que la columna «A GPU»). |
| H4 | El full offload del 7B arrenca amb contextos curts | El `-ngl` 29 arrenca a O1 i O2 (com a B001-R8/R9). A O4 no s'espera que arrenqui. A O3 i O5 no es fa cap predicció. |
| H5 | La prudència costa velocitat | Allà on el `-ngl` més alt que arrenca és més gran que el de Jaull, `tg128` és més alt. Es dona la xifra; no es preveu cap valor. |
| H6 | Nivell 3 | Obert, sense predicció: es registra si aguanta o no. |

## Què no es farà

- No es modificarà `src/` (ni la fórmula, ni les constants, ni el planificador) durant ni després d'aquesta campanya. Si es troba
  un error de Jaull, es descriurà amb l'evidència i una proposta de canvi.
- No es calibrarà res amb aquestes dades, ni se'n trauran conclusions generals: és una sola GPU.
- No s'afegiran ni es trauran casos un cop començada. Si una tirada falla, se'n desa el log i es passa al cas següent, sense
  repetir-la fins que surti bé. Si falla per un error del script (i no de llama.cpp), es diu.
- Els resultats es presentaran tal com surtin, també si H1 falla.
