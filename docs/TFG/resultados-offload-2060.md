# Resultats de la campanya d'offload a la RTX 2060

Ryzen 5 3600, 16 GiB de RAM, RTX 2060 6 GiB, Windows 11 natiu, llama.cpp b11889 CUDA. Preregistre:
`preregistre-offload-2060.md`, comitejat (`0f5b8eb`) abans de la primera mesura, amb les prediccions de Jaull al commit
`e6f2199`. Mesurat el 2026-11-30. No s'ha tocat `src/`. Evidència: `validation/offload-2060-20261129/mediciones/`.

Etiquetes: **MESURAT** (lectura d'una eina en aquesta màquina), **CALCULAT** (sortida de Jaull o aritmètica sobre mesures) i
**UNVERIFIED**. Totes les xifres són en MiB si no es diu una altra cosa. «CUDA0» és el que llama.cpp diu que reserva a la
targeta (model + context + còmput, línia `memory breakdown`), i «Host», el que reserva a la CPU.

## En resum

- **Amb el `-ngl` de Jaull, C0 i el 7B (O1 a O4) arrenquen i generen, i queda el marge de 1.024 MiB que Jaull reserva**
  (de 1.133 a 1.382 MiB lliures després de carregar, MESURAT). Cap fals positiu a la GPU.
- **El 14B (O5) no arriba a generar: el para el nostre llindar de RAM**, no la GPU. Jaull preveu 5.417 MiB a la RAM i
  llama.cpp en reserva 5.452 a Host, però la RAM disponible del sistema baixa de 9.350 a 387 MiB durant el calentament. El
  model es carrega amb mmap i el fitxer sencer (8,4 GiB) acaba ocupant RAM. Segons les regles és «parat», no fals positiu;
  que hagués generat o no és UNVERIFIED.
- **`serve start` rebutja O1 a O5** (codi 6), com estava previst: només serveix models sencers a la GPU o a la CPU.
- **El full offload del 7B (`-ngl 29`) arrenca als quatre contextos**, de 4.096 a 32.768. A O1 i O2 hi cap de debò
  (807 i 618 MiB lliures): són falsos negatius de `--device gpu` a nivell 2 i 3. A O3 i sobretot a O4 **no hi cap**: llama.cpp
  projecta 5.219 i 6.131 MiB amb 5.103 lliures, i arrenca igualment perquè el driver de Windows desborda la part que falta a
  la memòria del sistema.
- **La prudència costa velocitat:** a `llama-bench`, `tg128` amb `-ngl 29` és 1,9 a 4,6 vegades el del `-ngl` de Jaull, i
  `pp512`, 1,2 a 1,6 vegades. Aquest benchmark fa servir context 640, on el 29 hi cap; al context real d'O3 i O4 no hi cap,
  i a O4 amb el context ple el 29 genera a 15,7 tok/s, gairebé com el de Jaull.
- **Nivell 3:** el 29 aguanta 512 tokens amb el context ple al 86 % als quatre contextos del 7B, sense cap error de memòria.
- **Amb la mateixa col·locació que va fer servir llama.cpp, Jaull sobreestima la VRAM de la GPU entre 222 i 336 MiB i es queda
  curt a la RAM de Host entre 211 i 300 MiB; el total encerta, entre −9 i +77 MiB** (CALCULAT a posteriori, vegeu «Mateixa
  col·locació»). La diferència és on van els embeddings: Jaull els compta a la GPU a propòsit, per anar segur, i llama.cpp
  els deixa a la CPU.
- **La taula d'error del preregistre no mesura l'error de Jaull.** Compara la VRAM que Jaull calcula per als blocs del seu
  `hardware_fit` (23 a O1) amb la que fa servir llama.cpp amb el `-ngl` que Jaull emet, que hi posa 1 o 2 blocs més. Per això
  H3, puntuada tal com es va preregistrar, surt «no complerta per 7 MiB», i aquests 7 MiB no són una mesura de res.

## Ha encertat Jaull?

### Resum

Amb el criteri de marge de les altres campanyes: amb el `-ngl` que emet Jaull, la configuració arrenca, genera i deixa almenys
1.024 MiB de VRAM lliures després de carregar.

| Cas | Model | Context | `-ngl` de Jaull | VRAM lliure després de carregar (MES.) | Ha encertat? |
|---|---|---:|---:|---:|:-:|
| C0 | Qwen2.5-3B Q4_K_M | 4.096 | −1 (tot) | 3.245 | ✅ |
| O1 | Qwen2.5-7B Q4_K_M | 4.096 | 26 | 1.175 | ✅ |
| O2 | Qwen2.5-7B Q4_K_M | 8.192 | 25 | 1.133 | ✅ |
| O3 | Qwen2.5-7B Q4_K_M | 16.384 | 22 | 1.324 | ✅ |
| O4 | Qwen2.5-7B Q4_K_M | 32.768 | 19 | 1.382 | ✅ |
| O5 | Qwen2.5-14B Q4_K_M | 4.096 | 20 | — | parat per RAM |
| **Encerts** | | | | | **5 de 5 avaluables** |

O5 no té veredicte: la GPU hi cabia, però la RAM del sistema va baixar a 387 MiB i la tirada es va parar abans de generar.
Amb aquest mateix criteri, el `insufficient` de `--device gpu` al full offload d'O1 i O2 també és correcte (hi queden 807 i
618 MiB, per sota de 1.024). Que el full offload hi arrenqui i aguanti el nivell 3 és el que el fa fals negatiu als nivells
2 i 3, no al de marge.

### El `-ngl` de Jaull

Una tirada per cas. **Previst a GPU** és pesos + KV + overhead que Jaull posa a la GPU per als blocs del seu `hardware_fit`
(és `gpu_required_bytes` menys la reserva de 1.024 MiB; el camp `gpu_physical_bytes` surt buit quan hi ha offload).
Aquesta columna i la d'error són les del preregistre, i **no comparen la mateixa col·locació** (vegeu «Mateixa col·locació»).
**Lliure** és la VRAM lliure de `nvidia-smi` 2 s després de `/health` ok. **Arrenca** vol dir `/health` ok i 32 tokens generats.

| Cas | Model, context | `-ngl` | `offloaded` | Previst a GPU (CALC.) | CUDA0 (MES.) | Error | Lliure (MES.) | Arrenca? |
|---|---|---:|---:|---:|---:|---:|---:|:-:|
| C0 | 3B, 4.096 (via `serve start`) | −1 | 37/37 | 2.407,4 | 2.063 | −344 | 3.245 | ✅ |
| O1 | 7B, 4.096 | 26 | 26/29 | 4.183,3 | 4.137 | −46 | 1.175 | ✅ |
| O2 | 7B, 8.192 | 25 | 25/29 | 4.206,4 | 4.213 | +7 | 1.133 | ✅ |
| O3 | 7B, 16.384 | 22 | 22/29 | 4.204,3 | 4.060 | −144 | 1.324 | ✅ |
| O4 | 7B, 32.768 | 19 | 19/29 | 4.216,4 | 4.195 | −21 | 1.382 | ✅ |
| O5 | 14B, 4.096 | 20 | 20/49 | 4.178,7 | 4.067 | −112 | — | **parat (RAM)** |

- C0 es va arrencar dues vegades: amb `jaull serve start` de debò (`/health` ok, 32 tokens, 3.249 MiB lliures) i amb el mateix
  argv afegint-hi `-lv 4` per tenir el desglossament. Jaull hi posa `-lm dio`.
- A O1 a O5 els flags són només els de la recomanació (`--model`, `--ctx-size`, `--n-gpu-layers`), sense `-lm`: llama.cpp
  carrega amb mmap.
- La línia `projected to use ... vs 5103 MiB of free device memory` de llama.cpp dona sempre 5.103 MiB lliures, mentre que
  `nvidia-smi` en dona entre 5.404 i 5.697 abans d'arrencar (MESURAT). La diferència no s'ha investigat.
- El `-ngl` que emet Jaull no és el nombre de blocs del `hardware_fit` (23 blocs a O1, `-ngl 26`). Està fet així: el
  `hardware_fit` reparteix en blocs de transformer, i la política de llançament (`src/jaull/runtime/llama_cpp_launch_policy.py`)
  tria el nombre per a llama.cpp amb un pressupost propi. El mateix fitxer diu que les dues xifres no fan servir la mateixa
  unitat ni s'espera que coincideixin, i un test d'arquitectura impedeix que la política llegeixi els blocs del `hardware_fit`.
- Amb `-ngl N`, llama.cpp posa a la GPU N − 1 blocs i la capa de sortida, i deixa els embeddings a la CPU (MESURAT: a O1 el KV
  de CUDA0 és de 200 MiB, 25 capes de 8 MiB; amb el full offload queden 292 MiB de pesos a `CPU_Mapped`). A O1 a O5 això dona
  1 o 2 blocs més que el `hardware_fit`.

### Mateixa col·locació

CALCULAT a posteriori, no preregistrat. S'apliquen els components del mateix informe de Jaull (pes per bloc, pesos que no són
de cap bloc, KV per capa i overhead) a la col·locació que va fer llama.cpp, amb el nombre de blocs llegit del seu KV a CUDA0.
Les regles són les de Jaull: els pesos que no són de cap bloc (639 MiB al 7B, 904 al 14B) i l'overhead de GPU van a la GPU.
L'overhead no es reparteix de nou per a la col·locació nova, de manera que és una aproximació. **A aquesta taula l'error és
Jaull menys la mesura** (positiu: Jaull en preveu més), al revés que a la taula del preregistre. Es refà amb
`python3 scripts/offload-2060/same_placement.py`.

| Cas | Blocs (`hardware_fit`) | Blocs (llama.cpp) | GPU: Jaull | GPU: CUDA0 | Error | Host: Jaull | Host | Error | Total: error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O1 | 23 | 25 | 4.473 | 4.137 | +336 | 474 | 774 | −300 | +35 |
| O2 | 22 | 24 | 4.512 | 4.213 | +299 | 658 | 944 | −286 | +13 |
| O3 | 20 | 21 | 4.373 | 4.060 | +313 | 1.245 | 1.504 | −259 | +54 |
| O4 | 17 | 18 | 4.417 | 4.195 | +222 | 2.097 | 2.328 | −231 | −9 |
| O5 | 18 | 19 | 4.354 | 4.067 | +287 | 5.241 | 5.452 | −211 | +77 |

- **A la GPU, Jaull sobreestima entre 222 i 336 MiB:** és el costat prudent. Amb aquesta comparació, H3 es compliria, però no
  és la mètrica que es va preregistrar i no canvia el veredicte de la taula d'hipòtesis.
- **A la RAM de Host es queda curt entre 211 i 300 MiB, i el total encerta (−9 a +77 MiB).** El que es desplaça són sobretot els
  embeddings, que llama.cpp deixa a la CPU (292 MiB al 7B) i que Jaull compta a la GPU. La política de llançament ho fa a
  propòsit, i ho diu: compta els pesos que no són de cap bloc com un cost fix de GPU, perquè no sap on els posarà el backend.
- C0, que és tot a la GPU, té el mateix patró amb aquest conveni: +344 a la GPU i −186 a Host.

### La RAM de la part que queda a la CPU

| Cas | `-ngl` | Previst a RAM (CALC.) | Host (MES.) | Error | RAM disponible abans → mínim (MES.) | Baixada |
|---|---:|---:|---:|---:|---|---:|
| C0 | −1 (`-lm dio`) | 0,0 | 186 | +186 | 9.504 → 8.858 | 646 |
| O1 | 26 | 762,9 | 774 | +11 | 9.500 → 4.842 | 4.658 |
| O2 | 25 | 963,7 | 944 | −20 | 9.458 → 4.755 | 4.703 |
| O3 | 22 | 1.413,8 | 1.504 | +90 | 9.424 → 4.550 | 4.874 |
| O4 | 19 | 2.297,7 | 2.328 | +30 | 9.245 → 4.035 | 5.210 |
| O5 | 20 | 5.417,0 | 5.452 | +35 | 9.350 → **387** | 8.963 |

- **L'encaix d'aquesta taula (error de −20 a +90 MiB) és casual**, pel mateix motiu que el de la VRAM: «Previst a RAM» és per
  als blocs del `hardware_fit` (5 a la CPU a O1), i llama.cpp n'hi va deixar menys (3) però hi va posar els embeddings. Amb la
  mateixa col·locació, Jaull es queda curt a Host entre 211 i 300 MiB (vegeu «Mateixa col·locació»).
- **El que baixa la RAM del sistema no encaixa amb cap de les dues xifres:** amb mmap, als casos del 7B baixa entre 4,7 i
  5,2 GiB, més o menys el fitxer sencer (4,4 GiB) més el KV de CPU, i al 14B baixa uns 9 GiB amb un fitxer de 8,4 GiB. És el mateix fenomen que la limitació de mmap de la campanya CPU 2 i l'avís
  de `serve` (`ce25f0c`), ara amb offload. La causa exacta (pàgines del fitxer al conjunt de treball) és UNVERIFIED.
- La memòria privada del procés (a `summary.json`) **no** mesura RAM en aquesta màquina: amb WDDM inclou també les
  reserves de la GPU (5.112 MiB al full offload d'O1, que té 324 MiB a Host). No es fa servir per a cap conclusió.

### Matriu de confusió

| | Arrenca i genera | No arrenca / parat |
|---|---|---|
| **Jaull l'aprova** (C0 a `serve`, `-ngl` de la recomanació a O1 a O5) | 5 (C0, O1, O2, O3, O4) | 1 parat per RAM (O5), sense veredicte |
| **`--device gpu` diu `insufficient`** (full offload) | O1, O2: falsos negatius, nivells 2 i 3. O3, O4: arrenquen desbordant a la RAM (vegeu més avall) | O5 (parat per RAM) |

## El `-ngl` més alt que arrenca

Com que el 29 (el màxim del 7B) arrenca a O1 a O4, no ha calgut cap bisecció. A O5 es van parar per RAM tant el 20 de Jaull
com el 49; **no es va fer la bisecció** entre tots dos: amb menys capes a la GPU hi ha més model mapat a RAM, i amb més, més
desbordament de la GPU a RAM. No hi havia cap punt on s'esperés que cabés.

| Cas | `-ngl` 29: CUDA0 projectat (MES.) | Lliure segons llama.cpp | Desbordament (CALC.) | Lliure `nvidia-smi` | Generació, 32 tokens (tok/s) | Amb el de Jaull |
|---|---:|---:|---:|---:|---:|---:|
| O1 | 4.535 | 5.103 | 0 | 807 | 52,3 | 25,1 |
| O2 | 4.763 | 5.103 | 0 | 618 | 54,1 | 25,8 |
| O3 | 5.219 | 5.103 | 116 | 382 | 53,3 | 18,2 |
| O4 | 6.131 | 5.103 | **1.028** | 415 | 46,6 | 14,4 |
| O5 (`-ngl` 49) | 9.041 | 5.103 | 3.938 | — | parat (RAM) | parat (RAM) |

**El desbordament és nou i és de Windows.** llama.cpp avisa (`cannot meet free memory target ... n_gpu_layers already set by
user, abort` del pas de fit) però no s'atura, i el driver accepta reserves més grans que la VRAM lliure i les posa a la memòria
del sistema. A O4, `nvidia-smi` diu que queden 415 MiB lliures quan llama.cpp n'ha reservat 1.028 més dels que hi havia. Per
tant, a Windows **«arrenca» no vol dir «hi cap»**, i el criteri que es fa servir aquí per dir que hi cap és la línia
`projected` de llama.cpp, no el fet que arrenqui. El desbordament d'O3 (116 MiB) és més petit que la diferència entre el
lliure de llama.cpp i el de `nvidia-smi`; que hi hagi desbordament a O3 a la càrrega és UNVERIFIED (al nivell 3 sí que hi ha
indicis, vegeu més avall). La política del driver («CUDA Sysmem Fallback Policy») no s'ha consultat.

## Nivell 3: context ple al voltant del 90 %

O1 a O4 amb `-ngl 29`, que deixava menys de 1.024 MiB lliures. Prompt sintètic de `0,9 × context − 512` tokens (comptat amb
`/tokenize`) i 512 tokens generats amb `ignore_eos`. Com que el prompt es fa repetint una frase sencera, el context ple real
va quedar en un 86 %. Cap error de memòria al log a cap cas.

| Cas | Prompt (tokens) | Context ple | Generats | Prompt (tok/s) | Generació (tok/s) | VRAM lliure mínima | RAM disponible mínima | Aguanta? |
|---|---:|---:|---:|---:|---:|---:|---:|:-:|
| O1 | 3.025 | 86 % | 512 | 1.397 | 55,7 | 1.038 | 5.077 | ✅ |
| O2 | 6.577 | 87 % | 512 | 1.363 | 53,6 | 805 | 5.047 | ✅ |
| O3 | 13.657 | 86 % | 512 | 1.187 | 41,9 | 96 | 2.541 | ✅ amb indicis de desbordament |
| O4 | 27.817 | 86 % | 512 | 170 | 15,7 | 116 | 2.673 | ✅ desbordant |

- **O1 i O2 aguanten sense desbordar:** la VRAM lliure gairebé no es mou (10 MiB) i la generació és la mateixa que amb 32
  tokens.
- **O3 aguanta, però la VRAM lliure baixa a 96 MiB, la RAM disponible baixa uns 2 GiB més que a O1 i O2, i la generació baixa a
  41,9 tok/s** (53,3 amb 32 tokens). És coherent amb el desbordament de 116 MiB projectat, però la relació és UNVERIFIED.
- **O4 aguanta, però el desbordament es paga:** el prompt va a 170 tok/s (de 1.187 a 1.397 als altres) i la generació a
  15,7 tok/s, gairebé el mateix que el `-ngl 19` de Jaull (13,0 a `llama-bench`, 14,4 al servidor amb 32 tokens). Amb el
  context ple, el full offload desbordant no guanya pràcticament res. La petició va trigar 196 s.
- La primera tirada d'O4 es va tallar al 52 % del prompt perquè es va tancar la sessió de l'script, no per llama.cpp. El log
  parcial és a `O4-ngl29-fill-interrompuda/` (el prompt anava de 311 a 275 tok/s). Es va repetir una sola vegada.

## El cost de la prudència

`llama-bench -p 512 -n 128 -r 3` (MESURAT, mitjana ± desviació). `llama-bench` fa servir el seu context (512 + 128), no el
del cas: el `-ngl 29` és la mateixa mesura per a O1 a O4, i en aquest context hi cap a la VRAM.

| `-ngl` | Cas | pp512 (tok/s) | tg128 (tok/s) | tg128 del 29 / aquest | pp512 del 29 / aquest |
|---:|---|---:|---:|---:|---:|
| −1 | C0 (3B) | 3.175 ± 98 | 113,1 ± 0,2 | — | — |
| 29 | O1 a O4 | 1.563 ± 6 | 59,2 ± 0,1 | — | — |
| 26 | O1 | 1.331 ± 10 | 31,4 ± 0,1 | 1,89 | 1,17 |
| 25 | O2 | 1.276 ± 11 | 27,7 ± 0,1 | 2,14 | 1,23 |
| 22 | O3 | 1.119 ± 12 | 17,8 ± 0,6 | 3,33 | 1,40 |
| 19 | O4 | 1.002 ± 13 | 13,0 ± 0,7 | 4,55 | 1,56 |

- **A O1 i O2 el cost és real:** el 29 hi cap fins i tot al nivell 3 i genera unes 2 vegades més ràpid. El que el separa del
  `-ngl` de Jaull és la reserva de 1.024 MiB: amb el 29 queden 807 i 618 MiB lliures, per sota de la reserva.
- **A O3 i O4 la xifra de `llama-bench` exagera el cost**, perquè al context del cas el 29 no hi cap. Al servidor, amb
  32 tokens, el 29 genera 2,9 (O3) i 3,2 (O4) vegades més ràpid que el de Jaull, però desbordant. Amb el context ple al
  86 %, O4 amb el 29 genera a 15,7 tok/s, a prop dels 13,0 a 14,4 del `-ngl 19`: allà la prudència de Jaull gairebé no costa
  res (no es va fer el nivell 3 amb el `-ngl` de Jaull, de manera que la comparació no és del tot directa).
- O5 no té benchmark: tots dos `-ngl` es van parar per RAM al servidor, i `llama-bench` no té el nostre llindar de seguretat.

## `serve start`

`jaull serve start <repo> -q Q4_K_M --context <ctx> --no-opencode-config` (MESURAT, `serve-refusals/`):

| Cas | Codi | Missatge |
|---|---:|---|
| C0 | 0 | arrenca, `-ngl -1 --device CUDA0 -lm dio --cache-ram 6044` |
| O1 a O5 | 6 | «The model does not fit for serving 1 user on this machine, even with 4096 tokens of context. Try a smaller quantization or model.» |

És la política prevista (només serveix models sencers a la GPU o només CPU), no un fals negatiu de la fórmula. El que costa:
qui vulgui servir el 7B a aquesta targeta amb `serve` no pot, quan `jaull estimate --device auto` li proposa un `-ngl` que
funciona i el full offload hi cap a 4.096 i 8.192.

## Hipòtesis del preregistre

| # | Hipòtesi | Resultat |
|---|---|---|
| H1 | Amb el `-ngl` de Jaull, tot arrenca | **Complerta a 5 de 6.** C0 i O1 a O4 arrenquen i generen. O5 es para pel nostre llindar de RAM abans de generar: no és un fals positiu segons les regles, però tampoc no es pot donar per bo. |
| H2 | Queda la reserva de 1.024 MiB | **Complerta a O1 a O4** (1.133 a 1.382 MiB lliures). O5 no avaluable. |
| H3 | Jaull sobreestima la VRAM a la GPU | **No complerta per poc, amb la mètrica preregistrada:** negatiu a 5 casos (−344 a −21) i +7 MiB a O2. Aquesta mètrica compara col·locacions diferents (vegeu «Mateixa col·locació»). Amb la mateixa col·locació, Jaull sobreestima la GPU als cinc casos amb offload (+222 a +336 MiB), però és una anàlisi a posteriori i no canvia el veredicte. |
| H4 | El full offload del 7B arrenca amb contextos curts | **Complerta** a O1 i O2, que també aguanten el nivell 3. A O4, on no s'esperava, arrenca desbordant 1.028 MiB a la RAM; O3 arrenca amb 116 MiB projectats de més. |
| H5 | La prudència costa velocitat | **Complerta:** `tg128` 1,9 a 4,6 vegades més alt amb el 29; vegeu la reserva sobre O3 i O4. |
| H6 | Nivell 3 (obert) | Els quatre aguanten els 512 tokens. O1 i O2 sense desbordar; O3 amb indicis de desbordament (41,9 tok/s); O4 desbordant, a 15,7 tok/s, gairebé com el `-ngl` de Jaull. |

## Què proposaria canviar (no aplicat)

1. **La RAM de l'offload amb mmap.** Jaull recomana un `-ngl` parcial sense `-lm`, i llama.cpp carrega amb mmap: la RAM del
   sistema baixa gairebé el fitxer sencer, no la part de CPU que Jaull preveu. A O5 això el porta de 9,3 GiB disponibles a
   387 MiB. Dues opcions, sense mesurar: afegir `-lm dio` (o `--no-mmap`) a la recomanació d'offload a Windows, com fa
   `serve` amb els models sencers a la GPU, o comptar el fitxer sencer a la RAM quan es carrega amb mmap. Caldria una campanya
   per veure quanta RAM fa servir l'offload amb `-lm dio`.
2. **No fer servir «arrenca» com a prova de «hi cap» a Windows.** On Jaull validi una configuració amb GPU (Validate,
   `serve`), hauria de llegir la línia `projected to use X vs Y free` o comparar la reserva amb la VRAM lliure, perquè el
   driver accepta més del que hi cap.
3. **El `-ngl` contra els blocs.** Que no coincideixin no és un error: està fet així (`llama_cpp_launch_policy.py`). El que
   es pot millorar és com es llegeix. Les raons de la recomanació ja ho diuen en anglès («26 llama.cpp GPU units», «non-block
   weight aggregate is charged to GPU»), però l'informe mostra els blocs del `hardware_fit` (23) i el `-ngl` (26) sense dir
   al costat que llama.cpp en farà 25 blocs i la capa de sortida. Una línia a la secció del `hardware_fit` ho aclariria; no
   canvia cap col·locació.
4. **Els embeddings a la CPU.** Amb llama.cpp, els embeddings es queden a la CPU (MESURAT en aquesta campanya). Si la política
   de llançament ho tingués en compte, es podria posar 1 o 2 blocs més a la GPU amb el mateix marge. És un canvi de la fórmula,
   i abans caldria mesurar-ho en més d'una GPU i amb més d'un model.

## Què no demostra

- **Una sola GPU, una sola màquina, un sol dia** i una tirada per punt (excepte `llama-bench`): no calibra res ni es pot
  generalitzar a altres targetes, drivers o sistemes. A Linux o WSL no hi ha el desbordament del driver de Windows.
- **La comparació amb la mateixa col·locació és a posteriori**: no estava al preregistre, fa servir una aproximació de
  l'overhead i compta els blocs a partir del KV de llama.cpp. Serveix per entendre l'error, no per puntuar-lo.
- **No diu si O5 hauria generat.** El llindar de 1.024 MiB de RAM és nostre. Windows hauria pogut paginar i seguir.
- **No diu quin és el `-ngl` més alt que hi cap sense desbordar** a O3 i O4: només que el 29 desborda i que el de Jaull no.
  No es va fer cap bisecció per sota del 29, perquè el preregistre buscava el més alt que arrenca.
- **No diu res de més d'un usuari**, d'altres quantitzacions ni del rendiment amb el context ple al `-ngl` de Jaull (el nivell 3
  només es va fer amb el 29).
- **Els tok/s del servidor són d'una sola petició** i el primer de cada arrencada (amb el calentament de llama.cpp); el
  `llama-bench` és la mesura de velocitat que val.
- La RAM i la VRAM lliures de partida van variar entre tirades (VRAM de 5.404 a 5.697 MiB, RAM de 9.245 a 9.504), amb processos
  en segon pla que no es van poder tancar del tot (WhatsApp va estar obert a les primeres tirades). Jaull havia fet les
  prediccions amb 5.271 MiB lliures.

## Repetició d'O5 amb `-lm dio` (2026-12-01, fora del preregistre)

O5 es va repetir l'1 de desembre per provar la primera proposta de «Què proposaria canviar». No era al preregistre, i es fa servir
`measure.py` tal com estava, sense canvis. Jaull és al commit `59833b7`, i llama.cpp continua sent el b11889 CUDA. Evidència:
`validation/offload-2060-20261201/`.

Abans de començar es van tancar les aplicacions obertes. Tot i així, hi havia menys RAM disponible que el 30/11, perquè WSL ocupava
uns 2,5 GiB. Amb aquesta memòria, Jaull recomana `-ngl 21` en lloc de 20. Una primera predicció, feta amb uns 5.000 MiB lliures
abans de tancar res, recomanava `-ngl 0`, és a dir, tot a la CPU.

| Tirada | Càrrega | RAM disponible (MES.) | VRAM lliure mínima (MES.) | Arrenca? | Generació (MES.) |
|---|---|---:|---:|:-:|---:|
| O5, `-ngl 21` | mmap (el que emet Jaull) | 7.142 → **889** | 1.063 | **parat (RAM)** als 38 s | — |
| O5, `-ngl 21` | `-lm dio` | 7.877 → 2.079 | 1.041 | ✅ en 25 s | 4,72 tok/s (32 tokens) |

`llama-bench` amb `-ngl 21 -lm dio` (pp512 i tg128, 3 repeticions) dona **481,3 ± 9,1 tok/s de prompt i 4,48 ± 0,03 tok/s de
generació**. La campanya s'havia fet amb `-mmp 0`, però aquest build no l'accepta, i l'equivalent és `-lm dio`.

- **Amb `-lm dio` el 14B arrenca, genera i manté la reserva de 1.024 MiB de VRAM** (en queden 1.041). La RAM baixa 5,8 GiB, que
  s'acosten als 5.288 MiB que llama.cpp reserva a Host. Amb mmap, en canvi, baixa fins que salta el llindar.
- Això confirma la causa que el 30/11 era UNVERIFIED: el que omple la RAM és la càrrega amb mmap, no la part de CPU de l'offload.
  La primera proposta (afegir `-lm dio` a la recomanació d'offload a Windows) queda mesurada en un sol cas, no en general.
- llama.cpp hi posa el mateix que el 30/11 amb un bloc més: 3.769 MiB de pesos a CUDA0 i 4.797 a Host, i projecta 4.231 MiB a la
  GPU amb 5.103 lliures.
- La memòria privada del procés amb `-lm dio` arriba a 10.110 MiB. Com ja s'explica més amunt, amb WDDM aquesta xifra inclou les
  reserves de la GPU i no mesura RAM.
- Igual que abans, és una tirada de servidor per variant en una sola màquina. La RAM de partida no és la mateixa a les dues
  tirades (7.142 i 7.877 MiB). Amb mmap, la baixada de 6,3 GiB només és un mínim, perquè la tirada es va parar.
