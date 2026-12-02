# Síntesi dels experiments

Document de treball per reorganitzar el capítol 11 de la memòria (punt 4 de la revisió del tutor). Cada experiment té
una fitxa amb sis camps: pregunta, hipòtesi, variables controlades, protocol, resultats, i què se'n pot concloure i què
no. Les xifres són dels documents citats a cada fitxa; aquí no hi ha cap mesura nova.

Convencions que valen per a tot el document:

- **Error = observat − predit.** Un error negatiu vol dir que Jaull és prudent (preveu més memòria de la que es fa
  servir).
- **«Cap»** té tres nivells, de menys a més exigent: (1) la regla de llama.cpp o el criteri de marge de la campanya,
  (2) carrega, (3) genera. Cada fitxa diu quin s'ha fet servir.
- **Abast** diu exactament on es va mesurar. Cap resultat d'una fitxa val per a una altra GPU, un altre runtime o un
  altre sistema operatiu.

## Resum

| # | Experiment | Preregistrat | On | Casos | Resultat principal |
|---|---|---|---|---:|---|
| E1 | WSL2 contra Windows natiu | No | B60, Vulkan, b11889 | 5 models | WSL2 genera entre 4,6 i 18 vegades més lent i el 27B hi cau |
| E2 | Memòria a la B60, primers casos | No (calibratge) | B60, Windows, Vulkan | 9 | 3 falsos negatius, corregits; només el KV de B7 a B9 era predicció |
| E3 | Memòria a la B60 a prop del límit | Sí | B60, Windows, Vulkan | 14 | 10 encerts, 4 falsos negatius, cap fals positiu |
| E4 | Concurrència a la B60 | La memòria, sí | B60, Windows, Vulkan | 1 model | KV per usuari exacte; fins a uns 120 tok/s agregats amb 8 usuaris |
| E5 | Memòria a CPU, campanya 1 | Sí (+ addendum) | Portàtil, Windows, CPU | 24 × 2 passades | Sense mmap cap fals positiu; amb mmap, 7 |
| E6 | Memòria a CPU, campanya 2 | Sí | Portàtil, Windows, CPU | 29 (45 execucions) | Sense mmap 29 de 29; amb mmap, 8 falsos positius de 15 aprovacions |
| E7 | Offload a la RTX 2060 | Sí | RTX 2060, Windows, CUDA | 6 | El `-ngl` de Jaull funciona; la prudència costa entre 1,9 i 4,6 vegades de velocitat |
| E8 | VRAM per procés amb WDDM | No | B60, Windows, Vulkan | 1 model | WDDM i llama.cpp a 84 MiB (0,5 %) |
| E9 | Qualitat amb IFEval | No | B60, Windows, Vulkan | 4 models | Qwen3.6 i Qwen3.8 empatats (0,824 i 0,821) |
| E10 | Agent sobre el codi de Biosfer | Protocol escrit (X003) | B60, Windows + WSL2 | 3 proves | Funciona en el cas bàsic amb 2 o 3 correccions i cinc defectes |
| E11 | Mini-benchmark agèntic | Protocol escrit | B60, Windows + WSL2 | 6 tasques | 6 de 6 pels tests, 3 de 6 amb el criteri complet |

---

## A. Memòria: encerta Jaull si una configuració hi cap?

### E2. Primers casos a la B60 (calibratge)

Font: `prediccio-contra-realitat.md`, apartats 1 i 2 (D120, D123, D125).

- **Pregunta.** Les prediccions de memòria de Jaull coincideixen amb el que reserva llama.cpp a la B60?
- **Hipòtesi.** No n'hi havia d'escrita per a B1 a B6. Per a B7 a B9 sí: el KV i l'estat recurrent del Qwen3.6-35B-A3B
  híbrid es van desar abans de mesurar (D125).
- **Variables controlades.** GPU (B60, 23.613 MiB lliures), runtime (llama.cpp b11889, Vulkan, Windows), `-ngl 99`, una
  persona. Varien el model (4 models) i el context (4.096 a 262.144).
- **Protocol.** Arrencar `llama-server` i llegir el desglossament de búfers del registre.
- **Resultats.** 9 casos. Cap fals positiu. Tres falsos negatius (B2, B8 i B9), tots amb causa trobada i corregida: un
  overhead massa gran (D120, D123) i el KV dels models híbrids comptat unes 4 vegades massa gran (D125). Les prediccions
  de KV desades abans de mesurar van sortir exactes (640, 2.560 i 5.120 MiB).
- **Es pot concloure.** Que el model de KV per a atenció híbrida és correcte en aquest model i aquests tres contextos.
- **No es pot concloure.** Cap taxa d'encert. Les fórmules «ara» es van ajustar amb aquests mateixos casos, de manera
  que sobre ells no poden fallar. Per això calia E3.

### E3. A prop del límit a la B60 (preregistrat)

Fonts: `preregistre-b60.md`, `preregistre-b60-2.md`, `resultados-b60.md`.

- **Pregunta.** A prop del límit de la targeta, Jaull encerta si un context hi cap? I fins on arriba en context?
- **Hipòtesi** (escrita i comitejada abans de mesurar, codi `314f56e`). Jaull posa el límit una mica abans que
  llama.cpp: diria «no» a P2, P5 i P6, que probablement complirien la regla de llama.cpp.
- **Variables controlades.** B60 amb 23.613 MiB lliures abans de cada cas (comprovat), llama.cpp b11889, Vulkan, Windows,
  la mateixa comanda, una persona, prompt de 16 tokens i 512 generats. Varien el model (Coder 30B, Qwen2.5 32B, Qwen3.8 27B
  híbrid) i el context.
- **Protocol.** Nivell 1: queden almenys 1.024 MiB lliures (la regla de llama.cpp). Els casos que no caben es paren en
  llegir la línia `projected to use`, abans de reservar el KV. Una execució per cas; es repeteixen els que queden a menys
  de 100 MiB del llindar.
- **Resultats.** 14 casos: 10 encerts, 4 falsos negatius (P2, P5, P6, Q7), cap fals positiu. El KV és exacte als 14
  casos, també al 27B híbrid. La diferència total és d'uns 0,3 GiB (Coder), 0,45 (32B) i 1,0 (27B), i ve dels pesos (els
  embeddings i el bloc de predicció múltiple, que llama.cpp no posa a la GPU) i d'un còmput fix de 256 MiB. Jaull
  desaconsella entre un 6 % i un 14 % de context que sí funciona. La hipòtesi es compleix.
- **Es pot concloure.** A la B60, amb aquests tres models, Jaull no aprova cap context que no hi càpiga, i l'error és
  sempre prudent i explicat per components.
- **No es pot concloure.** Res d'altres GPU o runtimes. La variància entre sessions no s'ha mesurat. Els casos que no
  cabien no es van carregar, i Q8 es va parar per un marge de seguretat de 500 MiB: no se sap si haurien funcionat.
  «Genera» vol dir amb el context gairebé buit; només un cas (P1) es va omplir fins al 89 %, i allà la generació va baixar
  de 96 a 33,4 tok/s.

### E5. CPU, campanya 1 (preregistrada, amb addendum)

Fonts: `preregistre-cpu.md`, `preregistre-cpu-addendum.md`, `resultados-cpu.md`.

- **Pregunta.** Jaull encerta quines configuracions es poden executar a CPU? Quin error té l'estimació respecte del que
  reserva llama.cpp? Es fa servir una ruta (CPU i RAM) que no s'havia calibrat mai.
- **Hipòtesis** (6, escrites abans de mesurar). Entre d'altres: l'error del total és negatiu a tots els casos (prudent);
  els pesos s'acosten a la mida del fitxer; el KV del Mellum podria estar subestimat.
- **Variables controlades.** Un portàtil (Ryzen 5 5500U, 15,7 GiB), Windows natiu, llama.cpp b11889 només CPU, 6 fils,
  `-np 1`, prompt fix i 128 tokens, temperatura 0. Varien el model (Qwen2.5 de 0,5B a 14B, Mellum, Ornith), la
  quantització, el context i el mode de càrrega (`-lm none` i `-lm mmap`). La RAM lliure es mesura abans de cada cas.
  L'addendum (escrit després de la passada A i abans de la B) només canvia la RAM disponible.
- **Protocol.** Criteri de marge: almenys 1.024 MiB lliures durant l'execució i el fitxer de paginació no creix més de
  512 MiB. Un límit de seguretat atura el servidor per sota de 400 MiB. Línia base fixada abans: «mida del GGUF × 1,2».
- **Resultats.** Sense mmap, cap fals positiu: 38 aprovacions que funcionen i 4 falsos negatius en les dues passades.
  Amb mmap, 7 falsos positius. Pesos i KV exactes als Qwen; l'overhead general de CPU sobreestima entre 486 i 1.320 MiB.
  La hipòtesi del KV del Mellum es **refuta** en el sentit contrari al previst: llama.cpp en reserva més (91 a 511 MiB)
  que els 56 de Jaull. La regla simple té menys falsos negatius que Jaull sense mmap (1 contra 4).
- **Es pot concloure.** En aquest portàtil i sense mmap, Jaull no aprova res que no funcioni. Amb mmap, la RAM lliure
  baixa uns 2 a 3 GiB més que els búfers que declara llama.cpp quan hi ha reordenament de pesos (`CPU_REPACK`).
- **No es pot concloure.** Que Jaull encerti més que la regla simple: aquí no ho fa. El seu valor és explicar quin
  component falla. La causa de l'excés amb mmap és una hipòtesi recolzada per les mesures, no una lectura del codi de
  llama.cpp. Les dues passades repeteixen configuracions i no són mesures independents.

### E6. CPU, campanya 2 (preregistrada)

Fonts: `preregistre-cpu-2.md`, `resultados-cpu-2.md`.

- **Pregunta.** Amb `-lm none` (el mode que Jaull va passar a fer servir a CPU sobre Windows, D129), el consum coincideix
  amb l'estimació en una repetició i en models nous? L'efecte de mmap es repeteix?
- **Hipòtesis** (8, escrites abans). La principal, H1: sense mmap cap aprovació falla el marge. Si fallava, D129 quedava
  en dubte.
- **Variables controlades.** Les d'E5, amb la mateixa fórmula (prediccions idèntiques) i una petició de calentament
  abans de mesurar. S'hi afegeixen 5 casos amb 3 models nous.
- **Protocol.** El d'E5, amb els casos parats comptats com a marge no assolit des del principi (regla simètrica).
- **Resultats.** Sense mmap, 29 de 29 (28 aprovacions correctes i 1 rebuig correcte); H1 complerta. Entre les dues
  campanyes, 66 aprovacions sense cap fals positiu. Els búfers de les 24 configuracions repetides són idèntics (0,0 MiB).
  Amb mmap, 8 falsos positius de 15 aprovacions. Error nou i prudent: el KV de l'LFM2.5 híbrid sobreestimat unes 2,7
  vegades. H7 (velocitat del prompt amb mmap) **no es va poder avaluar**. Sense mmap, aquí la regla simple té un fals
  positiu (C22) i Jaull cap.
- **Es pot concloure.** Que el mode de càrrega per defecte de Jaull a CPU sobre Windows queda validat en una màquina, també
  amb models no vistos.
- **No es pot concloure.** Res de Linux ni de WSL, on el mode per defecte de llama.cpp és mmap i no s'ha mesurat. També
  corregeix una afirmació de la campanya 1: la generació no és «igual o millor sense mmap» (de −22 % a +12 % segons el
  model, una mesura per cas).

### E7. Offload a la RTX 2060 (preregistrat)

Fonts: `preregistre-offload-2060.md`, `resultados-offload-2060.md`.

- **Pregunta.** Quan un model no cap sencer a una GPU de 6 GiB, el `-ngl` que tria Jaull arrenca i genera? Quant costa la
  seva prudència en velocitat?
- **Hipòtesis** (6, escrites abans, codi `e6f2199`). H1: amb el `-ngl` de Jaull tot arrenca. H2: queda la reserva de
  1.024 MiB. H3: Jaull sobreestima la VRAM. H4: el full offload del 7B arrenca amb contextos curts. H5: la prudència costa
  velocitat. H6: nivell 3, obert.
- **Variables controlades.** Una màquina (Ryzen 5 3600, 16 GiB, RTX 2060 de 6 GiB), Windows 11, llama.cpp b11889 CUDA,
  `-np 1`, un servidor cada vegada. Varien el model (3B, 7B, 14B) i el context (4.096 a 32.768).
- **Protocol.** Arrencar amb el `-ngl` de Jaull i amb el màxim; `llama-bench` amb 3 repeticions; nivell 3 omplint el
  context fins al 86 %.
- **Resultats.** 5 de 5 casos avaluables correctes, amb la reserva complerta (1.133 a 1.382 MiB lliures). El 14B es va
  parar pel llindar de RAM: es carregava amb mmap i la RAM va baixar a 387 MiB. El full offload del 7B arrenca als quatre
  contextos, però a 16K i 32K només perquè el driver de Windows desborda la VRAM a la RAM: a Windows, «arrenca» no vol dir
  «hi cap». La prudència costa entre 1,9 i 4,6 vegades en generació a `llama-bench` (context 640); amb el context real
  ple a 32K, el full offload desbordat va a 15,7 tok/s, gairebé com el `-ngl` de Jaull. H3, puntuada tal com es va
  preregistrar, **no es compleix per 7 MiB**, perquè la mètrica comparava col·locacions diferents.
- **Es pot concloure.** A la 2060, el `-ngl` de Jaull és segur, i la reserva de 1.024 MiB té un cost de velocitat real a
  contextos curts.
- **No es pot concloure.** Cap calibratge ni res d'altres targetes, ni de Linux, on el driver no desborda. La comparació
  amb la mateixa col·locació (Jaull sobreestima la GPU entre 222 i 336 MiB i el total encerta) és a posteriori. La
  repetició del 14B amb `-lm dio` (arrenca i genera a 4,48 tok/s) és un sol cas fora del preregistre.

### E8. VRAM per procés amb WDDM

Font: `vram-wddm-b60.md`.

- **Pregunta.** Es pot mesurar la VRAM d'un procés en una GPU que no és NVIDIA sense dependre del que llama.cpp diu de si
  mateix? Quadra amb l'estimació de Jaull?
- **Hipòtesi.** No n'hi havia d'escrita.
- **Variables controlades.** B60, Windows, llama.cpp b11889 Vulkan, Qwen3.6-35B-A3B UD-IQ4_XS, sense càrrega.
- **Protocol.** Tres arrencades (8K i 32K amb 4 slots; 8K amb 1 slot i registre detallat) i lectura dels comptadors
  `GPU Process Memory` de Windows per adaptador.
- **Resultats.** WDDM 16.774 MiB contra 16.690 MiB de búfers de llama.cpp (84 MiB, 0,5 %). El KV i l'estat recurrent de
  Jaull coincideixen al MiB (222,8). El creixement de 8K a 32K és de +505 MiB mesurats contra +480 previstos (5 %).
- **Es pot concloure.** Que WDDM és una mesura independent i fiable de la VRAM del procés en aquest cas, i que confirma
  la part de KV de Jaull.
- **No es pot concloure.** Res del pic de memòria (els comptadors donen l'ús en el moment de llegir), ni d'altres models.
  A Linux i WSL2 no existeix.

## B. Entorn i servei

### E1. WSL2 contra Windows natiu a la B60

Fonts: `docs/b60-comparativa-wsl2-windows.md`, `docs/b60-taula-comparativa.md`.

- **Pregunta.** La mateixa B60 rendeix igual a WSL2 (Vulkan traduït per Mesa Dozen) que a Windows natiu?
- **Hipòtesi.** No n'hi havia d'escrita. El projecte suposava que Vulkan a WSL2 servia mentre no es demostrés el contrari.
- **Variables controlades.** La mateixa targeta, el mateix driver d'Intel, el mateix build (b11889) i els mateixos fitxers.
  Només canvia on s'executa.
- **Protocol.** `llama-bench` a cada entorn. Els paràmetres no són idèntics (flash attention i `-p`/`-n`/`-r`).
- **Resultats.** A WSL2 la generació va entre 4,6 i 18 vegades més lenta (fins a unes 40 amb la primera mesura del
  Coder). El Qwen3.8-27B cau sempre a WSL2 (`Segmentation fault` al compilador de shaders del driver) i funciona a
  Windows.
- **Es pot concloure.** Que en aquesta màquina el servidor ha d'anar a Windows natiu. La targeta no és el coll d'ampolla.
- **No es pot concloure.** La causa exacta. La comparació estricta amb `-fa off` a Windows està pendent. Res d'altres
  GPU a WSL2 (amb NVIDIA el camí és un altre).

### E4. Concurrència a la B60

Font: `concurrencia-b60.md`.

- **Pregunta.** Quantes persones poden fer servir alhora el Qwen3.6-35B-A3B a la B60, i amb quina velocitat? L'estimador
  multiplica bé el KV pel nombre d'usuaris?
- **Hipòtesi.** La memòria es va predir abans de mesurar: 702,8, 1.405,6 i 2.811,2 MiB per a 1, 2 i 4 usuaris. Per a la
  velocitat no n'hi havia.
- **Variables controlades.** El model, el servidor (b11889, Vulkan, Windows), el client (`load.py`), prompts d'unes 650
  paraules sense memòria cau i 256 tokens de resposta. Varien els slots i els usuaris alhora. 3 repeticions per nivell.
- **Protocol.** Rondes de N peticions alhora; temps fins al primer token, tok/s per usuari i agregats.
- **Resultats.** La memòria coincideix al centèsim de MiB als tres casos. Un usuari sol veu uns 61 tok/s; amb 8 alhora,
  uns 19 tok/s cadascun i uns 118 agregats. El servidor arrencat per Jaull dona el mateix servei que la configuració feta
  a mà (+3 a 5 %). Amb la bossa de context compartida plena, llama.cpp talla **totes** les peticions actives alhora.
  Una configuració (8 slots de 32K fixos) va penjar el PC; la causa no s'ha comprovat.
- **Es pot concloure.** Que Jaull dimensiona bé el KV per usuari en aquest model i que el seu servidor rendeix com el fet
  a mà, amb aquesta càrrega sintètica.
- **No es pot concloure.** Res de l'ús real d'un equip (prompts iguals i sintètics), ni d'altres models o màquines.

## C. Qualitat i ús

### E9. Qualitat amb IFEval

Font: `docs/ifeval-b60-prova.md`.

- **Pregunta.** Quin dels models candidats per a la B60 segueix millor les instruccions?
- **Hipòtesi.** No n'hi havia d'escrita.
- **Variables controlades.** El servidor (b11889, Vulkan, Windows, `-c 8192 -np 1`), temperatura 0, la tasca `ifeval` de
  `lm-evaluation-harness` sense canvis i els 541 prompts.
- **Protocol.** Una execució per model.
- **Resultats.** A nivell de prompt estricte: Qwen3.6-35B-A3B 0,824, Qwen3.8-27B sense raonament 0,821, Qwen2.5 32B 0,797
  i Coder 30B 0,789. Les diferències són de l'ordre de l'error estàndard. Resultat negatiu que cal explicar: el Qwen3.8-27B
  amb raonament va treure 0,634 perquè 176 respostes van quedar gairebé buides pel límit de 1.280 tokens.
- **Es pot concloure.** Que el Qwen3.6 i el Qwen3.8 empaten en aquesta prova i que el Qwen3.6 respon unes 4 vegades més
  ràpid. Això justifica triar el Qwen3.6 per cost, no per qualitat.
- **No es pot concloure.** Un ordre entre els quatre. Es comparen fitxers concrets (el Qwen3.6 és UD-IQ4_XS i els altres
  Q4_K_M), no models. IFEval mesura seguir instruccions, no programar.

### E10. Agent sobre el codi de Biosfer (proves 1 a 3)

Fonts: `agentic-pruebas-biosfer.md` (no publicable), `DECISIONS-2.md` (X001 a X004).

- **Pregunta.** Un model local a la B60 pot fer d'agent de programació sobre el codi real de l'empresa (Lipopótamo)?
- **Hipòtesi.** No n'hi havia de numèrica. El protocol (X003) es va escriure abans.
- **Variables controlades.** El projecte, la tasca (una vista comparativa a Multi Select), l'arnès (OpenCode) i el
  servidor (b11889, Vulkan, Windows).
- **Protocol.** Proves 1 i 2 amb el Coder 30B a 32K; prova 3 amb el Qwen3.6-35B-A3B a 128K.
- **Resultats.** Resultat negatiu: el Coder no va escriure cap fitxer a la prova 1 i a la prova 2 va trigar més de 55
  minuts només en el primer pas. El Qwen3.6 va implementar la funcionalitat, que compila i funciona en el cas bàsic, amb 2
  o 3 correccions, cinc defectes al codi i més temps del que hi hauria posat l'autor.
- **Es pot concloure.** Que aquesta configuració serveix per a canvis acotats amb revisió humana.
- **No es pot concloure.** Que la millora sigui del model: també van canviar el context (32K a 128K) i els permisos. Una
  funcionalitat, un projecte, una execució. No hi ha comparació amb el núvol.

### E11. Mini-benchmark agèntic

Font: `mini-benchmark-agentic.md`.

- **Pregunta.** Quantes tasques reals de l'historial de Jaull resol el model local recomanat, amb quin temps i quantes
  intervencions?
- **Hipòtesi.** No n'hi havia d'escrita.
- **Variables controlades.** El prompt, l'arnès (OpenCode 2.2.5), els permisos, un intent per tasca, 45 minuts màxim, el
  servidor (la configuració de la prova 3). Les tasques i el circuit de correcció es van validar abans (els tests fallen
  sense la solució i passen amb l'original).
- **Protocol.** 6 tasques. Resolta vol dir que passen els tests de la tasca i la suite. Després, ruff, mypy i revisió del
  patch a mà.
- **Resultats.** 6 de 6 pels tests, en 79 minuts i sense intervencions. Amb el criteri complet del projecte, 3 de 6: hi
  ha un error de tipus, una regressió en un cas sense test i un canvi de política que ningú no havia demanat, i a T6 l'agent
  no va executar cap test però ho va donar per fet.
- **Es pot concloure.** Que els tests no basten per jutjar el codi d'un agent, i que mypy i la revisió humana atrapen el
  que els tests no veuen.
- **No es pot concloure.** Cap comparació amb un model del núvol (no s'ha fet). Set tasques petites d'un sol projecte i un
  intent: sense variància. Els tests visibles fan la tasca més fàcil.

---

## Resultats negatius

Han de sortir a la memòria tal com són:

1. Sense mmap, la regla simple «GGUF × 1,2» encerta més que Jaull a la campanya CPU 1 (E5).
2. Amb mmap, Jaull dona falsos positius de marge a CPU: 7 a E5 i 8 de 15 aprovacions a E6.
3. El KV del Mellum està subestimat (E5) i el de l'LFM2.5 sobreestimat unes 2,7 vegades (E6). Jaull no modela bé la
   finestra lliscant parcial ni els híbrids sense atenció a totes les capes.
4. A la B60, Jaull desaconsella entre un 6 % i un 14 % de context que sí funciona (E3).
5. A la 2060, la prudència costa fins a 4,6 vegades de velocitat a contextos curts (E7), i `serve` rebutja qualsevol
   model que no càpiga sencer a la GPU.
6. Amb mmap a Windows, l'offload del 14B esgota la RAM (E7); Jaull no ho preveu.
7. H3 d'E7 i H7 d'E6 no es compleixen o no es poden avaluar.
8. A WSL2 la B60 és molt més lenta i un model hi cau (E1); un 8 × 32K va penjar el PC (E4).
9. El Coder 30B no serveix com a agent sobre Lipopótamo (E10) i el Qwen3.8 amb raonament treu 0,634 a IFEval (E9).
10. L'agent local només resol bé 3 de 6 tasques amb el criteri complet (E11).

## On no s'ha d'extrapolar

- **GPU.** La memòria s'ha validat a la B60 (E2, E3, E4, E8) i a la RTX 2060 (E7). Res sobre AMD ni sobre altres NVIDIA
  o Intel.
- **Runtime.** Tot és llama.cpp b11889. Cap altre build ni cap altre runtime.
- **Sistema operatiu.** Tot el que és de memòria és Windows natiu. A WSL2 només hi ha velocitat (E1). Linux no s'ha mesurat
  en aquestes campanyes.
- **Mode de càrrega.** La validació de CPU vol dir sense mmap. Amb mmap hi ha la limitació coneguda.
- **Càrrega.** Les campanyes de memòria generen amb el context gairebé buit, llevat de P1 (E3) i O1 a O4 (E7). E4 és
  càrrega sintètica.
- **Repeticions.** Una execució per cas a quasi totes. No hi ha variància mesurada entre sessions.

## Proposta per al capítol 11

1. Una taula inicial com la del resum, amb un paràgraf per a cada fitxa (pregunta, hipòtesi, resultat, abast).
2. Agrupar per pregunta, no per data: **A. Memòria** (E2, E3, E5, E6, E7, E8), **B. Entorn i servei** (E1, E4) i
   **C. Qualitat i ús** (E9, E10, E11). La C enllaça amb el capítol de Biosfer.
3. Passar a annexos les taules cas per cas (les de CPU, les 14 de la B60, les de l'offload) i deixar al capítol les
   matrius de confusió, les gràfiques i les fitxes.
4. Fer servir la mateixa convenció d'error i el mateix vocabulari de «cap» a tot el capítol.

## Coses a unificar abans d'escriure

Trobades en fer aquesta síntesi:

- **Signe de l'error.** `preregistre-b60-2.md` escriu les diferències amb el signe contrari (+291 a +468). La memòria ha
  de fer servir observat − predit a tot arreu.
- **WSL2 contra Windows.** «4,6 a 18 vegades» són les mesures del 3 de novembre; «unes 40» és la primera mesura del
  Coder. Dir sempre quina.
- **mmap i velocitat.** La campanya 1 deia «igual o millor sense mmap»; la 2 ho corregeix. La memòria ha de fer servir
  la versió corregida, també a D129.
- **Error de la 2060.** La taula preregistrada i la de la mateixa col·locació tenen convencions de signe oposades al
  document. Triar-ne una.
- **Comparacions d'IFEval.** Quantitzacions diferents: parlar de fitxers concrets.
