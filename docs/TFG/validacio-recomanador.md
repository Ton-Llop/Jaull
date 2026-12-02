# Validació del recomanador

Document de treball per al punt 3 de la revisió del tutor: demostrar que el sistema de recomanació aporta valor,
amb escenaris que mostrin el procés sencer, i comparar-lo tècnicament amb llmfit. Les xifres surten de documents que
ja existeixen, llevat de la comparació amb llmfit de l'apartat 4, que és nova (2026-12-02) i es pot refer amb
`scripts/llmfit_vs_measured.py`.

## 1. Com ordena Jaull, en poques línies

1. **Cerca.** Consulta Hugging Face en viu amb els requisits (tasca, idioma, llicència) i el maquinari detectat, i
   llegeix la capçalera dels GGUF per rang, sense baixar els pesos.
2. **Plans.** Per a cada candidat genera plans concrets: fitxer, runtime, col·locació (GPU, offload, CPU) i context.
3. **Restriccions dures.** Descarta el que no cap, el que no compleix la llicència i el que és d'una altra tasca.
4. **Ordre base.** Ordena per eixos visibles segons la prioritat (Quality, Fastest, Balanced, Memory). No hi ha una
   puntuació única.
5. **Evidència mesurada** (`apply_measured_policy`, política shadow-v2). Una mesura local només pot intercanviar dos
   plans si són de la mateixa cohort (directament comparables) i del mateix estrat (col·locació confirmada, llicència,
   tasca, idioma). La velocitat necessita almenys tres crides vàlides per pla i rangs observats que no es solapin; la
   qualitat, intervals de Wilson que no es solapin. Sense evidència aplicable, l'ordre és el base.
6. **Diversitat** i top 5.

La idea que s'ha de validar és la del punt 5: **que les prediccions i les mesures es guarden per separat i que només una
mesura comparable pot reordenar**.

## 2. Què diu l'evidència que ja hi ha

Abans dels escenaris, el resultat que més pesa i que s'ha de dir tal com és:

- **El camí funciona en un cas controlat.** Amb dos Qwen de la mateixa cohort i el mateix estrat, el Qwen2.5-1.5B
  (IFEval 41,0 %) passa del #2 al #1 per sobre del 0.5B (25,9 %) amb prioritat Quality (D084, `JAULL_DEVLOG.md`).
- **En cerques normals no mou res.** La matriu de revisió (`scripts/shadow_review_matrix.py`) reprodueix 27 casos (xat i
  codi, tres perfils de maquinari, Quality, Fastest i Balanced) i dona **zero moviments**. La causa és la cobertura: el
  pool d'una cerca normal no conté cap dels GGUF que s'han mesurat, i molts candidats són safetensors sense SHA.
- **A la B60, l'evidència que va decidir la recomanació final es va recollir fora del bucle de Jaull.** La qualitat va
  ser un IFEval extern (`lm-evaluation-harness`, no el protocol auditat de Jaull) i la velocitat, `llama-bench` a mà.
  Cap de les dues entra al rànquing. El que sí va canviar el rànquing van ser correccions de les fórmules a partir de
  mesures (D120, D123, D125) i de la cerca (D124, D126), fetes per l'autor.

Conclusió honesta: **el valor demostrat del recomanador és l'estimació de viabilitat i el fet que cada correcció
surt d'una mesura; el reordenament automàtic per evidència està implementat i provat en un cas controlat, però no s'ha
demostrat en un ús normal.** Per tancar-ho calen les execucions de l'apartat 5.

## 3. Escenaris

Quatre escenaris, cadascun amb els sis passos que demana el tutor. Cada pas diu si està **fet** (amb la font) o
**falta**.

### Escenari 1. Biosfer: agent de programació a la B60

| Pas | Contingut | Estat |
|---|---|---|
| Requisits | Programació, Balanced, una persona (després fins a 8), context llarg per a l'agent, el codi no surt del PC, ús comercial | Fet (`entorno-biosfer.md`) |
| Candidats | Cerca a Hugging Face amb el perfil de la B60 (24 GiB, Vulkan, 28 GiB de RAM): 100 candidats, 12 o 13 inspeccionats | Fet (D124, D126, D127) |
| Rànquing inicial | Sense la plaça d'abast: Qwen2.5-32B, Qwen3-Coder-30B-A3B, Qwen3.8-27B, Qwen2.5-Coder-14B, Ornith-1.5-9B. Amb la plaça d'abast (D126), el Qwen3.6-35B-A3B entra i queda primer, com a predicció «comfortable» | Fet, amb un perfil inventat i després amb la primera cerca real (D127) |
| Execució | Els quatre primers models carregats a la B60 amb llama.cpp b11889, a Windows natiu | Fet (E2, E3, E4) |
| Mesures | Memòria: KV exacte a tots, error prudent de 0,3 a 1,0 GiB. Velocitat de generació: Coder 99, Qwen3.6 70, 32B 18, 27B 16 tok/s. Qualitat (IFEval): Qwen3.6 0,824, 27B 0,821, 32B 0,797, Coder 0,789. Agent: el Coder no serveix; el Qwen3.6 sí, amb revisió | Fet (E3, E9, E10, E11, `b60-taula-comparativa.md`) |
| Efecte de l'evidència | Les mesures van corregir l'estimador: el Coder a 32K passa de «no cap» a «cap» (D120, D123) i el Qwen3.6 a 128K i 256K també (D125). Les mesures de qualitat i velocitat no van entrar al rànquing perquè no es van fer amb els protocols de Jaull | Fet per a la memòria; **falta** per al rànquing |

**Recomanació final:** Qwen3.6-35B-A3B UD-IQ4_XS a Windows natiu, 128K de context. Coincideix amb el primer de Jaull
amb la plaça d'abast, però la coincidència no ve del bucle d'evidència: la decisió la va prendre l'autor amb les
mesures externes. El que Jaull va aportar és que el model hi entrés (D124 i D126) i que la memòria prevista per a 128K
fos correcta (D125).

### Escenari 2. Portàtil sense GPU, xat

| Pas | Contingut | Estat |
|---|---|---|
| Requisits | Xat, Balanced, una persona, Ryzen 5 5500U, 15,7 GiB de RAM | Fet |
| Candidats i rànquing inicial | La TUI recomanava, entre d'altres, el Qwen2.5-Coder-14B Q3_K_M i l'Ornith-1.5-9B Q6_K amb l'estat `Tight` (8,77 i 8,42 GiB amb 9,45 lliures) | Fet (`preregistre-cpu.md`, «Com s'han triat els models») |
| Execució | 24 configuracions, després 29, amb `-lm none` i `-lm mmap` | Fet (E5, E6) |
| Mesures | Sense mmap, cap fals positiu en 66 aprovacions. Velocitat: densos de 9B i 14B a uns 5 tok/s; el Mellum (MoE, 2,5B actius) a uns 20 | Fet |
| Efecte de l'evidència | Va canviar el **pla d'execució**, no l'ordre: Jaull carrega sense mmap a CPU sobre Windows (D129). Balanced no veu la velocitat fins que l'usuari la mesura, i la mesura de `llama-bench` de la campanya no és un registre `llama_bench_v2` de Jaull | **Falta** per al rànquing |

Lectura: en aquest portàtil, la recomanació útil seria el MoE (20 tok/s) i no el 14B dens (5 tok/s), i això Jaull no ho
pot saber abans de mesurar perquè no prediu la velocitat. És el cas que l'execució 5.1 hauria de mostrar.

### Escenari 3. RTX 2060 de 6 GiB, models petits de xat (l'únic amb el bucle complet de Jaull)

| Pas | Contingut | Estat |
|---|---|---|
| Requisits | Xat en anglès, Quality i Fastest | Fet |
| Candidats i rànquing inicial | Qwen2.5-0.5B, Qwen2.5-1.5B, LFM2.5-1.2B | Fet (D084, `DECISIONS.md` 12.2 i 12.3) |
| Execució i mesures | IFEval amb el protocol auditat de Jaull: 1.5B 41,0 %, 0.5B 25,9 %, LFM2.5 80,2 %. Velocitat `llama_bench_v2`, tres rondes: rangs de 227,5 a 256,1 (0.5B), 131,4 a 150,9 (1.5B) i 222,2 a 231,6 tok/s (LFM2.5) | Fet |
| Efecte de l'evidència | Quality: el 1.5B passa del #2 al #1. L'LFM2.5 no s'ordena contra els Qwen perquè la llicència el posa en un altre estrat. Fastest: el 0.5B i l'LFM2.5 tenen rangs que se solapen i no s'intercanvien | Fet |

És la demostració que la política fa el que diu: mou quan la diferència és clara i comparable, i no mou quan els rangs
se solapen o els plans no són comparables. És un cas petit i construït.

### Escenari 4. RTX 2060, un 7B que no cap sencer

| Pas | Contingut | Estat |
|---|---|---|
| Requisits | Xat, una persona, contextos de 4K a 32K | Fet |
| Rànquing i pla | `jaull estimate --device auto` proposa un `-ngl` parcial (26 a 19). `serve start` rebutja el model perquè només serveix models sencers a la GPU | Fet (E7) |
| Execució i mesures | El `-ngl` de Jaull arrenca i deixa la reserva. El full offload és entre 1,9 i 4,6 vegades més ràpid a contextos curts | Fet (E7) |
| Efecte de l'evidència | Cap sobre el rànquing. Les propostes (`-lm dio` a l'offload, no fer servir «arrenca» com a prova de «cap» a Windows) no s'han aplicat | Proposta, no aplicada |

## 4. Comparació tècnica amb llmfit

llmfit 1.1.10 és l'eina més propera: a partir d'un model i el maquinari, diu si cap, on s'executa i a quina velocitat
aniria. La comparació es fa en dues parts. La primera (`docs/hardware-fit-vs-llmfit.md`) posa les dues regles de
col·locació davant de les mateixes entrades. La segona, nova, posa llmfit davant de les mesures reals de llama.cpp a la
B60.

### 4.1 Criteris

| Criteri | llmfit 1.1.10 | Jaull |
|---|---|---|
| Pregunta | Quina quantització d'aquest model he de fer servir, i on | On va aquest fitxer concret, amb quin runtime i amb quina comanda |
| D'on surten els models | Base de dades integrada a l'eina | Cerca en viu a Hugging Face i capçalera del GGUF llegida per rang |
| Quantitzacions | Una llista fixa (no accepta `IQ4_XS`, la que fa servir Biosfer) | La que tingui el fitxer; les desconegudes es marquen amb confiança baixa |
| KV de models híbrids | Totes les capes, com un model dens | Només les capes d'atenció més l'estat recurrent (D125), validat a la B60 |
| Veredicte | `run_mode` i `fit_level` per separat | Un sol estat (`TOO_LARGE` inclòs) |
| Marge | Dins del `fit_level` | Separat: física (pesos, KV, còmput) i política (reserva d'1 GiB, la regla de llama.cpp) |
| Velocitat | L'estima (`estimated_tps`) | No la prediu; la mesura (`llama_bench_v2`) i només la fa servir dins d'una cohort comparable |
| Execució | Fora de l'abast de la comparació feta | Genera la comanda, arrenca i valida el servidor, desa predicció, observació i comparació |
| Evidència sobre l'ordre | Fora de l'abast de la comparació feta | Política shadow-v2 (apartat 1) |

Els dos primers punts que diuen «fora de l'abast» no són una afirmació que llmfit no ho faci: no s'ha comprovat.

### 4.2 Les regles de col·locació, amb les mateixes entrades

Amb els pesos i el KV que calcula llmfit, les dues regles coincideixen en **8 de 10** casos. Les dues diferències tenen
explicació: una és de codificació (llmfit diu `Gpu` amb `TooTight` on Jaull diu `TOO_LARGE`) i l'altra és el marge
que Jaull deixa per política (`docs/hardware-fit-vs-llmfit.md`).

### 4.3 llmfit davant de les mesures de la B60

`llmfit --memory 23613M --ram 28G plan <model> --context N --quant Q4_K_M`, per a 12 dels 14 casos d'E3. El KV de
llmfit es dedueix de com creix la seva xifra amb el context. Tot en MiB.

| Cas | Model | Context | llama.cpp projectat | llmfit | Diferència | KV mesurat | KV de llmfit | llama.cpp | llmfit | Jaull |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| Q1 | Coder 30B | 8.192 | 18.384 | 19.414 | +1.030 | 768 | 768 | Cap | Cap (`Good`) | Cap |
| P1 | Coder 30B | 49.152 | 22.264 | 23.254 | +990 | 4.608 | 4.608 | Cap | Cap | Cap |
| P2 | Coder 30B | 51.200 | 22.458 | 23.446 | +988 | 4.800 | 4.800 | Cap | Cap | **No** |
| P3 | Coder 30B | 53.248 | 22.652 | 23.638 | +986 | 4.992 | 4.992 | No | No (offload) | No |
| Q2 | Coder 30B | 98.304 | 26.920 | 27.862 | +942 | 9.216 | 9.216 | No | No | No |
| P4 | Qwen2.5 32B | 12.288 | 21.794 | 23.043 | +1.249 | 3.072 | 3.072 | Cap | Cap | Cap |
| P5 | Qwen2.5 32B | 14.336 | 22.308 | 23.555 | +1.247 | 3.584 | 3.584 | Cap | Cap | **No** |
| P6 | Qwen2.5 32B | 15.360 | 22.565 | 23.811 | +1.246 | 3.840 | 3.840 | Cap | **No** (offload) | **No** |
| Q4 | Qwen2.5 32B | 32.768 | 26.934 | 28.163 | +1.229 | 8.192 | 8.192 | No | No | No |
| Q6 | Qwen3.8 27B | 98.304 | 21.216 | 41.588 | +20.372 | 6.144 | 24.576 | Cap | **No** | Cap |
| Q7 | Qwen3.8 27B | 114.688 | 22.256 | 45.684 | +23.428 | 7.168 | 28.672 | Cap | **No** | **No** |
| Q8 | Qwen3.8 27B | 131.072 | 23.296 | 49.780 | +26.484 | 8.192 | 32.768 | No | No | No |

«Cap» per a llmfit vol dir `run_mode` `Gpu` i un `fit_level` que no és `TooTight`. «llama.cpp» és la regla de les
campanyes: queden almenys 1.024 MiB lliures. Els errors van en negreta.

Al Qwen3.6-35B-A3B híbrid només es pot comparar el creixement del KV, perquè es va mesurar en `UD-IQ4_XS` i llmfit no
accepta aquesta quantització: de 4.096 a 131.072 tokens llmfit hi suma 9.920 MiB i el KV mesurat creix 2.480. A 262.144,
20.160 contra 5.040.

**Què en surt:**

- **Models densos.** llmfit calcula el KV exacte, com Jaull. La seva xifra total queda entre 0,9 i 1,2 GiB per sobre del
  que reserva llama.cpp; la física de Jaull, entre 0,3 i 0,5 GiB (E3). Al límit de la targeta llmfit encerta més casos
  que Jaull (només falla P6), perquè compara amb la VRAM lliure sense deixar la reserva d'1 GiB que llama.cpp exigeix.
  **Aquí Jaull és més prudent del que caldria i llmfit hi guanya.**
- **Models híbrids.** llmfit compta el KV a totes les capes i el multiplica per 4 (24.576 MiB contra 6.144 al 27B). Diu
  `TooTight` a Q6 i Q7, que caben, i demana 32 GB per al Qwen3.6 a 128K. És l'error que Jaull tenia abans de D125 i que
  va corregir amb la capçalera del fitxer i una mesura.
- **Recompte:** en aquests 12 casos, llmfit 9 encerts i 3 falsos negatius; Jaull 8 encerts i 4 falsos negatius. Cap dels
  dos aprova res que no hi càpiga. Els errors són de mena diferent: el de Jaull és el marge de política i el de llmfit és
  el model de memòria dels híbrids.

**Límits.** Un sol dia, una GPU i tres models. Les xifres de llmfit surten amb `--memory` forçat en un altre PC, de
manera que no s'ha fet servir la seva estimació de velocitat: no sap quina GPU és. El 27B mesurat és `UD-Q4_K_M` i
llmfit calcula `Q4_K_M`, i les dues coses no són exactament el mateix fitxer. No s'ha comparat res a CPU ni a la 2060.

### 4.4 Jaull, llmfit i llama.cpp: quanta memòria

La mateixa comparació amb la xifra de Jaull al costat. Error = predit − el que va reservar llama.cpp, en MiB. Per a Jaull es fa
servir la seva estimació física (pesos, KV i overhead), sense la reserva d'1 GiB; llmfit, a CPU, pel camí `cpu_only`. Taula
sencera i figures: `scripts/llmfit_vs_measured.py`, `figures/jaull-llmfit-llamacpp-b60-ca.svg` i
`figures/jaull-llmfit-llamacpp-cpu-ca.svg`, i la de CPU abans de D131 amb «Jaull antic»,
`figures/jaull-antic-llmfit-llamacpp-cpu-ca.svg` (totes també en PNG).

| Grup | Casos | Error mitjà de Jaull | Error mitjà de llmfit | Qui s'acosta més |
|---|---:|---:|---:|---|
| B60, models densos (Coder 30B, Qwen2.5 32B) | 9 | 368 | 1.101 | Jaull |
| B60, model híbrid (Qwen3.8 27B) | 3 | 1.023 | 23.428 | Jaull, per molt |
| B60, Qwen3.6-35B-A3B IQ4_XS (Biosfer) | 3 | 567 | no admet `IQ4_XS` | Només Jaull |
| Portàtil, CPU, abans de D131 (campanya 2) | 19 | 779 | 488 | llmfit |
| **Portàtil, CPU, després de D131 (campanya 3, models nous)** | 11 | **153** | 479 | **Jaull** |

Cap de les dues eines no preveu mai menys memòria de la que es fa servir, en cap cas.

- **A la GPU, Jaull s'acosta unes 3 vegades més** als models densos i 23 vegades més a l'híbrid. Al model de Biosfer, llmfit
  no pot ni donar una xifra.
- **A CPU, primer guanyava llmfit**, perquè l'overhead de CPU de Jaull no s'havia calibrat mai. La comparació ho va posar en
  evidència i va motivar D131 (overhead de 256 MiB i reserva d'1 GiB). **Validat amb una campanya preregistrada amb models que
  no es van fer servir per calibrar** (`resultados-cpu-3.md`): 12 de 12 encerts a Windows i a WSL, i un error mitjà de 153 MiB
  contra 479 de llmfit en els mateixos casos.
- **Als híbrids amb finestra lliscant (gemma-2, LFM2.5) les dues eines sobreestimen el KV igual.** Cap de les dues ho modela.

Lectura per a la memòria: la comparació amb llmfit no només situa Jaull; va servir per trobar una constant mal calibrada,
corregir-la i validar la correcció amb dades noves, que és el cicle que el treball defensa.

### 4.5 Quin context hi cap

La pregunta que fa servir un usuari: amb aquesta targeta, fins a quants tokens de context puc arribar? B60 amb 23.613 MiB
lliures, Q4_K_M. **Real** és la regla de llama.cpp (queda 1 GiB lliure), interpolada entre els casos mesurats d'E3. **Jaull**
és el context més gran on `jaull estimate --vram-gib 23.06` diu que hi cap (estat `comfortable`, `compatible` o `tight`). **llmfit** és el context més gran on el seu
camí `gpu` no diu `TooTight`, cercat per bisecció amb `plan` (pas de 64 tokens). Cal llegir el camí `gpu` i no el camp
`current`: amb contextos curts llmfit recomana `CpuOffload` encara que el model càpiga a la GPU.

| Model | Real | Jaull | llmfit |
|---|---:|---:|---:|
| Coder 30B | ~52.600 | 49.440 (−6 %) | 52.953 (+1 %) |
| Qwen2.5 32B | ~15.450 | 13.542 (−12 %) | 14.564 (−6 %) |
| Qwen3.8 27B híbrid | ~120.000 | ~103.600 (−14 %)¹ | **26.381 (−78 %)** |
| Qwen3.6 35B-A3B IQ4_XS (Biosfer) | 262.144, tot el natiu | 262.144 | no admet `IQ4_XS` |

- **Densos:** llmfit s'acosta més al límit real, perquè no deixa la reserva d'1 GiB de llama.cpp. Al Coder es passa uns 350
  tokens, dins de la incertesa de la interpolació. Jaull es queda entre un 6 % i un 12 % curt, sempre del costat prudent.
- **Híbrids:** llmfit deixa sense fer servir el 78 % del context que hi cap, perquè compta el KV a totes les capes. Jaull en
  perd un 14 %.
- **Model de Biosfer:** només Jaull dona una resposta, i és la correcta (llama.cpp accepta els 262.144 tokens amb 1.715 MiB
  lliures, D125).
- **D'on surt cada xifra.** Jaull: `jaull estimate --vram-gib 23.06 --ram-gib 28` a cada context, amb el seu propi veredicte,
  cercat per bisecció amb pas de 64 tokens; qualsevol pot refer una fila amb una sola ordre. llmfit: `llmfit plan`, igual. Real: interpolació lineal entre els casos mesurats d'E3, no una
  mesura a cada context. Tot es refà amb `scripts/llmfit_vs_measured.py`.
- ¹ El fitxer del 27B que es va mesurar va ser substituït al Hub (unsloth hi va pujar quantitzacions noves); `jaull estimate` ja
  no el pot llegir. La xifra és la fórmula de Jaull aplicada a mà al fitxer mesurat, tal com es va preregistrar.

### 4.6 Aportacions diferencials, amb el que les sosté

1. **Un model de memòria per a atenció híbrida validat amb mesures** (KV exacte al MiB en dos models i a diversos
   contextos, E2, E3, E4, E8). llmfit no el té en la versió provada, i és precisament el tipus de model que s'ha triat per a
   Biosfer.
2. **Treballa amb el fitxer real.** Llegeix la quantització i l'arquitectura de la capçalera del GGUF, incloses les que
   llmfit no admet (`IQ4_XS`, `MXFP4_MOE` es marca com a desconeguda en lloc d'inventar-la).
3. **Separa predicció, observació i comparació.** Cada execució desa el que es va predir, el que es va mesurar i la
   diferència, i això ha permès trobar i explicar cada error per components (pesos, KV, còmput). És el que ha fet
   possible les correccions D120, D123, D125 i D129.
4. **Una mesura només reordena quan és comparable.** Implementat i provat en un cas controlat. **No demostrat en ús
   normal** (apartat 2).
5. **De la recomanació a un servidor que funciona**, amb la comanda, la memòria, la concurrència i el client configurats
   (E4). La comparació amb llmfit no ho cobreix.

El que **no** es pot defensar com a aportació:
- Encertar sempre més que una regla simple. Amb la regla de CPU antiga, `GGUF × 1,2` encertava més sense mmap (E5). Amb D131,
  a la campanya 3, la regla simple dona 4 falsos positius a cada sistema i Jaull cap, però és una sola màquina.
- Encertar més que llmfit en el veredicte dels models densos a la GPU. Al límit de la B60, llmfit encerta més casos
  (apartat 4.3), perquè Jaull deixa la reserva d'1 GiB que exigeix llama.cpp.

## 5. Què falta per tancar el punt 3

Tres execucions curtes que fan servir Jaull tal com és, sense construir res. Cada una s'hauria de preregistrar com les
campanyes (hipòtesi escrita abans) i presentar-se tal com surti, també si no mou res.

### 5.1 Portàtil, xat, Fastest i Balanced (unes 2 hores)

1. Cerca amb la TUI o l'app; desar el top 5 i l'informe exportat (ordre base).
2. Baixar els tres primers que hi càpiguen i mesurar la velocitat amb Jaull **tres vegades per pla** (el mínim de la
   política).
3. Tornar a fer la mateixa cerca i desar el top 5 nou. Anotar quins plans s'han mogut i per què (el motiu surt a
   l'informe: cohort, estrat, rangs).
4. **Hipòtesi:** dos plans s'intercanvien només si són de la mateixa cohort i estrat i els seus rangs no se solapen; si
   no, l'ordre no canvia. Si el MoE i un dens queden en cohorts diferents, no s'intercanviaran, i això també és un
   resultat.

### 5.2 B60, programació, Fastest

El mateix, amb els quatre models de l'escenari 1 ja descarregats. Aquí la diferència de velocitat és gran (de 16 a 99
tok/s), així que si la política funciona en un cas real, és on s'hauria de veure. Uns 30 minuts de mesures.

### 5.3 Opcional: la qualitat dins del bucle

Passar el Qwen3.6 i el Qwen3.8-27B per l'IFEval auditat de Jaull perquè la qualitat també entri al rànquing. Triga hores
per model (E9) i, com que empaten, el més probable és que no mogui res. Només si queda temps.

Si cap d'aquestes execucions mou res, la conclusió correcta per a la memòria és la de l'apartat 2: el mecanisme
existeix i és prudent, però en aquestes condicions no ha canviat cap recomanació.
