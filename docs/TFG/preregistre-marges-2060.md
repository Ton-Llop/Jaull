# Preregistre: quina reserva de VRAM cal a la RTX 2060

Escrit el 2026-12-06, **abans de fer cap mesura d'aquesta campanya**. Les prediccions es generen amb
`scripts/offload-2060/predict_marges.py` i s'han de comitejar abans de mesurar.

## Què es vol comprovar

Jaull deixa sempre almenys 1 GiB de VRAM lliure. A la campanya d'offload ([resultats](resultados-offload-2060.md)), amb el
Qwen2.5-7B Q4_K_M a 4.096 i 8.192 tokens, el `-ngl` de Jaull generava a 31,4 i 27,7 tok/s i l'offload complet a 59,2, amb
807 i 618 MiB lliures, i va aguantar el context ple. L'ablació de l'estimador (taula 24 de la memòria) diu el mateix a la
B60: sense la reserva hi ha més encerts però apareix un fals positiu. Aquí es vol saber quina és la reserva més petita amb
què, en aquesta targeta, tots els casos continuen funcionant amb el context ple, i quanta velocitat es guanya.

## Casos i reserves

Els casos O1 a O4 de la campanya d'offload (`scripts/offload-2060/cases.csv`): el Qwen2.5-7B Q4_K_M de bartowski a 4.096,
8.192, 16.384 i 32.768 tokens. Reserves: 0, 256, 512, 768 i 1.024 MiB.

Jaull no aplica mai una reserva de GPU per sota d'1 GiB (`--device-reserve-gib` només en pot posar una de més gran). Per
simular una reserva R, se li diu que té 1 GiB − R més de VRAM lliure (`--vram-gib`). Com que el pla ha de complir
`necessari + 1 GiB ≤ lliure + 1 GiB − R`, és el mateix que `necessari + R ≤ lliure`. S'ha comprovat que el `-ngl` puja de
manera monòtona amb `--vram-gib` (de 24 a 28 entre 5,0 i 6,0 GiB, cas O2). És una simulació de la política, no la política
de Jaull tal com és.

## Procediment

1. **Estat de la màquina** amb `scripts/offload-2060/estat-maquina.ps1`, com a la campanya d'offload.
2. **Prediccions**: `predict_marges.py` desa, per a cada cas i reserva, el `jaull estimate --device auto` i el `-ngl` que
   recomana. Es comiteja abans de mesurar.
3. **Mesures**: `scripts/offload-2060/marges.ps1` fa, per a cada parell (cas, `-ngl`) diferent, una execució amb el context
   ple al voltant del 90 % i 512 tokens generats (`measure.py run --fill`), i un `llama-bench` pp512/tg128 amb tres
   repeticions (`measure.py bench`). És el mateix mètode que el nivell 3 de la campanya d'offload.

## Veredicte de cada execució

**Funciona** si el servidor arrenca, respon la petició amb el context ple i genera els 512 tokens, no s'atura per RAM
(menys d'1.024 MiB disponibles) i la línia de llama.cpp `projected to use X MiB of device memory vs. Y MiB of free device
memory` té X ≤ Y. Si X > Y, el controlador de Windows passa part de la memòria a la RAM: compta com a **desbordament**,
encara que generi. Una reserva funciona en un cas si funciona el `-ngl` que Jaull tria amb aquesta reserva.

## Hipòtesis

- **H1.** Amb 1.024 MiB funcionen els quatre casos (és la política actual i ja es va veure a la campanya d'offload).
- **H2.** Amb 512 MiB funcionen els quatre casos, i en almenys dos Jaull tria més capes que amb 1.024 MiB. Amb el context
  ple, aquests casos generen més de pressa.
- **H3.** Amb 0 MiB almenys un cas desborda o falla.

## Què es farà amb el resultat

La reserva candidata és la més petita amb què funcionen els quatre casos. **No es canviarà el valor per defecte de Jaull
només amb aquesta campanya**: és una targeta, un model i un sistema operatiu. Si la candidata és més petita que 1 GiB, a la
memòria es presentarà com a evidència per al treball futur i com a cost mesurat de la reserva actual, en velocitat i en
capes, al costat del fals positiu que evita a la B60.

## Límits

Una sola GPU (RTX 2060 de 6 GiB), un sol model dens i Windows natiu. La VRAM lliure canvia d'una execució a l'altra, i es
registra a cada una. El prompt es fa repetint una frase, com a la campanya d'offload.
