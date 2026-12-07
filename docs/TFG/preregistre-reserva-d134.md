# Preregistre: validació de la reserva de VRAM segons la targeta (D134)

Escrit el 2026-12-07, **abans de fer cap mesura d'aquesta campanya**. Els casos de cada màquina i les prediccions es
comitegen abans de mesurar-la.

## Què es vol comprovar

Fins ara Jaull deixava sempre 1 GiB de VRAM lliure amb els GGUF. Amb D134 deixa el valor més gran entre 512 MiB i el 3 %
de la VRAM de la targeta: 512 MiB en una de 6 o 8 GiB i 737 MiB en una de 24 GiB. La regla surt de dades que ja s'havien
vist (la campanya de reserves a la RTX 2060 i l'ablació de la B60), així que fins ara és retrospectiva. Aquí es comprova
amb models i contextos que no s'havien fet servir per triar-la, com es va fer amb D131.

## Màquines i casos

- **A, RTX 2060 de 6 GiB** (`scripts/reserva-d134/casos-A.csv`): Llama-3.1-8B Q4_K_M a 4.096, 8.192 i 16.384 tokens;
  Mistral-7B-v0.3 Q4_K_M als mateixos contextos; Qwen3.5-4B Q8_0 a 8.192 i 32.768. Cap d'aquests models no es va fer
  servir a la campanya de reserves.
- **B, RTX 4060 de 8 GiB** (`casos-B.csv`): Qwen3.5-9B Q4_K_M a 8.192, 16.384 i 32.768 tokens; Llama-3.1-8B Q5_K_M a
  8.192 i 16.384; Mistral-7B-v0.3 Q6_K a 8.192 i 16.384. Es mesura igual que a la RTX 2060.
- **B60 de 24 GiB a Biosfer**, si es pot (`b60-d134.sh`, prediccions a `prediccions-B60.csv`): els models de la campanya
  de context del 24 de novembre, que ja hi són, a contextos que no s'hi van mesurar: Coder 30B a 50.176 i 52.224 tokens,
  Qwen2.5-32B a 13.824 i 14.848, i Qwen3.8-27B a 106.496 i 122.880. Com a l'ablació, la predicció fa servir la VRAM
  lliure d'aquella campanya (23.613 MiB) i el veredicte surt de la línia `projected` de llama.cpp: si hi cap, carrega el
  model i en genera 512 tokens; si no, s'atura abans de reservar el KV. Aquest PC el fa servir una persona de l'empresa, i
  la prova **no l'ha d'afectar**: només es fa quan no l'està fent servir i amb el seu permís; l'script no arrenca si hi ha
  cap `llama-server.exe` en marxa, i atura el seu servidor si la RAM disponible baixa de 3 GiB. El servidor de l'usuari
  l'atura i el torna a arrencar l'autor amb el seu acord. Si no es pot fer així, no es fa, i la validació queda en dues
  GPU.

## Procediment

1. **Prediccions** (`scripts/reserva-d134/prediu.py`): per a cada cas, `jaull estimate --device auto` amb D134 i amb
   `--device-reserve-gib 1`, i el `-ngl` de cada pla. Es baixa el fitxer abans.
2. **Mesures** (`scripts/reserva-d134/mesura.ps1`): per a cada `-ngl` diferent, una execució amb el context ple al voltant
   del 90 % i 512 tokens generats, i un `llama-bench`, com a la campanya de reserves. Un pla amb tot a la GPU (`-1`) es
   mesura amb `-ngl 99`, perquè llama.cpp llegeix `-1` com «ajusta-ho tu» i deixa el seu 1 GiB.

## Veredicte

Una configuració **funciona** si el servidor arrenca, respon amb el context ple i genera els 512 tokens, no s'atura per RAM
i la línia `projected to use X MiB of device memory vs. Y MiB of free device memory` de llama.cpp té X ≤ Y. Si X > Y,
compta com a **desbordament**.

## Hipòtesis

- **H1, seguretat.** Totes les configuracions que tria Jaull amb D134 funcionen, a totes les màquines mesurades. Falla si
  n'hi ha una que desborda, falla o s'atura.
- **H2, benefici.** A la RTX 2060 i a la RTX 4060, en almenys la meitat dels casos D134 posa més capes a la GPU que la
  reserva d'1 GiB i genera més de pressa amb el context ple.

## Què es farà amb el resultat

Si H1 es compleix, D134 queda com a valor per defecte. Si alguna configuració de D134 falla, es torna a la reserva d'1 GiB
(o es puja la regla) i el resultat es presenta tal com ha sortit.

## Límits

La comparació és amb `--device-reserve-gib 1`, que fa que el llançament també deixi 1 GiB; abans de D134, el llançament de
Jaull en deixava 768 MiB. Poques màquines i un sol build de llama.cpp (b11889). La VRAM lliure canvia d'una execució a
l'altra i es registra a cada una.
