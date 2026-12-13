# Resultats: ordenació sense desempat per mida i preselecció per especialitat

Puntuació del [preregistre](preregistre-ordenacio.md) del 12 de desembre de 2026. Llistes demanades amb el commit
`14e29b8` i congelades a `llistes.sha256` abans de mesurar. Les mesures noves són a 4.096 tokens, amb llama.cpp b11889, un
sol usuari i el `--fit-target` de cada pla.

Tal com permet el pas 2 del preregistre, cinc mesures es van reaprofitar d'abans, i no tenen el mateix protocol:

| Màquina | Fitxer | D'on ve | Diferència |
|---|---|---|---|
| RTX 2060 | Qwen3.5-4B Q5_K_M (primer als quatre casos amb P1) | campanya del 5 de desembre | 8.192 tokens |
| RTX 2060 | Qwen2.5-3B-Instruct Q5_K_M | campanya del 5 de desembre | 8.192 tokens |
| RTX 4060 | Ornith-1.5-9B Q4_K_M | comprovació de l'11 de desembre | sense `--fit-target` |
| RTX 4060 | Qwen2.5-7B-Instruct Q4_K_M | comprovació de l'11 de desembre | sense `--fit-target` |
| RTX 4060 | Qwen2.5-Coder-7B-Instruct Q4_K_M | comprovació de l'11 de desembre | sense `--fit-target` |

Un context més llarg és una condició més exigent que la del pla, i a la comprovació totes les proves de càrrega van deixar
més d'1 GiB de VRAM lliure. No s'ha comprovat, però, que el rendiment sigui el mateix que amb el protocol nou.

## Incidències

- **RTX 2060:** la GPU es va penjar a mitja prova IFEval del Yi-1.5-6B `Q4_K_S`, el mateix error que en proves
  anteriors, i el Coder-3B ja no es va arribar a mesurar. Tal com preveu el pas 3 del preregistre, la qualitat de tots dos
  es va mesurar a la RTX 4060 (`validation/ordenacio/A-qualitat-B/`).
- **RTX 2060, Qwen3-VL-8B (`-ngl 35`, tercer en dos casos):** carrega i genera, però les proves de qualitat no acaben
  (una petició supera els 300 s). No afecta cap criteri, que només mira el primer recomanat.

## Primer recomanat per cas

«Tan bo»: l'interval de Wilson del 95 % se solapa amb el del millor mesurat del cas. Pèrdua en punts per sota del
millor.

| Màquina | Variant | Necessitat | Millor mesurat | P0 | P1 | P3 |
|---|---|---|---|---|---|---|
| 2060 | ús comercial | xat | Qwen3.5-4B 43/50 | Qwen3.5-4B, 0 | igual | igual |
| 2060 | ús comercial | codi | MiniCPM5-2B 37/40 | Qwen3.5-4B 36/40, 2,5 | igual | igual |
| 2060 | petit equip | xat | Qwen3.5-4B 43/50 | **Yi-1.5-6B Q4_K_S 16/50, 54 (no)** | Qwen3.5-4B, 0 | igual que P1 |
| 2060 | petit equip | codi | Coder-3B 39/40 | Qwen3.5-4B 36/40, 7,5 | igual | igual |
| 4060 | ús comercial | xat | Qwen3.5-9B 42/50 | Qwen3.5-9B, 0 | Qwen3-VL-8B 41/50, 2 | igual que P1 |
| 4060 | ús comercial | codi | Coder-7B Q5_K_M 39/40 | Qwen3.5-9B 38/40, 2,5 | Coder-7B, 0 | igual que P1 |
| 4060 | petit equip | xat | Qwen2.5-7B 35/50 | Qwen2.5-7B, 0 | igual | igual |
| 4060 | petit equip | codi | Ornith-1.5-9B 38/40 | Coder-7B Q4_K_M 36/40, 5 | igual | igual |

Els primers recomanats de P1 i P3 funcionen tots. El primer de P0 a la 2060 per a xat i petit equip, el Yi-1.5-6B
`Q4_K_S`, va carregar i generar a la seva màquina, però no hi va acabar la prova perquè la GPU es va penjar; la nota és la
de la RTX 4060, i no demostra que funcioni a la 2060. Com que el criteri (c) només mira els primers de P1, no en canvia el
resultat.

## Criteris

| | P0 | P1 | P3 |
|---|---|---|---|
| Casos «tan bo» | 7 de 8 | 8 de 8 | 8 de 8 |
| Pèrdua mitjana (8 casos) | 8,94 | 2,13 | 2,13 |
| Pèrdua mitjana sense el cas del Yi | 2,50 | 2,43 | 2,43 |
| Pèrdua mitjana, programació | 4,38 | 3,75 | 3,75 |

- **P1 (D136): s'adopta.** (a) 8 contra 7 casos «tan bo»; (b) pèrdua mitjana menor; (c) cap primer de P1 deixa de
  funcionar. La diferència ve gairebé tota del cas del Yi; als altres set casos el canvi és neutral.
- **P2 (D137): s'adopta.** Als 4 casos de programació, P3 té els mateixos casos «tan bo» que P1 i la mateixa pèrdua, i als
  4 de xat el primer és el mateix. Compleix el criteri sense canviar cap primer recomanat.

## Llista d'inspecció (programació)

| Cas | P0 i P1: models de codi inspeccionats | P3 |
|---|---|---|
| 2060, ús comercial | cap | Coder-0.5B, 1.5B i 3B |
| 2060, petit equip | cap | Coder-0.5B, 1.5B i 3B (el 3B, segon recomanat) |
| 4060, ús comercial | Coder-7B | Coder-7B, 0.5B, 1.5B i 3B |
| 4060, petit equip | Coder-7B | Coder-7B, 0.5B, 1.5B i 3B |

El Qwen2.5-Coder-3B s'inspecciona en 4 de 4 casos amb P3 i en cap amb P0 o P1. D137 millora la cobertura de candidats, no
la qualitat del primer recomanat.

Després de la campanya, una revisió va trobar que, a la implementació de P3, un candidat amb senyal de codi podia saltar-se
criteris de la preselecció que van abans de la puntuació: un repositori marcat com d'una altra tasca, o, si no se'n sap la
mida, un sense GGUF ni `text-generation`. A la versió adoptada, el senyal de codi només tria entre els candidats que passen
aquests criteris igual que el primer del grup. Cap dels models de codi de la campanya (tots GGUF de Qwen2.5-Coder, de mida
coneguda i sense una altra tasca) quedava afectat.

## Límits

Són 8 casos, a dues màquines ja conegudes i només en anglès, amb intervals d'entre ±12 i ±15 punts. La prova mostra que
P1 corregeix l'error del desempat per mida en un cas nou sense empitjorar els altres, i que P3 corregeix la preselecció
sense cap cost. No demostra que cap de les dues polítiques sigui millor en general.
