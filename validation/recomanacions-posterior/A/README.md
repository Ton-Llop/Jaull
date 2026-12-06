# Comprovació posterior a la màquina A (6 de desembre de 2026)

**Fora del preregistre.** A la comparació de recomanacions ([resultats](../../../docs/TFG/resultats-recomanacions.md)),
Jaull va posar primer per a xat el Yi-1.5-6B en `Q3_K_M` (17 de 50) i segon el Qwen3.5-4B en `Q5_K_M` (43 de 50). Els dos
plans empataven en tots els eixos i els va separar la mida. Després de veure-ho es va afegir un desempat
(D133 a [DECISIONS](../../../docs/TFG/DECISIONS.md)): entre plans igual de capaços, 4 bits o més abans que la mida. Aquí es
tornen a demanar les dues llistes de Jaull a la mateixa màquina amb aquest canvi (commit `fb6f086`), per veure què recomana
ara i si els seus tres primers funcionen. Els resultats preregistrats no canvien.

## Fitxers

| Fitxer | Què és |
|---|---|
| `jaull-N1.jsonl`, `jaull-N2.jsonl` | Les mateixes ordres de `jaull recommend` que a la campanya |
| `llistes.sha256` | Hash de les dues llistes, desat abans de mesurar |
| `temps.txt` | Commit de Jaull i segons fins a tenir cada recomanació |
| `candidats.csv` | Els tres primers de Jaull, escrits per `candidats_jaull.py` |
| `copiats.txt` | Models copiats de `../../recomanacions-20261205/A/mesures` en lloc de tornar-los a mesurar |
| `resultats.md` | Sortida de `puntua_recomanacions.py` |

Ho genera `scripts/tfg/posterior.ps1 -Machine A`.

## Resultat

| Necessitat | Tres primers abans | Tres primers ara |
|---|---|---|
| Xat (IFEval, 50) | Yi-1.5-6B Q3_K_M 17, Qwen3.5-4B Q5_K_M 43, Qwen2.5-3B Q5_K_M 28 | Qwen3.5-4B 43, Qwen2.5-3B 28, MiniCPM5-2B Q4_K_M 36 |
| Programació (HumanEval, 40) | Qwen3.5-4B 36, Qwen2.5-3B 33, MiniCPM5-2B 38 | la mateixa llista (MiniCPM5-2B 37, aclariment 2) |

El primer per a xat passa a ser el millor candidat mesurat a la campanya en aquest cas (43 de 50). Els sis funcionen. El Yi
baixa al cinquè lloc. La llista de programació no canvia.

## Aclariments

1. **Còpies.** El Qwen3.5-4B i el Qwen2.5-3B ja s'havien mesurat a la campanya per a les dues necessitats, amb el mateix
   fitxer, la mateixa màquina i el mateix `-ngl`, i se'n van copiar les mesures. La primera versió de `posterior.ps1`
   també va copiar el MiniCPM5-2B, que a la campanya només s'havia mesurat per a programació, i el mesurador se'l va
   saltar. Es va esborrar la còpia i es va mesurar de nou per a les dues necessitats; l'script ara només copia un model
   mesurat per a totes les necessitats que té aquí.
2. **Repetició del MiniCPM5-2B a HumanEval.** A la campanya va fer 38 de 40 i aquí 37 de 40, amb el mateix fitxer i la
   mateixa màquina. llama-server no és del tot determinista; la diferència és dins l'interval.
3. **Una sola màquina i un sol cas.** El desempat es va triar després de veure aquest cas, així que això comprova que fa
   el que s'esperava, no que millori les recomanacions en general. A la RTX 4060, segons els criteris de l'informe
   guardat, el primer no canviaria: el Llama-3.1-8B hi és «strong» i el Qwen3.5-4B, «adequate» (D133). No s'hi ha
   tornat a executar.
4. **Abast del canvi als sis casos.** Reordenant els cinc primers de cada informe guardat de la campanya
   (`jaull-N*.jsonl` d'A, B i C) amb el criteri de D133, el top-3 només canvia a A-N1, i surt el mateix que en aquesta
   repetició. A B tots els primers són Q3 «strong» i el primer Q4 o més és «adequate»; a A-N2 i a C no hi ha cap Q3.
   La simulació no veu candidats de més avall del cinquè.
