# Anàlisi de l'estimador amb les dades existents

Generat per `scripts/tfg/analisi_estimador.py` a partir de `validation/`. Cap mesura nova. Criteri de totes les campanyes: funciona si genera i queda almenys 1 GiB lliure (a CPU, a més, sense que la paginació creixi més de 512 MiB).

## 1. Ablació: cada regla contra el que va passar

«Jaull amb 1 GiB (fins a D134)» és la regla vigent a totes les campanyes (també a CPU 1 i 2, que es van predir amb la regla anterior): pesos + KV + 256 MiB + 1 GiB. Les altres en treuen o en canvien una part. La reserva que depèn de la targeta (D134) es va validar després, amb el seu propi criteri (resultats-reserva-d134.md). FP: aprova una configuració que no funciona. FN: en rebutja una que funciona. «No jutja»: Jaull no en pot estimar el KV (el Phi-3.5, `auto_map`).

| Campanya | Regla | Encerts | FP | FN | No jutja | Encert (IC 95 % de Wilson) |
|---|---|---:|---:|---:|---:|---|
| CPU 1 | Jaull amb 1 GiB (fins a D134) | 47 de 48 | 0 | 1 | 0 | 97,9 % (89,1 % a 99,6 %) |
| CPU 1 | Jaull sense reserva | 47 de 48 | 1 | 0 | 0 | 97,9 % (89,1 % a 99,6 %) |
| CPU 1 | Overhead i reserva antics | 44 de 48 | 0 | 4 | 0 | 91,7 % (80,4 % a 96,7 %) |
| CPU 1 | KV a totes les capes (abans de D125) | 47 de 48 | 0 | 1 | 0 | 97,9 % (89,1 % a 99,6 %) |
| CPU 1 | Fitxer per 1,2 | 47 de 48 | 0 | 1 | 0 | 97,9 % (89,1 % a 99,6 %) |
| CPU 1 | Només el fitxer | 44 de 48 | 4 | 0 | 0 | 91,7 % (80,4 % a 96,7 %) |
| CPU 2 | Jaull amb 1 GiB (fins a D134) | 29 de 29 | 0 | 0 | 0 | 100,0 % (88,3 % a 100,0 %) |
| CPU 2 | Jaull sense reserva | 28 de 29 | 1 | 0 | 0 | 96,6 % (82,8 % a 99,4 %) |
| CPU 2 | Overhead i reserva antics | 29 de 29 | 0 | 0 | 0 | 100,0 % (88,3 % a 100,0 %) |
| CPU 2 | KV a totes les capes (abans de D125) | 29 de 29 | 0 | 0 | 0 | 100,0 % (88,3 % a 100,0 %) |
| CPU 2 | Fitxer per 1,2 | 28 de 29 | 1 | 0 | 0 | 96,6 % (82,8 % a 99,4 %) |
| CPU 2 | Només el fitxer | 28 de 29 | 1 | 0 | 0 | 96,6 % (82,8 % a 99,4 %) |
| CPU 3 (Windows) | Jaull amb 1 GiB (fins a D134) | 12 de 12 | 0 | 0 | 1 | 100,0 % (75,7 % a 100,0 %) |
| CPU 3 (Windows) | Jaull sense reserva | 10 de 12 | 2 | 0 | 1 | 83,3 % (55,2 % a 95,3 %) |
| CPU 3 (Windows) | Overhead i reserva antics | 12 de 12 | 0 | 0 | 1 | 100,0 % (75,7 % a 100,0 %) |
| CPU 3 (Windows) | KV a totes les capes (abans de D125) | 12 de 12 | 0 | 0 | 1 | 100,0 % (75,7 % a 100,0 %) |
| CPU 3 (Windows) | Fitxer per 1,2 | 9 de 13 | 4 | 0 | 0 | 69,2 % (42,4 % a 87,3 %) |
| CPU 3 (Windows) | Només el fitxer | 9 de 13 | 4 | 0 | 0 | 69,2 % (42,4 % a 87,3 %) |
| CPU 3 (WSL2) | Jaull amb 1 GiB (fins a D134) | 12 de 12 | 0 | 0 | 1 | 100,0 % (75,7 % a 100,0 %) |
| CPU 3 (WSL2) | Jaull sense reserva | 12 de 12 | 0 | 0 | 1 | 100,0 % (75,7 % a 100,0 %) |
| CPU 3 (WSL2) | Overhead i reserva antics | 11 de 12 | 0 | 1 | 1 | 91,7 % (64,6 % a 98,5 %) |
| CPU 3 (WSL2) | KV a totes les capes (abans de D125) | 12 de 12 | 0 | 0 | 1 | 100,0 % (75,7 % a 100,0 %) |
| CPU 3 (WSL2) | Fitxer per 1,2 | 9 de 13 | 4 | 0 | 0 | 69,2 % (42,4 % a 87,3 %) |
| CPU 3 (WSL2) | Només el fitxer | 7 de 13 | 6 | 0 | 0 | 53,8 % (29,1 % a 76,8 %) |
| B60 | Jaull amb 1 GiB (fins a D134) | 11 de 15 | 0 | 4 | 0 | 73,3 % (48,0 % a 89,1 %) |
| B60 | Jaull sense reserva | 14 de 15 | 1 | 0 | 0 | 93,3 % (70,2 % a 98,8 %) |
| B60 | Overhead i reserva antics | 7 de 15 | 0 | 8 | 0 | 46,7 % (24,8 % a 69,9 %) |
| B60 | KV a totes les capes (abans de D125) | 8 de 15 | 0 | 7 | 0 | 53,3 % (30,1 % a 75,2 %) |
| B60 | Fitxer per 1,2 | 11 de 15 | 4 | 0 | 0 | 73,3 % (48,0 % a 89,1 %) |
| B60 | Només el fitxer | 11 de 15 | 4 | 0 | 0 | 73,3 % (48,0 % a 89,1 %) |

Les execucions d'una campanya comparteixen màquina i models: els intervals descriuen aquestes mostres, no la població de màquines.

## 2. Error de memòria (regla amb 1 GiB, predit menys reservat per llama.cpp)

| Campanya | Casos | Error mitjà (biaix) | MAE | Error màxim | Error relatiu mitjà |
|---|---:|---:|---:|---:|---:|
| CPU 1 | 44 | +84 | 144 | +343 | 2,8 % |
| CPU 2 | 29 | +127 | 172 | +798 | 6,7 % |
| CPU 3 (Windows) | 11 | +153 | 153 | +355 | 4,0 % |
| CPU 3 (WSL2) | 6 | +184 | 184 | +355 | 6,2 % |
| B60 | 15 | +539 | 539 | +1.039 | 2,5 % |

## 3. Nivells de viabilitat dels casos que Jaull aprova

| Campanya | Aprovats per Jaull | Carreguen | Generen | Amb 1 GiB lliure | Execucions |
|---|---:|---:|---:|---:|---:|
| CPU 1 | 41 | 41 | 41 | 41 | 48 |
| CPU 2 | 28 | 28 | 28 | 28 | 29 |
| CPU 3 (Windows) | 8 | 8 | 8 | 8 | 13 |
| CPU 3 (WSL2) | 6 | 6 | 6 | 6 | 13 |

A la B60 el veredicte surt de la línia `projected` de llama.cpp, no d'una execució completa de cada cas. L'offload a la RTX 2060 (`resultados-offload-2060.md`): 6 casos aprovats; 6 carreguen; 5 generen i queden amb més d'1 GiB de VRAM lliure; el 14B es va aturar per la RAM (mmap) abans de generar, de manera que és un fals positiu de viabilitat operativa encara que la VRAM prevista fos correcta.
