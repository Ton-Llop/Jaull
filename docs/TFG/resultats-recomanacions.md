# Resultats: què recomanen Jaull, llmfit i canirun.ai, i què funciona de debò

Preregistre: `preregistre-recomanacions.md`, comitejat (`aae6fbf`) el 4 de desembre de 2026, abans de recollir cap
recomanació. Mesurat del 4 al 6 de desembre de 2026 amb llama.cpp b11889 i lm-evaluation-harness 0.4.13. Jaull al commit
`c5b188e`, llmfit 1.1.10. No s'ha tocat `src/`.

Evidència per màquina, amb les taules completes (M1 a M7 i cada candidat):

| Màquina | Maquinari | Carpeta |
|---|---|---|
| A | Ryzen 5 3600, 16 GiB, RTX 2060 6 GiB | `validation/recomanacions-20261205/A/` |
| B | Ryzen 7 5800X, 32 GiB, RTX 4060 8 GiB | `validation/recomanacions-20261205/B/` |
| C | Portàtil Ryzen 5 5500U, 15,4 GiB, només CPU | `validation/recomanacions-20261204/C/` |

Cada carpeta té `resultats.md` (generat amb `scripts/tfg/puntua_recomanacions.py`), el `README.md` amb els aclariments i
les desviacions, i `mesures/` amb el registre del servidor, les respostes de lm-eval i el `resultat.json` de cada
candidat.

## En resum

- **H1 es compleix.** Els tres primers de Jaull funcionen als sis casos (18 de 18). llmfit en té 8 de 18 que funcionin i
  canirun.ai, 12 de 18.
- **H2 es compleix.** llmfit recomana repositoris sense GGUF (MLX, bnb-4bit, safetensors, accés restringit), un 70B que
  compta com a 11,3B i 14B en Q2_K que no deixen marge de VRAM a 8K. canirun.ai recomana a la 2060 dos models que no
  deixen 1 GiB de VRAM lliure, i al portàtil un MoE de 12B que la guàrdia de RAM atura.
- **H3 es compleix pel mínim: 4 de 6.** El primer de Jaull és tan bo com el millor a A-N2, B-N1, B-N2 i C-N2. No ho és a
  A-N1 (el Yi-1.5-6B treu 17 de 50, 52 punts per sota del millor) ni a C-N1 (cap model de 8–9B acaba la prova en
  30 minuts a la CPU).
- **H4 no es compleix.** R2 (fitxer per 1,2 contra la memòria lliure) no recomana mai un model que no funcioni.
- **Les regles simples igualen Jaull en qualitat.** R2 és tan bo com el millor en 4 de 6 casos, com Jaull, i R1 en 3
  de 6. Però totes dues trien entre els plans que Jaull ja ha calculat i amb la mida que Jaull dona per bona, així que
  avalen l'estimació de memòria de Jaull més que no pas la seva ordenació.

## Taula conjunta

M1: quants dels tres primers funcionen. M2: si funciona el primer. M5: si el primer és tan bo com el millor observat
(intervals de Wilson del 95 % que se solapen).

| Eina | M1 (de 18) | M2 (de 6) | M5 «tan bo» (de 6) | M6 | M7 N1 | M7 N2 |
|---|---:|---:|---:|---|---:|---:|
| Jaull | 18 | 6 | 4 | fitxer als 6 | 48–59 s | 17–23 s |
| llmfit | 8 | 2 | 2 | fitxer a 1 de 6 | 6–8 s | 6–8 s |
| canirun.ai | 12 | 2 | 2 | quantització | — | — |
| R1 | 6 de 6 | 6 | 3 | fitxer | — | — |
| R2 | 6 de 6 | 6 | 4 | fitxer | — | — |

R1 i R2 recomanen un sol model per cas. canirun.ai no té temps (M7) perquè la llista surt en obrir la web.

## Per cas

| Cas | Millor observat | Primer de Jaull | Veredicte (M5) |
|---|---|---|---|
| A-N1 | Qwen3.5-4B Q5_K_M, 43/50 (segon de Jaull) | Yi-1.5-6B-Chat Q3_K_M, 17/50 | 52 punts per sota |
| A-N2 | Qwen2.5-Coder-3B-Instruct Q8_0, 39/40 (tercer de llmfit) | Qwen3.5-4B Q5_K_M, 36/40 | tan bo |
| B-N1 | Qwen3-VL-8B-Instruct Q4_K_M, 42/50 (segon de canirun.ai) | Llama-3.1-8B-Instruct Q3_K_M, 36/50 | tan bo |
| B-N2 | Qwen3.5-9B Q3_K_M, 39/40 (tercer de Jaull) | Llama-3.1-8B-Instruct Q3_K_M, 33/40 | tan bo |
| C-N1 | Qwen3.5-0.8B Q4_K_M, 23/50 (segon de canirun.ai) | Qwen3.5-9B Q4_K_M, no acaba en 30 min (5,9 tok/s) | no |
| C-N2 | Qwen3.5-9B Q4_K_S, 39/40 (primer de Jaull) | el mateix | tan bo |

## Què se n'aprèn

1. **Jaull encerta el que funciona.** Cap dels seus 18 candidats falla per memòria, mentre que les altres eines en
   fallen 16 de 36, per manca de GGUF, de VRAM o de RAM.
2. **L'ordenació de Jaull no sempre posa primer el millor.** A A-N1 i B-N1 el primer és un model més antic (Yi-1.5,
   Llama-3.1) i el millor és més avall a la mateixa llista (Qwen3.5-4B segon a A, Qwen3.5-9B tercer a B). A A-N1 la
   diferència és gran. És una observació en dos casos, no una regla; com canviar l'ordenació queda per a treball futur.
3. **Sense GPU, que hi càpiga no vol dir que es pugui fer servir per xatejar.** A la màquina C els tres primers de Jaull
   per al xat funcionen, però a 5,9–7,6 tok/s no acaben els 50 prompts en 30 minuts. Per a programar, el mateix 9B és el
   millor (39 de 40). Jaull no té en compte la velocitat a l'hora d'ordenar per a un ús interactiu a la CPU.
4. **Jaull triga més però és més concret.** Dona sempre el fitxer exacte i la col·locació, a canvi de 17 a 59 s per
   recomanació, contra 6–8 s de llmfit. llmfit només dona l'ordre de llama.cpp en un dels sis casos, i canirun.ai mai no
   dona el fitxer.

## Comprovació posterior, fora del preregistre

A A-N1, el Yi-1.5-6B i el Qwen3.5-4B empataven en tots els criteris de Jaull i els va separar la mida (6B contra 4B), tot i
que el Yi només hi cabia en `Q3_K_M`. Després de la campanya es va afegir un desempat (D133): entre plans igual de capaços,
4 bits o més abans que la mida. Amb aquest canvi, a la mateixa màquina, el primer de Jaull per a xat és el Qwen3.5-4B
(43 de 50, el millor mesurat en aquest cas) i el tercer, el MiniCPM5-2B (36 de 50); els tres funcionen. La llista de
programació no canvia. Amb aquesta versió, H3 seria 5 de 6, però el desempat es va triar després de veure el cas i només
s'ha comprovat en aquesta màquina: no compta com a resultat preregistrat. Detall a
[recomanacions-posterior/A](../../validation/recomanacions-posterior/A/README.md).

## Desviacions i incidències

Totes estan explicades als README de cada màquina. Les que poden afectar la lectura:

- **HumanEval a Windows.** La mètrica `code_eval` no funciona a Windows. Es fa servir `humaneval_instruct_win`, amb els
  mateixos prompts i el mateix pass@1, i un filtre que agafa el primer bloc ```` ```python ```` (A, aclariment 5).
- **Memòria cau de prompts desactivada** (`--cache-ram 0`). Sense això, la memòria cau omplia la RAM fins que la guàrdia
  aturava el servidor (C, aclariment 6).
- **Marge de VRAM mesurat amb `nvidia-smi`**, perquè la línia `projected` de llama.cpp no surt sense `-lv 4`. No canvia
  cap veredicte (A, aclariment 7).
- **Llistes d'A i B congelades amb un hash** abans de mesurar, en lloc de comitejar-les abans (A, aclariment 1).
- **Primera nit d'A i B invàlida**: un error a l'script va posar tots els models a la CPU. Es va repetir tot.
- **El Yi d'A es va mesurar tres vegades**: memòria cau de lm-eval corrompuda, servidor penjat i, finalment, la mesura
  que es puntua. La regla per a l'últim intent es va fixar abans de veure'n el resultat (A, aclariments 8 i 9).

## Què no diu aquesta campanya

- Res més que el que mesuren 50 prompts d'IFEval i 40 problemes de HumanEval. Els intervals són amples (±12 a 15 punts)
  i per això gairebé tots els primers surten «tan bo»: la prova no distingeix diferències petites.
- Res fora d'aquestes tres màquines, aquestes dues necessitats i aquests dies.
- Jaull fa els plans amb 4.096 tokens de context i la mesura es fa amb 8.192. Tots els seus candidats han funcionat
  igualment, però el marge que mostra no és el del context mesurat.
- La velocitat amb el context gairebé buit; amb el context ple és més baixa.
