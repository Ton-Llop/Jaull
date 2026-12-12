# Preregistre: predictor de velocitat de generació a CPU

Data: 12 de desembre de 2026. Aquest document es puja al repositori abans de la primera mesura.

## Pregunta

A CPU, amb llama.cpp, generar cada token obliga a llegir tot el model de la RAM. Si és així, la
velocitat de generació d'un model dens es pot predir com

    tg128 predit = B / bytes del GGUF

on B és l'amplada de banda efectiva de la màquina, calculada amb una sola mesura d'un model de
calibració: B = bytes de la calibració × tg128 de la calibració.

La pregunta és si aquesta predicció encerta amb models que no s'han fet servir per proposar-la.

## D'on surt

De 16 mesures del portàtil sense GPU a les comparacions de recomanacions (desembre), en 14 el
producte bytes × tg128 va entre 30 i 38 GB/s. Les dues excepcions són un model de 0,5 GB i una
quantització Q1_0. Aquestes dades han servit per proposar la fórmula i no compten com a validació.

## Abast

- Models densos, en GGUF de 1 GB o més, amb quantitzacions de Q4_K a Q8_0.
- llama.cpp b11889 per a CPU, `-ngl 0`, tants fils com nuclis físics.
- Queden fora els MoE, els models de menys d'1 GB i les quantitzacions Q1, Q2 i IQ.

## Màquina

El portàtil sense GPU (Ryzen 5 5500U, 16 GB de RAM), endollat i amb la suspensió desactivada. WSL
queda obert i sense feina, i no hi ha cap altre programa en marxa. És la mateixa màquina d'on surt la
fórmula. Els models, en canvi, són nous. La segona fase, amb el mateix protocol, serà a CPU sola als
PC de la RTX 2060 i la RTX 4060.

## Models

Calibració: `bartowski/SmolLM2-1.7B-Instruct-GGUF`, Q8_0 (1,82 GB).

Validació, cap mesurat mai en aquesta màquina:

| Repositori | Quantització | GB |
|---|---|---:|
| bartowski/gemma-2-2b-it-GGUF | Q4_K_M | 1,71 |
| bartowski/Llama-3.2-3B-Instruct-GGUF | Q4_K_M | 2,02 |
| bartowski/Phi-3.5-mini-instruct-GGUF | Q4_K_M | 2,39 |
| Qwen/Qwen2.5-3B-Instruct-GGUF | Q5_K_M | 2,44 |
| bartowski/Mistral-7B-Instruct-v0.3-GGUF | Q4_K_M | 4,37 |
| Qwen/Qwen2.5-7B-Instruct-GGUF | Q4_K_M (dues parts) | 4,68 |
| bartowski/granite-3.1-8b-instruct-GGUF | Q4_K_M | 4,94 |
| bartowski/gemma-2-9b-it-GGUF | Q4_K_M | 5,76 |

## Procediment

`scripts/tfg/mesura_velocitat_cpu.py`:

1. Mesura la calibració amb llama-bench, amb els mateixos paràmetres que
   `mesura_recomanacions.py` (`-p 512 -n 128 -r 3 -fa off`, KV en f16).
2. Calcula B i escriu `prediccions.json` amb el tg128 predit de cada model, a partir de la mida
   que dona el Hub, abans de baixar cap model de validació. En desa l'empremta SHA-256.
3. Baixa cada model, el mesura igual i l'esborra.
4. Torna a mesurar la calibració al final per veure si la màquina ha canviat durant la nit.

## Criteri

Error relatiu: e = (predit − mesurat) / mesurat.

- El predictor es valida si |e| ≤ 15 % en almenys 7 dels 8 models i la mitjana de |e| és ≤ 10 %.
- Si la calibració final difereix més d'un 10 % de la inicial, el resultat es dona com a obtingut amb
  la màquina inestable.
- Es dona també el biaix mitjà (la mitjana de e amb signe).

Si el predictor no es valida, no s'afegeix a Jaull, i la memòria ho diu.

## Què ve després

Aquest preregistre només valida el predictor. Si es valida, l'ús que se'n farà queda fixat ara,
abans de veure'n els resultats:

- Jaull mostra la velocitat predita a cada pla de CPU, marcada com a estimació.
- A la prioritat Speed, la velocitat predita és la primera clau d'ordenació dels plans de CPU.
- A Balanced, per a xat a CPU, els plans per sota de 5 tok/s passen al darrere. El llindar ve de la
  velocitat de lectura: unes 240 paraules per minut (Brysbaert, 2019), unes 4 paraules per segon,
  que són uns 5 tokens per segon.

L'efecte d'aquestes regles en l'ordenació es valida a part, amb casos nous i un preregistre propi.
