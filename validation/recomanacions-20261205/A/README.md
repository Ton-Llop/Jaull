# Recomanacions a la màquina A (5 de desembre de 2026)

Màquina A del [preregistre](../../../docs/TFG/preregistre-recomanacions.md): AMD Ryzen 5 3600, 16 GiB de RAM, NVIDIA
RTX 2060 de 6 GiB, Windows 11 natiu, llama.cpp b11889 CUDA. Estat de la màquina a `estat-maquina.txt`.

## Fitxers

| Fitxer | Què és |
|---|---|
| `jaull-N1.jsonl`, `jaull-N2.jsonl` | `jaull recommend --use-case general_chat\|coding --priority balanced --language English --commercial-use no --json` |
| `llmfit-N1.json`, `llmfit-N2.json` | `llmfit --max-context 8192 recommend -n 3 --use-case chat\|coding --runtime llamacpp --output-llamacpp` |
| `llistes.sha256` | Hash de les quatre llistes, desat abans de la primera mesura |
| `temps.txt` | Segons fins a tenir cada recomanació (M7) |
| `candidats.csv` | Candidats amb el fitxer GGUF i la col·locació (`ngl`, -1 = totes les capes a la GPU) |

Ho genera `scripts/tfg/nit.ps1 -Machine A`. Els tres primers de Jaull els escriu `candidats_jaull.py`; R1 i R2 surten de
`candidats_regles.py`, que imprimeix tots els plans amb la mida del fitxer.

## Aclariments

1. **Llistes congelades amb un hash.** Les llistes es van recollir i mesurar la mateixa nit, sense poder-les comitejar
   abans. `llistes.sha256` en guarda el hash abans de la primera mesura, i coincideix amb els fitxers comitejats.
2. **canirun.ai es recull l'endemà**, després d'haver començat les mesures. canirun.ai no veu cap mesura, així que no hi
   pot influir.
3. **Col·locació.** Jaull dona `--n-gpu-layers -1` (totes les capes a la GPU) per als tres primers. llmfit dona
   `-ngl all` o «GPU». R1 i R2 van tot a la GPU, com diu el preregistre.
4. **Primera nit invàlida.** `candidats_jaull.py` no llegia el `-1` de Jaull i va deixar la columna `ngl` buida, de
   manera que es va mesurar tot a la CPU. Aquelles mesures són a `mesures-invalides/cpu-per-error-ngl/`. A més, a
   Windows totes les proves de HumanEval fallaven (vegeu el punt 5), i la taula final de lm-eval petava en una consola
   cp1252 després de desar els resultats.
5. **HumanEval a Windows.** La mètrica `code_eval` de `evaluate` no funciona a Windows. Es fa servir
   `humaneval_instruct_win` (`scripts/tfg/lm_eval_tasks/`), amb els mateixos prompts i el mateix pass@1 que
   `humaneval_instruct`, però cada programa s'executa en un procés de Python a part (10 s com a màxim). Amb les 40
   solucions canòniques dona 1,0. El filtre també canvia: a través de l'API de xat, la resposta repeteix el prefix i la
   funció sencera dins d'un bloc de codi, i el filtre original, que talla al primer bloc, només en deixava el prefix
   (0 de 40 amb qualsevol model). El nou fa servir el primer bloc ```` ```python ```` si defineix la funció. Amb les
   mateixes respostes d'un Qwen3.5-0.8B, el filtre original dona 0 de 40 i el nou 17 de 40.
6. **Memòria cau de prompts desactivada** (`--cache-ram 0`) a totes les mesures. Per defecte, `llama-server` reserva
   fins a 8 GiB de RAM per a converses anteriors, i durant la prova de qualitat només s'omple de prompts que no es
   tornen a fer servir.

7. **Marge de VRAM mesurat, no previst.** El preregistre deia que el marge d'1 GiB es miraria a la línia `projected`
   de llama.cpp, però aquesta línia només s'escriu amb el registre detallat (`-lv 4`), que l'script no demanava. El
   criteri aplicat és el mínim de VRAM lliure que dona `nvidia-smi` durant la prova de funcionament
   (`works_test.min_vram_free_mib`). No canvia cap veredicte: els candidats que no funcionen per VRAM es queden entre 50
   i 219 MiB lliures, i els que funcionen més justos es queden a 1.150 MiB (A) i 1.266 MiB (B). La VRAM lliure real sol
   ser menor que la que preveu llama.cpp, perquè inclou el context de CUDA i el que fa servir Windows.
8. **Memòria cau corrompuda al Yi.** La prova IFEval del Yi-1.5-6B va fallar als 91 s amb `database disk image is
   malformed`: la base de dades de la memòria cau de lm-eval venia d'un intent anterior interromput. És a
   `mesures-invalides/` i es torna a mesurar. Des d'aleshores, cada prova de qualitat comença amb la memòria cau buida.
9. **Servidor penjat al Yi.** A la repetició del 6 de desembre, les 41 primeres respostes van sortir en uns 3,5 minuts,
   i a la 42 `llama-server` va deixar de generar: cap error, cap tancament i res més al registre. lm-eval va esperar
   300 s tres vegades i va acabar amb `ReadTimeout` als 20 minuts. La RAM (mínim 9,6 GiB lliures) i la VRAM estaven
   bé. Com que el servidor seguia viu, l'script no el va reiniciar. Abans de tornar-ho a provar es va fixar la regla:
   si el tercer intent acabava, es puntuaria aquest; si es tornava a penjar, comptaria com a prova fallada i no es
   repetiria més. El tercer intent va acabar en 5 minuts (17 de 50) i és el que es puntua. L'intent penjat és a
   `mesures-invalides/Yi-1.5-6B-Chat.Q3_K_M-ngl-1-servidor-penjat/`. No se sap per què es va penjar; el reinici del
   wifi de la màquina no n'hauria de ser la causa, perquè el trànsit és tot a `127.0.0.1`.

## canirun.ai

Captures `canirun-llista.png` (la llista que es puntua, «Chat, code and reasoning») i `canirun-tiny.png` (una categoria
que no es puntua). La web va detectar sola la RTX 2060 de 6 GB (~336 GB/s); la RAM la mostra arrodonida a 16 GB, no
la xifra exacta (15,9 GiB). Recomana Qwen 3.5 9B, Qwen3-VL 8B i Bonsai
27B, tots tres a la GPU. La fitxa de cada model dona la quantització: Q4_K_M (5,1 GB), Q4_K_M (5,0 GB) i Q1_0 (4,4 GB).
Els fitxers són els d'unsloth per als dos Qwen (Qwen3-VL en versió Instruct) i el repositori oficial per al Bonsai, com a
la màquina C.

## Substitucions de fitxer (llmfit)

| Recomanació | Fitxer mesurat | Per què |
|---|---|---|
| `amd/Llama-3.3-70B-Instruct-w4a16-…` (Q2_K) | bartowski Llama-3.3-70B-Instruct Q2_K (24,6 GiB) | Quantització w4a16 d'un 70B; el repositori no és accessible. llmfit hi compta 11,3B paràmetres |
| `r-karra/gemma-4-kjv-bible-instruct` | cap | Accés restringit i cap GGUF públic: compta com que no funciona |
| `typhoon-ai/llama3.2-typhoon2-3b-instruct` | mradermacher Q8_0 | El de l'ordre del mateix llmfit |
| `unsloth/Qwen2.5-Coder-3B-bnb-4bit` | bartowski Qwen2.5-Coder-3B Q8_0 | bnb-4bit del model base (no instruct); unsloth no en té GGUF |
| `ryzdfm/qwen2.5-coder-3b-claude_opus_4.6-distilled` | cap | Només safetensors |
| `unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit` | unsloth Qwen2.5-Coder-3B-Instruct Q8_0 | Mateix model en GGUF |
