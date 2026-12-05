# Recomanacions a la màquina C (4 de desembre de 2026)

Màquina C del [preregistre](../../../docs/TFG/preregistre-recomanacions.md): portàtil AMD Ryzen 5 5500U, 15,4 GiB de RAM,
sense GPU dedicada, Windows 11 natiu. Estat de la màquina a `estat-maquina.txt`. Les llistes es van recollir amb el
preregistre ja comitejat (`aae6fbf`) i abans de descarregar o mesurar cap model.

## Fitxers

| Fitxer | Què és |
|---|---|
| `jaull-N1.jsonl`, `jaull-N2.jsonl` | `jaull recommend --use-case general_chat\|coding --priority balanced --language English --commercial-use no --json` (progrés i informe complet) |
| `llmfit-N1.json`, `llmfit-N2.json` | `llmfit --max-context 8192 recommend -n 3 --use-case chat\|coding --runtime llamacpp --output-llamacpp` |
| `canirun-deteccio.png`, `canirun-llista.png`, `canirun-tiny.png` | canirun.ai: el que detecta sol, la llista que es puntua i una categoria que no es puntua |
| `temps.txt` | Segons fins a tenir cada recomanació (M7) |
| `candidats.csv` | Els candidats a mesurar, amb el fitxer GGUF de cadascun |

## Aclariments fets abans de mesurar

1. **Ordre de llmfit.** `--max-context` és una opció global de llmfit i ha d'anar abans de `recommend`. El preregistre
   l'escrivia després; les opcions són les mateixes.
2. **canirun.ai no detecta la GPU des del navegador** («Unknown GPU», VRAM desconeguda, «≥8 GB» de RAM). Es va triar a mà
   **Vega 7 (shared)**, la gràfica integrada del 5500U, i la web va omplir sola 16 GB de memòria unificada, ~51 GB/s i
   16 GB de RAM. canirun.ai **no separa xat i programació**: la llista «Chat, code and reasoning» serveix per a N1 i N2.
   Dona la quantització de cada model, però no el repositori ni el fitxer.
3. **Empats a R1 i R2.** Tres candidats de 9B hi caben. A igualtat de paràmetres es tria el fitxer més gran, que és el
   sentit de «el més gran que hi cap». Els candidats que no són GGUF (Transformers en bfloat16) no compten, perquè no es
   poden mesurar amb llama.cpp. La RAM lliure de R2 és la que va llegir Jaull a cada cerca (7,55 i 7,34 GiB).
4. **Models sense GGUF.** Si no hi ha cap GGUF públic del model recomanat, no es pot executar amb llama.cpp i compta com
   que no funciona. Afecta tres recomanacions de llmfit (vegeu `candidats.csv`), demanades amb `--runtime llamacpp`.
5. **Fitxer de cada recomanació sense fitxer.** Repositori GGUF de bartowski o d'unsloth quan n'hi ha; si no, el
   repositori oficial o l'únic GGUF públic del model, i ho diu la columna `nota`.

## Aclariments fets durant la mesura

6. **El servidor s'aturava a la prova de qualitat per la guàrdia de RAM.** Amb el Qwen3.5-9B (prompt 14 de 50, als
   20 min) i el DeepSeek…heretic (prompt 26 de 50, als 24 min), `llama-server` es va tancar sense cap error al seu
   registre. Primer es va pensar que es tancava sol, perquè `stopped_for_ram` deia `false`, però aquella dada es desava
   abans de començar la prova de qualitat. La segona nit el servidor va sortir amb el codi 1, que és el de `taskkill /F`,
   i l'únic que fa `taskkill` durant la prova és la guàrdia d'1 GiB de RAM lliure. La causa més probable és la memòria
   cau de prompts de `llama-server` (fins a 8 GiB de RAM per defecte), que creix amb cada prompt de l'IFEval.
   Canvis a partir d'aquí:
   - la memòria cau de prompts es desactiva (`--cache-ram 0`) a totes les mesures;
   - la RAM es controla per separat a cada prova de qualitat (`quality.<N>.ram`);
   - si la guàrdia atura el servidor, la prova s'acaba i el cas compta com que no funciona (preregistre, 4.3);
   - si el servidor cau per una altra raó, es torna a arrencar i lm-eval continua on era (`--use_cache`), dins dels
     mateixos 30 minuts en total i amb tres intents com a màxim.

   Les mesures anteriors són a `mesures-invalides/` i es tornen a fer.
7. **Reinici de Windows Update.** La segona nit, Windows Update va reiniciar el portàtil a les 3:14, enmig de la prova del
   DeepSeek…heretic. Aquell candidat es torna a mesurar des de zero.
8. **HumanEval a Windows.** La mètrica `code_eval` de `evaluate` no funciona a Windows. Es fa servir
   `humaneval_instruct_win` (`scripts/tfg/lm_eval_tasks/`), igual que a les màquines A i B.

## Primera lectura (sense mesures)

- llmfit veu el portàtil com a «CPU+GPU» i recomana models d'1 a 2B, molts d'ells afinaments poc coneguts; només dona
  l'ordre de llama.cpp per a un dels sis.
- canirun.ai recomana un MoE de 12B, un 0,8B i un 27B d'1 bit.
- Jaull recomana models de 8 a 9B; el segon per al xat és un afinament «uncensored», que es mesura igual que la resta.
