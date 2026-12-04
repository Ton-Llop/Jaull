# Preregistre: què recomanen Jaull, llmfit i canirun.ai, i què funciona de debò

Escrit el 4 de desembre de 2026, abans de recollir cap recomanació i abans de mesurar. Quan es comiteja, les hipòtesis, els
criteris i la puntuació queden fixats. Tot el que surti es presenta tal com és, també si una hipòtesi falla.

## 1. Pregunta

L'ordenació de Jaull tria millor que les eines semblants (llmfit i canirun.ai) i que dues regles simples? Fins ara el
recomanador només s'havia validat en un cas controlat (`validacio-recomanador.md`), i la memòria ho reconeix com la part
menys demostrada del treball. Aquesta campanya mesura el que recomana cada eina a les mateixes màquines i amb la mateixa
necessitat.

La qualitat es mesura amb una prova curta i igual per a tots els candidats, que es corregeix automàticament: 50 prompts
d'IFEval per al xat i 40 problemes de HumanEval per a la programació, amb un límit de 30 minuts. No és una avaluació
completa (un IFEval sencer són hores), però és la mateixa per a totes les eines, i les diferències es jutgen amb
l'interval de Wilson perquè dues preguntes de diferència no decideixin res.

## 2. Màquines

| Màquina | Maquinari | Backend |
|---|---|---|
| A | AMD Ryzen 5 3600, 16 GiB de RAM, NVIDIA RTX 2060 6 GiB, Windows 11 natiu | CUDA |
| B | AMD de 8 nuclis i 16 fils (Zen 3), 31,9 GiB de RAM, NVIDIA RTX 4060 8 GiB, Windows 11 natiu | CUDA |
| C | Portàtil AMD Ryzen 5 5500U, 15,7 GiB de RAM, sense GPU dedicada, Windows 11 natiu | CPU |

Totes amb llama.cpp b11889 (`d854d98bae59`), instal·lat amb `jaull runtime install`. Abans de cada sessió es desa l'estat
de la màquina (RAM i VRAM lliures, processos oberts) i es tanquen els programes que no calen.

## 3. Necessitats

| Codi | Necessitat | Com es demana a cada eina |
|---|---|---|
| N1 | Xat general en anglès, una persona, interactiu | Jaull: assistent amb «General chat», prioritat Balanced, ús comercial no requerit. llmfit i canirun.ai: la categoria de xat o general, si en tenen |
| N2 | Programació, una persona, interactiu | Jaull: «Coding», prioritat Balanced. llmfit i canirun.ai: la categoria de codi, si en tenen |

Context de 8.192 tokens a totes les mesures.

## 4. Procediment

### 4.1 Recollir les recomanacions (abans de descarregar res)

Per a cada màquina i necessitat, el mateix dia i en aquest ordre:

1. **Jaull** (aplicació d'escriptori o TUI, versió del commit de la campanya): desar el top 5 i l'informe exportat (JSON
   i Markdown), que inclou tots els plans inspeccionats.
2. **llmfit 1.1.10**, amb el catàleg que porta (sense `llmfit update`), i la sortida JSON completa:
   `llmfit recommend -n 3 --use-case chat --runtime llamacpp --max-context 8192 --output-llamacpp` (N1) i el mateix amb
   `--use-case coding` (N2).
3. **canirun.ai**: desar una captura de pantalla i la data. Si el navegador no detecta bé la VRAM o la RAM, s'hi posen a
   mà i s'anota.

Les tres llistes es comiteguen a `validation/recomanacions-<data>/` **abans de la primera mesura**.

### 4.2 Candidats

Per a cada màquina i necessitat, el conjunt de candidats és la unió de:

- els tres primers de cada eina;
- **R1, el més gran que hi cap:** entre els plans que l'informe de Jaull dona com a «hi cap sense offload», el de més
  paràmetres;
- **R2, el fitxer per 1,2:** entre els plans de l'informe de Jaull, el de més paràmetres amb un fitxer que, multiplicat
  per 1,2, cap a la VRAM lliure (A i B) o a la RAM lliure (C).

Si una eina recomana un model sense dir quin fitxer, es fa servir la quantització que indica en un repositori GGUF de
bartowski o d'unsloth. Si tampoc no indica la quantització, Q4_K_M. Cada substitució s'anota.

### 4.3 Mesures de cada candidat

1. **Funciona?** Arrencar `llama-server` amb `-c 8192` i la col·locació que indica l'eina que l'ha recomanat: per a
   llmfit, la de la seva ordre `llamacpp_command`; per a Jaull, la del seu pla; per a canirun.ai, tot a la GPU
   (`-ngl 99`) si diu que hi cap i `-ngl 0` si diu CPU; per a R1 i R2, tot a la GPU a A i B i `-ngl 0` a C. Generar 128
   tokens.
   - **Funciona** si carrega, genera, i deixa almenys 1.024 MiB lliures (VRAM a A i B segons la línia `projected` de
     llama.cpp, RAM a C), sense que la paginació creixi més de 512 MiB. És el mateix criteri de totes les campanyes.
2. **Velocitat:** `llama-bench -p 512 -n 128 -r 3` amb la mateixa col·locació, als que funcionen.
3. **Qualitat**, als que funcionen: lm-evaluation-harness amb `local-chat-completions` contra el mateix `llama-server`,
   una petició alhora, plantilla de xat del GGUF, temperatura 0, el raonament desactivat quan el model ho permet i com a
   màxim 512 tokens per resposta.
   - N1: tasca `ifeval` amb `--limit 50` (els 50 primers prompts del conjunt, sempre els mateixos). Mètrica: encert estricte
     per prompt.
   - N2: tasca `humaneval_instruct` amb `--limit 40` (els 40 primers problemes); si la versió instal·lada no la té,
     `humaneval`. Mètrica: pass@1. El codi s'executa amb `HF_ALLOW_CODE_EVAL=1` i `--confirm_run_unsafe_code`, a la
     màquina de mesura.
   - **Límit de 30 minuts** per prova. Si no acaba, el candidat no és apte per a ús interactiu en aquella màquina.
   - Es desen la versió de lm-evaluation-harness, l'ordre exacta i les respostes (`--log_samples`).
4. **Temps fins a la recomanació:** des que es demana fins que l'eina mostra la llista.

Aturada de seguretat: si la RAM lliure baixa d'1 GiB, s'atura el procés i el cas compta com que no funciona.

## 5. Puntuació (fixada abans de mesurar)

Per a cada eina, màquina i necessitat:

| Mesura | Definició |
|---|---|
| M1. Top 3 que funciona | Quants dels tres primers funcionen, segons 4.3.1 |
| M2. El primer funciona | Sí o no |
| M3. Velocitat del primer | tg128 del primer, si funciona |
| M4. Qualitat del primer | Encerts del primer a la prova de 4.3.3, amb l'interval de Wilson del 95 % |
| M5. Respecte al millor | El «millor observat» és, entre tots els candidats que funcionen i acaben la prova dins dels 30 minuts, el de més encerts; si n'hi ha diversos amb els mateixos encerts, el de més paràmetres. El primer de l'eina és **tan bo com el millor** si el seu interval de Wilson se solapa amb el del millor; si no, es dona la diferència en punts. Si el primer no funciona o no acaba la prova, no és tan bo com el millor |
| M6. Concreció | Si la recomanació diu el fitxer i la quantització (sí, només la quantització, o només el model) |
| M7. Temps | Segons fins a tenir la recomanació |

Es fixa abans de mesurar perquè ningú no pugui ajustar la regla després per afavorir una eina.

## 6. Hipòtesis

- **H1.** Tots els tres primers de Jaull funcionen a les tres màquines i amb les dues necessitats (M1 = 3 a tots sis casos).
- **H2.** Almenys en un dels sis casos, llmfit o canirun.ai recomanen entre els tres primers un model que no funciona amb
  el criteri d'1 GiB lliure.
- **H3.** El primer de Jaull és tan bo com el millor observat (M5) en almenys 4 dels sis casos.
- **H4.** R2 (fitxer per 1,2) recomana almenys en un cas un model que no funciona.

Cap hipòtesi no es retoca després de veure les llistes. Si una eina es nega a respondre o no té la categoria demanada,
s'anota i aquell cas no es puntua per a aquella eina.

## 7. Què no diu aquesta campanya

- Res més que el que mesuren 50 prompts d'IFEval i 40 problemes de HumanEval: diferències petites no es poden
  distingir, i la prova no diu res de programar en un projecte real ni de respondre en català.
- Res fora d'aquestes tres màquines, aquestes dues necessitats i aquest dia: les llistes de llmfit (catàleg fix) i de
  canirun.ai (web que canvia) poden ser diferents un altre dia.
- La velocitat amb un context gairebé buit; amb el context ple és més baixa (figura 21 de la memòria).
