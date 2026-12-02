# Preregistre de la campanya CPU 3: la regla nova de CPU (D131), a Windows i a WSL

Escrit el 2026-12-02, **abans de fer cap mesura d'aquesta campanya**. Les prediccions de Jaull (commit `0584fe9`, `src/` net) i de llmfit 1.1.10 són a
`validation/cpu-v3-20261202/predicciones/` amb el commit de Jaull i `src/` net (`commit.txt`), i aquest fitxer es comiteja
abans de mesurar. Després de la primera mesura no es modifica; les correccions van en una secció nova al final, amb data.

## Què es vol comprovar

D131 canvia la regla de CPU de Jaull: overhead de 256 MiB (abans, 512 MiB més el 10 % dels pesos) i una reserva d'1 GiB. La regla
es va triar amb les dades de les campanyes 1 i 2, i sobre aquestes dades no pot fallar. Aquí es comprova amb **models que no
s'han fet servir mai per calibrar**, i també a **WSL**, on no s'havia mesurat res de CPU.

1. Que, sense mmap, Jaull continua sense aprovar res que no funcioni, ara amb la regla ajustada.
2. Que l'estimació de memòria s'acosta més a llama.cpp que la de llmfit.
3. Que llama.cpp reserva el mateix a Windows i a WSL amb el mateix build i el mateix fitxer.

## Condicions

- El mateix portàtil de les campanyes 1 i 2: AMD Ryzen 5 5500U (6 nuclis), 15,7 GiB de RAM.
- **Windows natiu**, amb WSL apagat (`wsl --shutdown`). RAM lliure: la `AvailableMBytes` de Windows.
- **WSL2** (Ubuntu 24.04), recent engegat i sense res més obert, amb el límit per defecte de 7,6 GiB. RAM lliure: la
  `MemAvailable` de Linux.
- llama.cpp **b11889** només CPU als dos entorns (el binari oficial de Windows i el de Linux que instal·la Jaull).
- `llama-server -c N -np 1 -t 6 -lv 4 -lm none`, prompt fix, 128 tokens generats, temperatura 0, una execució per cas.
- Els models es baixen un cop a `C:\cpu-bench\models` i WSL els llegeix des de `/mnt/c`.
- Scripts: `scripts/cpu/windows/campanya-v3.ps1`, que crida `4-campanya.ps1` a Windows i `scripts/cpu/linux/campanya.sh` a WSL.

## Els casos

Set models, tots de `bartowski`, tots a la base de dades de llmfit 1.1.10. Previsualització amb el codi de D131, en MiB (les
definitives seran les de `validation/`). **Total** és el físic més la reserva d'1 GiB. llmfit: camí `cpu_only`.

| Cas | Fitxer | Context | Pesos | KV | Overhead | Físic (Jaull) | Total (Jaull) | llmfit | KV (llmfit) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M01 | Llama-3.2-1B Q4_K_M | 32.768 | 770 | 1.024 | 256 | 2.050 | 3.074 | 2.270 | 1.024 |
| M02 | gemma-2-2b-it Q4_K_M | 8.192 | 1.629 | 832 | 256 | 2.717 | 3.741 | 2.897 | 832 |
| M03 | Llama-3.2-3B Q4_K_M | 8.192 | 1.926 | 896 | 256 | 3.078 | 4.102 | 3.316 | 896 |
| M04 | Phi-3.5-mini Q4_K_M | 4.096 | 2.282 | no prediu | 256 | no prediu | no prediu | 4.317 | 1.536 |
| M05 | Llama-3.2-3B Q4_K_M | 32.768 | 1.926 | 3.584 | 256 | 5.766 | 6.790 | 6.004 | 3.584 |
| M06 | Mistral-7B-v0.3 Q4_K_M | 8.192 | 4.170 | 1.024 | 256 | 5.450 | 6.474 | 5.841 | 1.024 |
| M07 | Llama-3.1-8B Q4_K_M | 8.192 | 4.693 | 1.024 | 256 | 5.973 | 6.997 | 6.305 | 1.024 |
| M08 | Qwen2.5-14B Q3_K_M | 2.048 | 6.999 | 384 | 256 | 7.639 | 8.663 | 8.156 | 384 |
| M09 | Llama-3.2-3B Q4_K_M | 65.536 | 1.926 | 7.168 | 256 | 9.350 | 10.374 | 9.588 | 7.168 |
| M10 | Mistral-7B-v0.3 Q4_K_M | 32.768 | 4.170 | 4.096 | 256 | 8.522 | 9.546 | 8.913 | 4.096 |
| M11 | Llama-3.1-8B Q4_K_M | 32.768 | 4.693 | 4.096 | 256 | 9.045 | 10.069 | 9.377 | 4.096 |
| M12 | Qwen2.5-14B Q3_K_M | 16.384 | 6.999 | 3.072 | 256 | 10.327 | 11.351 | 10.844 | 3.072 |
| M13 | Llama-3.1-8B Q4_K_M | 65.536 | 4.693 | 8.192 | 256 | 13.141 | 14.165 | 13.473 | 8.192 |

Amb uns 6,4 GiB lliures a WSL i entre 7 i 10 a Windows, s'espera que Jaull aprovi de M01 a M07 a WSL i fins a M08 o M10 a Windows, i
que rebutgi la resta. S'escriu aquí i no es dona per sabut: el veredicte es calcula amb la RAM lliure mesurada a cada cas.

## Regles de veredicte (fixades abans de mesurar)

- **Jaull diu «cap»** si el seu total és com a molt la RAM lliure mesurada just abans d'engegar el servidor.
- **El cas funciona** si carrega, genera 128 tokens, la RAM lliure mínima és d'almenys 1.024 MiB i el fitxer de paginació (o la
  swap a WSL) no creix més de 512 MiB.
- **Un cas parat** pel nostre límit de seguretat (400 MiB lliures, o 3.000 MiB de paginació o de swap) compta com a marge no
  assolit, en els dos sentits: una aprovació que es para és un fals positiu.
- **M04 (Phi-3.5):** Jaull no en calcula el KV (arquitectura marcada com a personalitzada). Es compta a part, com a «no prediu», i no
  entra a la matriu de confusió.
- **Línia base:** «mida del GGUF × 1,2 és com a molt la RAM lliure».
- **Error de memòria** = el que llama.cpp reserva (pesos, KV i còmput) menys la predicció física. Per a llmfit, la seva xifra
  `cpu_only` menys el mateix. llmfit no té veredicte en aquesta campanya: no se li pot passar la RAM lliure de cada cas.
- Windows i WSL es presenten **per separat**.

## Hipòtesis

| # | Hipòtesi | Es considera complerta si... |
|---|---|---|
| H1 | Sense mmap, Jaull no aprova res que no funcioni | Cap aprovació de Jaull té el marge no assolit, a Windows ni a WSL. **Si n'hi ha una, D131 queda en dubte i s'investiga abans de res.** |
| H2 | L'estimació física de Jaull s'acosta més a llama.cpp que la de llmfit | L'error absolut mitjà de Jaull és menor que el de llmfit en els casos on tots dos prediuen. |
| H3 | Jaull continua sent prudent | L'error físic de Jaull (observat − predit) és negatiu o com a molt +100 MiB en tots els casos, llevat de M02. |
| H4 | Windows i WSL reserven el mateix | Pesos, KV i còmput iguals a ±1 MiB als casos que carreguen als dos entorns. |
| H5 | gemma-2 (finestra lliscant) té el KV sobreestimat per tots dos | El KV observat de M02 és menor que 832 MiB. Obert: no es preveu cap xifra. |
| H6 | La regla simple té més errors que Jaull | Més falsos positius o més falsos negatius que Jaull, a cada entorn. Obert. |

## Què no es farà

- No es modificarà l'estimador ni cap constant durant ni després de la campanya.
- No s'afegiran ni es trauran casos un cop començada. Si un cas falla per un error de l'script, es repeteix i es diu.
- Els resultats es presentaran tal com surtin, també si H1 o H2 fallen.

## Limitacions conegudes abans de començar

- Una màquina i una execució per cas: sense variància.
- A WSL els models es llegeixen des de `/mnt/c`: el temps de càrrega no es compara.
- La RAM lliure de Windows i la de WSL no es mesuren de la mateixa manera (`AvailableMBytes` contra `MemAvailable`).
- No es mesura amb mmap: D131 només val per a la càrrega sense mmap, que és la que fa servir `jaull serve`.
