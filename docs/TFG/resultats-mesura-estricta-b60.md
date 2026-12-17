# Resultats: les velocitats de la B60 amb el protocol de Jaull

Mesura feta el 15 de desembre de 2026, d'11:33 a 12:15, al PC de la Intel Arc Pro B60 (Windows 11 natiu, llama.cpp
b11889 amb Vulkan, 10,5 GiB de RAM lliure en començar), amb Jaull al commit 8372725 i
`scripts/tfg/mesura-estricta-b60.ps1`. Dades a `validation/mesura-estricta-20261215/B60/`: el registre de llama-bench
(`benchmark.log`), l'historial de Jaull (`historial.txt`) i els registres de benchmark (`registres/benchmarks/`).

## Per què

Les velocitats de la B60 que cita la memòria es van mesurar al novembre amb llama-bench a mà, amb l'atenció ràpida al
valor per defecte i mides de prompt i repeticions que no eren les del protocol de Jaull. Aquí es mesuren els mateixos
cinc models amb `jaull benchmark`, és a dir, amb `llama_bench_v2` (`-fa off`, `-b 512 -ub 512`, cinc repeticions, tot
el model a la GPU), tres crides per model. Jaull ha comprovat que el build (d854d98) i `flash_attn: off` coincideixen
amb el protocol a totes les crides.

## Resultats

Generació (tg128), mediana de les tres crides, amb el rang entre parèntesis:

| Model i fitxer | Novembre (llama-bench a mà) | Desembre (llama_bench_v2) | Diferència |
|---|---:|---:|---:|
| Qwen3-Coder-30B-A3B Q4_K_M | 99,2 | 96,2 (96,2 a 96,4) | −3 % |
| Qwen3.6-35B-A3B UD-IQ4_XS | 69,9 | 69,9 (68,5 a 70,0) | 0 % |
| Ornith-1.5-9B Q8_0 | 36,2 | 36,6 (36,5 a 36,6) | +1 % |
| Qwen2.5-32B-Instruct Q4_K_M | 18,1 | 18,0 (18,0 a 18,1) | −1 % |
| Qwen3.8-27B UD-Q4_K_M | 15,6 | 14,9 (14,8 a 14,9) | −4 % |

Lectura del prompt (pp512), mediana: Coder 1.587, Qwen3.6 1.471, Ornith 1.982, 32B 607 i 27B 645 tok/s.

## En resum

- **Les xifres de novembre es mantenen.** Totes queden a menys d'un 5 % de la mesura amb el protocol de Jaull, i l'ordre
  entre els cinc models és el mateix: Coder, Qwen3.6, Ornith, 32B i 27B.
- **Les mesures són estables.** Les tres crides de cada model varien 0,2 tok/s o menys, excepte el Qwen3.6, que va de
  68,5 a 70,0 (un 2 %).
- La conclusió de la memòria sobre WSL2 no canvia: a Windows, l'Ornith va a 36,6 tok/s i el Coder a 96,2, i a WSL2 havien
  donat 4,1 i 2,5.

## Límits

- El fitxer del Qwen3.8-27B es va substituir al Hub després de novembre. El nom és el mateix, però no s'ha comprovat que
  el contingut ho sigui, i per tant aquesta fila compara dos fitxers que poden ser diferents.
- Una màquina, tres crides per model i el context gairebé buit, com totes les mesures de `llama_bench_v2`.
- Els tres models descarregats (Ornith, 27B i 32B) es van esborrar en acabar, i la carpeta de dades de Jaull va quedar
  igual que a l'inici (0 fitxers diferents). El servidor de l'empresa no estava en marxa.
