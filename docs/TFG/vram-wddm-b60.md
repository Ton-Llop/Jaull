# VRAM per procés amb WDDM a la B60

Pregunta: es pot mesurar la VRAM que ocupa `llama-server` en una GPU que no és NVIDIA, amb una mesura que no
depengui del que llama.cpp diu de si mateix? I quadra amb el que estima Jaull?

Fins ara Jaull només mesurava la VRAM per procés amb NVML, que només funciona amb NVIDIA. A la B60 (Intel Arc,
Vulkan) la validació comparava l'estimació amb l'informe de búfers del mateix llama.cpp. Windows manté uns comptadors
de rendiment per procés (WDDM, `GPU Process Memory`), els mateixos que fa servir el Gestor de tasques, que funcionen
amb qualsevol fabricant i qualsevol API (CUDA, Vulkan, DirectX).

Estats: **VALIDATED**, **UNVERIFIED**, **PENDENT**.

## Muntatge (2026-12-01)

- PC de Biosfer amb la Intel Arc Pro B60 (`Vulkan1`; `Vulkan0` és la iGPU AMD), Windows natiu, uns 5 GiB de RAM
  lliure (l'ordinador l'estava fent servir més gent).
- `llama-server.exe` b11889, Vulkan, Qwen3.6-35B-A3B **UD-IQ4_XS**, `-dev Vulkan1 -ngl 999 -lm dio`.
- Tres arrencades, sense càrrega:
  - `-c 8192` i `-c 32768` sense `-np` (llama.cpp crea 4 slots amb KV unificat);
  - `-c 8192 -np 1 -v`, per tenir el desglossament de búfers i comparar-lo amb Jaull, que estima una conversa.
- Un cop el servidor escolta: els comptadors `\GPU Process Memory(pid_<pid>_*)\Dedicated Usage` i `Shared Usage`
  (una fila per adaptador, identificat pel seu LUID) i les línies `buffer size` del registre.
- Estimació de Jaull: `jaull estimate unsloth/Qwen3.6-35B-A3B-GGUF -q IQ4_XS --context 8192` (i 32768). Es va
  llançar des de WSL, que no veu la B60, i per això el veredicte diu «Insufficient»; les xifres que es comparen (pesos,
  KV, estat recurrent) no depenen del dispositiu.
- Script: `scripts/b60/b60-wddm.sh`.

## Resultats

### WDDM contra llama.cpp (`-c 8192 -np 1 -v`)

| Búfer a la B60 (`Vulkan1`) | MiB |
|---|---:|
| Pesos (`model buffer`) | 16.383,34 |
| Memòria cau KV (`KV buffer`) | 160,00 |
| Estat recurrent (`RS buffer`, 30 capes lineals) | 62,81 |
| Càlcul (`compute buffer`) | 84,02 |
| **Suma que informa llama.cpp** | **16.690,17** |
| **WDDM, memòria dedicada del procés a la B60** | **16.774** |

**VALIDATED: WDDM i llama.cpp coincideixen a 84 MiB (0,5 %).** La diferència és el que hi afegeixen el controlador i
el context de Vulkan, que llama.cpp no compta. WDDM és, doncs, una mesura fiable i una mica més completa de la VRAM
del procés.

### Jaull contra llama.cpp

| | Jaull estima | llama.cpp reserva |
|---|---:|---:|
| KV + estat recurrent, 8192 tokens, 1 conversa | 222,8 MiB | 160,00 + 62,81 = 222,81 MiB |
| Pesos (mida exacta del fitxer) | 16,5 GiB | 16.383,34 a la GPU + 515,31 a la CPU = 16.898,65 MiB |

**VALIDATED: la memòria cau KV i l'estat recurrent coincideixen al MiB, i els pesos coincideixen amb la mida del
fitxer.** La part que queda a la CPU (`Vulkan_Host`, 515 MiB) són els embeddings.

### Creixement amb el context (4 slots, sense `-np`)

| | 8192 | 32768 | Diferència |
|---|---:|---:|---:|
| WDDM, dedicada a la B60 | 16.963 MiB | 17.468 MiB | **+505 MiB** |
| Jaull, memòria cau KV | 222,8 MiB | 702,8 MiB | **+480 MiB** |

**VALIDATED: el creixement mesurat difereix un 5 % del previst.** Els 25 MiB que falten són compatibles amb que el
búfer de càlcul també creixi amb el context; **UNVERIFIED**, perquè aquestes dues arrencades no tenien `-v`.

## Dues coses que surten de la prova

- **Slots.** Sense `-np`, llama.cpp crea 4 slots. Amb 4 es van mesurar 16.963 MiB i amb 1, 16.774 MiB: la diferència
  (189 MiB) són tres estats recurrents de més (3 × 62,81 = 188,4 MiB). Quan Jaull arrenca el servidor passa
  `--parallel` explícitament; en comparacions fetes a mà cal fixar `-np`.
- **L'altre adaptador.** El procés també apareix a l'adaptador de la iGPU, amb uns 546 MiB de memòria compartida. Són
  els búfers `Vulkan_Host` de llama.cpp (515,31 de pesos + 24,02 de càlcul + 0,95 de sortida = 540 MiB): memòria del
  sistema que la GPU mapeja, no VRAM de la B60. Per això la VRAM d'un procés s'ha de llegir per adaptador (el que té
  la memòria dedicada), no sumant-los.

## Abast

Una mesura d'un sol model (Qwen3.6-35B-A3B UD-IQ4_XS), en una sola màquina, amb llama.cpp b11889 i sense càrrega.
WDDM només existeix a Windows: a Linux caldria DRM fdinfo (depèn del controlador) i a WSL2 els processos de Linux
apareixen junts com un de sol de Windows, de manera que no es poden atribuir a un procés concret. Els comptadors donen
l'ús en el moment de llegir-los, no el pic. **PENDENT**: repetir-ho amb càrrega, per veure el pic dels búfers de
càlcul.
