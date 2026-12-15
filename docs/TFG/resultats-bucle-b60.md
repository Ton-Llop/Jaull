# Resultats: el bucle de recomanació a la B60

Execució del [preregistre](preregistre-bucle-b60.md), feta el 15 de desembre de 2026 de 10:25 a 10:56 al PC de la Intel
Arc Pro B60 (Windows 11 natiu, llama.cpp amb Vulkan, 11,2 GiB de RAM lliure en començar), amb Jaull al commit 8372725,
per a programació, ús comercial i les prioritats Fastest i Balanced. Dades a `validation/bucle-20261215/B60/`: les llistes
d'abans i de després, el registre dels benchmarks (`benchmark.log`), els registres de Jaull (`registres/`) i la
comparació (`comparacio.md`).

## En resum

- **H1 es compleix.** Cap pla es mou per velocitat sense que l'informe ho expliqui. L'únic canvi d'ordre és a Fastest:
  l'Ornith-1.5-9B passa del cinquè al quart lloc, per davant del Qwen3-VL-8B. No és per la velocitat sinó per la
  memòria. El benchmark va mesurar el seu Q5_K_M en 5,58 GiB, menys dels 6,52 que Jaull estimava per al Q4_K_M que
  recomanava abans i dels 6,21 estimats per al Qwen3-VL-8B. És el mateix mecanisme que al portàtil.
- **H2 es compleix sense moure res.** Els sis plans mesurats són de la mateixa cohort (`4f23e636`) i els seus rangs no se
  solapen. A Fastest, els tres primers ja estaven en l'ordre de la velocitat mesurada: Qwen2.5-Coder-7B Q2_K a
  80,7 tok/s, Qwen3-Coder-30B-A3B Q1_0 a 78,7 i Qwen3.5-9B IQ2_XXS a 59,9.
- **A Balanced no canvia res, com s'esperava.** La política mesurada de Balanced necessita la qualitat i la velocitat del
  mateix pla, i aquí només es va mesurar la velocitat. El primer continua sent el Qwen3.8-27B Q5_K_M (15,9 tok/s), davant
  de l'Ornith-1.5-9B (50,6) i el Qwen3.5-9B (49,4), tots dos en Q5_K_M.
- **Les mesures a la GPU són molt estables.** Les tres crides de cada pla van coincidir amb una diferència de 0,1 tok/s com
  a màxim, quan a la RTX 2060 i al portàtil la variació entre crides era del 4 al 14 %.

## Dues observacions que no eren hipòtesis

- **Fastest recomana quantitzacions molt agressives.** Els tres primers per a programació són Q2_K, Q1_0 i IQ2_XXS. La
  velocitat mesurada confirma que són els més ràpids, però la qualitat d'aquests fitxers no s'ha mesurat, i un Q1_0 d'un
  model de 30B difícilment serveix per programar. Fastest fa el que promet (prioritzar la velocitat); per a un ús real,
  Balanced dona plans en Q5_K_M.
- **La cerca en directe ja no inspecciona el model que fa servir Biosfer.** Un mes després de la cerca de novembre, el
  Hub ha canviat. La cerca va retenir només una variant MTP del Qwen3.6-35B-A3B, al lloc 16, i en va inspeccionar 12; la
  plaça d'abast per a models grans la van ocupar l'Ornith-1.5-35B-A3B i el gemma-4-26B-A4B. Cap dels dos no surt als
  cinc primers.

## Desviacions

- Cap respecte al procediment. La prova va trigar 31 minuts, menys del previst, perquè les descàrregues van ser ràpides.
- El servidor de l'empresa no estava en marxa. En acabar, el script va esborrar els 138 fitxers que havia creat (sis
  models inclosos) i la carpeta de dades de Jaull va quedar igual que a l'inici (0 fitxers diferents).

## Què no diu

Una màquina, una necessitat, un idioma i tres crides per pla, amb el context gairebé buit (`llama_bench_v2`). Que la
velocitat no mogui res vol dir que l'ordre de Jaull ja coincidia amb la velocitat mesurada, no que l'ordre sigui el
millor per programar: la qualitat no s'ha mesurat.
