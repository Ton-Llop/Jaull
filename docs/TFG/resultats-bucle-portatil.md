# Resultats: el bucle de recomanació al portàtil sense GPU

Execució del [preregistre](preregistre-bucle-portatil.md), feta el 7 de desembre de 2026 a la màquina C (Ryzen 5 5500U,
15,4 GiB de RAM, sense GPU dedicada, Windows 11, llama.cpp b11889 CPU), amb xat i les prioritats Fastest i Balanced.
Dades a `validation/bucle-20261207/C/`: les llistes d'abans (`abans-*`), les de després (`despres-*` i `despres2-*`), els
registres dels benchmarks i les comparacions (`comparacio*.md`).

## En resum

- **H1 es compleix.** Cap pla es mou per velocitat sense que l'informe ho expliqui. L'únic canvi d'ordre és a Fastest:
  el Qwen2.5-3B Q2_K passa del tercer al segon lloc perquè el benchmark en va mesurar la memòria (1,39 GiB, abans
  n'estimava 2,67) i ara ocupa menys que el Qwen2.5-0.5B, que continua estimat (2,27 GiB). El bucle va funcionar, però a
  través de la memòria mesurada i no de la velocitat.
- **H2 es compleix sense moure res.** El Qwen2.5-1.5B (de 32,8 a 43,4 tok/s) i el Qwen2.5-3B (de 20,5 a 24,4) són de la
  mateixa cohort i els seus rangs no se solapen, i el més ràpid ja anava primer.
- **A Balanced no canvia res, i per un motiu que val la pena dir.** Les llistes d'abans es van fer amb 6,3 GiB de RAM lliure
  i Jaull hi va triar els 9B en Q4_K_M, que són els que es van mesurar. Les de després es van fer amb 8,6 i 9,1 GiB lliures,
  i Jaull hi va triar els mateixos models en Q5_K_M. Com que una mesura només s'aplica al fitxer exacte, no hi comptava.
- Els 9B van a uns 5 o 6 tok/s; els models que Fastest posa primer, de 20 a 43.

## Desviacions

- **La primera crida de cada `jaull benchmark` va fallar.** La descàrrega escrivia una barra de progrés amb caràcters que
  una consola de Windows redirigida a un fitxer (cp1252) no pot codificar, i Jaull s'aturava. Cada model es va quedar amb
  dues crides, i la política en demana tres per ordenar. Es va corregir a Jaull (`presentation/console.py`, amb una prova)
  i, el mateix dia, `scripts/tfg/bucle-complement.ps1` va afegir la tercera crida (els fitxers ja hi eren) i va repetir
  les llistes (`despres2-*`).
- **La tercera crida va donar menys velocitat** que les dues primeres (per exemple, 32,8 tok/s contra 43,3 del 1.5B),
  segurament perquè el portàtil anava més calent o tenia més càrrega. Els rangs són més amples, però no se solapen.
- **El Qwen2.5-0.5B de Fastest no es pot mesurar**: és un repositori de Transformers i `jaull benchmark` només accepta GGUF.
- `comparacio.md` es va tornar a generar en UTF-8, perquè PowerShell n'havia trencat els accents.

## Què no diu

Una màquina, una necessitat i tres crides per pla. Que no es mogui res a Balanced no vol dir que la política no funcioni,
sinó que, en aquestes condicions, les mesures no s'hi van poder aplicar. La recomanació útil per xatejar en aquest
portàtil seria un model que generi prou de pressa, i Balanced no ho té en compte sense mesures del pla que recomana.
