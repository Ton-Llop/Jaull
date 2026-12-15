# Preregistre: el bucle de recomanació a la B60

Escrit el 2026-12-15, **abans de fer cap mesura d'aquesta prova**. És la mateixa prova que
[preregistre-bucle-portatil.md](preregistre-bucle-portatil.md), ara al PC de Biosfer amb la Intel Arc Pro B60 i per a
programació, que és l'ús real de l'empresa. A la memòria, l'escenari de Biosfer de la taula d'escenaris del
recomanador diu que la tria final es va fer amb mesures preses fora de Jaull. Aquí es fa servir Jaull de punta a
punta: es cerca, es mesuren els primers amb `jaull benchmark` i es torna a cercar.

## Què es vol comprovar

Si les mesures de velocitat que desa Jaull canvien l'ordre de la recomanació a la B60, i si el canvi segueix la regla de
la política (mateixa cohort, mateix estrat i rangs que no se solapen) i no cap altra.

## La màquina

El PC de la B60: Intel Arc Pro B60 de 24 GB, Ryzen 7 5700G, uns 28 GB de RAM, Windows 11 natiu, llama.cpp amb Vulkan.
Jaull al commit de referència de la memòria (8372725, v0.2.4), en una còpia a part de la que fa servir l'empresa.

## Condicions perquè la prova no afecti la persona que fa servir el servidor

- Es fa en una franja acordada amb ella. El script no comença si hi ha cap `llama-server` o `llama-bench` en marxa, i
  s'atura si se n'engega un durant la prova. No atura mai cap procés.
- El script no comença amb menys de 8 GiB de RAM lliure.
- Jaull fa servir la seva còpia del repositori, esborrada en acabar. La carpeta de dades de Jaull de l'usuari queda com
  estava: el script en fa una còpia abans (sense els models), esborra al final tots els fitxers que hagi creat la
  prova, inclosos els models descarregats, i restaura la resta. Els registres de les mesures es guarden a la carpeta de
  resultats abans d'esborrar-los.

## Procediment

`scripts/tfg/bucle-b60.ps1` fa tots els passos i deixa els resultats a `%USERPROFILE%\jaull-bucle-resultats\bucle-<data>\B60\`,
que després es copien a `validation/`.

1. **Llistes d'abans.** `jaull recommend --use-case coding --priority speed|balanced --language English
   --commercial-use yes --json`, una per prioritat (Fastest i Balanced). Se'n desa el hash abans de mesurar.
2. **Mesures.** Els tres primers de cada llista (sense repetir els que surtin a totes dues) es mesuren amb
   `jaull benchmark <repo> -q <quantització> --download` **tres vegades** cadascun, el mínim que demana la política per
   ordenar amb velocitat.
3. **Llistes de després.** Les mateixes dues ordres del pas 1.
4. **Comparació.** `scripts/tfg/compara_bucle.py` posa al costat els cinc primers d'abans i de després i, per a cada
   pla, la mesura que ha fet servir la política (valor, mínim, màxim, cohort) i la posició abans i després.

## Hipòtesis

- **H1, prudència.** Cap pla canvia de lloc respecte a un altre si són de cohorts o estrats diferents, o si els seus
  rangs de velocitat se solapen. Falla si hi ha algun moviment que l'informe no expliqui així.
- **H2, efecte.** A Fastest, si dos plans mesurats són de la mateixa cohort i estrat i els seus rangs no se solapen, el
  més ràpid passa davant. Falla si n'hi ha algun parell així que no es mogui.
- **Expectativa, no hipòtesi.** Fora de Jaull, amb llama-bench, el Qwen3-Coder-30B-A3B va generar a uns 99 tok/s, el
  Qwen3.6-35B-A3B a uns 70 i els densos de 27B i 32B a 16-18. Si surten als primers llocs, és probable que els rangs
  dels MoE i dels densos no se solapin. Si a més són de la mateixa cohort i estrat, H2 els hauria de moure a Fastest.
  A Balanced s'espera menys moviment.

## Què es farà amb el resultat

Es presenta tal com surti, també si no es mou res o si la prova no es pot acabar. Si es mou alguna cosa, a la memòria
hi anirà què s'ha mogut, per què segons l'informe, i si el resultat és més adequat per a la necessitat (agent de
programació). No es canviarà la política amb aquest resultat.

## Límits

Una màquina, una necessitat, un idioma i tres repeticions per pla. La velocitat es mesura amb el context gairebé buit
(`llama_bench_v2`), i l'ús real de l'empresa fa servir contextos llargs. La qualitat no es mesura, perquè l'avaluació
de qualitat amb Vulkan no està validada. La cerca és en directe al Hub, de manera que la llista pot no coincidir amb la
de novembre.
