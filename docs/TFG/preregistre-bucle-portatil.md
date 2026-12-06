# Preregistre: el bucle de recomanació al portàtil sense GPU

Escrit el 2026-12-06, **abans de fer cap mesura d'aquesta prova**. És l'execució 5.1 de
[validacio-recomanador.md](validacio-recomanador.md), la que la memòria deixa pendent a l'apartat 11.11.

## Què es vol comprovar

Jaull pot fer servir les mesures de velocitat que l'usuari desa amb `jaull benchmark` per reordenar els plans, però a les
27 cerques normals de la matriu no en va moure cap, perquè no hi havia mesures. Aquí es fa servir tal com el faria servir
un usuari: es cerca, es mesuren els primers i es torna a cercar. Es vol saber si l'ordre canvia, i si canvia pel motiu que
diu la política (cohort, estrat i rangs) i no per cap altre.

## La màquina

La màquina C de la comparació de recomanacions: el portàtil amb Ryzen 5 5500U, 15,7 GiB de RAM i sense GPU dedicada,
Windows 11 natiu, llama.cpp b11889 CPU. Amb la resta de programes tancats.

## Procediment

`scripts/tfg/bucle.ps1` fa els passos 1 a 4 i deixa tot a `validation/bucle-<data>/C/`.

1. **Llistes d'abans.** `jaull recommend --use-case general_chat --priority speed|balanced --language English
   --commercial-use no --json`, una per prioritat (Fastest i Balanced). Se'n desa el hash abans de mesurar.
2. **Mesures.** Els tres primers de cada llista (sense repetir els que surtin a totes dues) es mesuren amb
   `jaull benchmark <repo> -q <quantització> --download` **tres vegades** cadascun, que és el mínim que demana la política
   per ordenar amb velocitat.
3. **Llistes de després.** Les mateixes dues ordres del pas 1.
4. **Comparació.** `scripts/tfg/compara_bucle.py` posa al costat els cinc primers d'abans i de després i, per a cada pla,
   la mesura que ha fet servir la política (valor, mínim, màxim, cohort) i la posició abans i després de la política
   mesurada.

## Hipòtesis

- **H1, prudència.** Cap pla canvia de lloc respecte a un altre si són de cohorts o estrats diferents, o si els seus rangs
  de velocitat se solapen. Falla si hi ha algun moviment que l'informe no expliqui així.
- **H2, efecte.** A Fastest, si dos plans mesurats són de la mateixa cohort i estrat i els seus rangs no se solapen, el
  més ràpid passa davant. Falla si n'hi ha algun parell així que no es mogui.
- **Expectativa, no hipòtesi.** A la comparació de recomanacions els tres primers per a xat eren densos de 8 a 9B en Q4,
  de 5,5 a 7,6 tok/s. Si tornen a sortir, és probable que els rangs se solapin i que a Balanced no es mogui res. Això
  també és un resultat i es presentarà així.

## Què es farà amb el resultat

Es presenta tal com surti, també si no es mou res. Si es mou alguna cosa, a la memòria hi anirà què s'ha mogut, per què
segons l'informe, i si el resultat és més adequat per a la necessitat (xat interactiu). No es canviarà la política amb
aquest resultat.

## Límits

Una màquina, una necessitat i tres repeticions per pla. La velocitat es mesura amb el context gairebé buit
(`llama_bench_v2`). La cerca és en directe al Hub, així que la llista d'abans pot no coincidir amb la de la comparació de
desembre.
