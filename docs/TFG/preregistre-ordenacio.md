# Preregistre: ordenació sense desempat per mida i preselecció per especialitat

Data: 12 de desembre de 2026. Aquest document es puja al repositori abans d'implementar els canvis i abans de demanar cap
recomanació dels casos nous.

## D'on surt

A la comparació de recomanacions i a la comprovació posterior es van veure dos problemes, que no tenen la mateixa causa:

1. **Ordenació.** A Balanced, entre plans que empaten en tots els altres eixos, guanya el model amb més paràmetres
   (`model_size`). La mida ja entra a la capacitat estimada, de manera que es compta dues vegades. El cas del Yi-1.5-6B
   (17 de 50 en Q3_K_M i en Q4_K_M) davant del Qwen3.5-4B (43 de 50) ho mostra.
2. **Preselecció.** Jaull només inspecciona 12 dels ~100 candidats que troba. Les places que reserva per a cada mida
   les ocupa el candidat amb més puntuació prèvia, que depèn sobretot de les descàrregues. En les sis cerques de
   programació, aquestes places se les van quedar models generalistes (Qwen2.5-0.5B/1.5B/3B-Instruct), i el
   Qwen2.5-Coder-3B-Instruct-GGUF va quedar entre el 30è i el 34è, sense inspeccionar.

Una simulació sobre els informes guardats, treient `model_size`, canvia el primer en dos casos de GPU i els millora.
Són els mateixos casos que van fer veure el problema, de manera que **no compta com a validació**: només justifica
aquesta prova.

## Polítiques

- **P0:** Jaull actual (commit d'aquest preregistre).
- **P1:** P0 sense l'eix `model_size` a Balanced. Quality el conserva.
- **P3:** P1 i, a més, la preselecció per especialitat (P2): quan l'ús és programació, dins de cada grup de mida de la
  fase de cobertura, un candidat amb senyal de codi va abans que un que no en té, i després es manté l'ordre per
  puntuació. El senyal de codi és l'etiqueta `code` del Hub o la paraula `code`, `coder` o `coding` al nom del
  repositori. No hi ha cap llista de famílies ni de models.

P2 sol no es mesura. El seu efecte es veu a la llista d'inspecció (si hi entra algun model de codi), que no costa cap
mesura.

Les tres polítiques s'implementen darrere d'un interruptor experimental, desactivat per defecte, i el codi es puja
abans de demanar les llistes.

## Casos nous

Cap d'aquests casos s'ha fet servir abans. Necessitats i màquines:

| Necessitat | Ús | Avaluació |
|---|---|---|
| N1 | xat (`general_chat`) | IFEval, 50 preguntes |
| N2 | programació (`coding`) | HumanEval, 40 problemes |

| Màquina | GPU |
|---|---|
| A | RTX 2060, 6 GiB |
| B | RTX 4060, 8 GiB |

Variants, totes amb prioritat Balanced, en anglès i en mode interactiu:

| Variant | Diferència amb la campanya |
|---|---|
| V1 | Ús comercial obligatori (`--commercial-use yes`) |
| V2 | Petit equip (`--concurrency small`), sense ús comercial obligatori |

En total, 8 casos: 2 necessitats per 2 màquines per 2 variants. El portàtil queda fora perquè les proves de qualitat a
CPU no acaben a temps.

## Procediment

1. Per a cada cas, es demana la recomanació amb P0, P1 i P3 i es desen els informes. Les llistes es congelen amb la
   seva empremta SHA-256 abans de mesurar.
2. Es mesura la unió dels tres primers de les tres polítiques amb el protocol de la comprovació: llama.cpp b11889,
   4.096 tokens de context i un sol usuari. L'script de mesura passarà a llama.cpp el `--fit-target` del pla de Jaull.
   Una mesura ja feta a la mateixa màquina amb el mateix fitxer es reaprofita.
3. Si una GPU falla a mitja prova, la qualitat d'aquell fitxer es mesura a l'altra màquina (la puntuació no depèn de la
   GPU), però la prova de càrrega compta la de la màquina pròpia.

## Mesures

Per a cada cas i cada política, sobre el primer recomanat:

- **«Tan bo»:** l'interval de Wilson del 95 % se solapa amb el del millor mesurat del cas (el mateix criteri que la
  campanya).
- **Pèrdua:** punts d'encert per sota del millor mesurat.
- **Funciona:** carrega, genera i acaba la prova en 30 minuts.

## Criteris de decisió, fixats ara

- **P1 s'adopta (D136)** si compleix les tres condicions: (a) té almenys tants casos «tan bo» com P0; (b) la pèrdua
  mitjana és menor; (c) en cap cas el primer de P1 deixa de funcionar quan el de P0 funciona. Si P0 i P1 recomanen
  el mateix primer en els 8 casos, no es canvia res.
- **P2 s'adopta (D137)** si, en els 4 casos de programació, P3 té almenys tants casos «tan bo» com P1 i una pèrdua
  mitjana que no és més gran, i en els 4 casos de xat el primer de P3 és el mateix que el de P1.
- Si una política no compleix el seu criteri, no s'adopta, i la memòria ho explica com a resultat negatiu.

## Límits coneguts

Són 8 casos, a dues màquines que ja s'havien fet servir, i amb proves només en anglès. Amb 40 o 50 preguntes per cas,
els intervals fan entre ±12 i ±15 punts. Aquesta prova pot mostrar que un canvi no empitjora res i que millora
alguns casos concrets, però no que una política sigui millor en general.
