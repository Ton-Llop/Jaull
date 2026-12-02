# Aplicació a Biosfer: avaluació estructurada

Document de treball per al capítol de Biosfer (punt 2 de la revisió del tutor). Respon, per ordre, a les set preguntes
del tutor. Les xifres surten dels documents citats; no hi ha cap mesura nova. On l'evidència no basta, es diu.

**No es publica:** les proves sobre el codi de Biosfer (`agentic-pruebas-biosfer.md`) descriuen el seu programari per
dins. Aquí només se'n citen els resultats.

## 1. Escenaris

La pregunta de l'empresa era quin maquinari i quins models fer servir per tenir IA local. Es van proposar quatre
famílies de càrrega (`experimental-protocol-biosfer.md`): assistent general, documents llargs, programació i
extracció per lots. **Biosfer només n'ha confirmat una, la programació.** Les altres no s'han confirmat ni descartat.

| # | Escenari | Origen | Avaluat? |
|---|---|---|---|
| S1 | Agent de programació sobre el codi de l'empresa (Lipopótamo), una persona | Confirmat per Biosfer, en ús real des del 2026-11-18 | Sí |
| S2 | Servidor compartit per a diverses persones de l'equip (xat i agent) | Proposat; la B60 és d'un PC compartit | Amb càrrega sintètica |
| S3 | Documents llargs i extracció per lots | Proposat, no confirmat | **No** |

S3 no té cap mesura de qualitat ni de rendiment amb documents de l'empresa. **No hi ha prou evidència per recomanar res
per a S3**, i la memòria ho ha de dir així en lloc d'estendre-hi les conclusions de S1.

## 2. Requisits

| Requisit | S1 | S2 |
|---|---|---|
| Privacitat | El codi i les dades no surten del PC | Igual, i les peticions viatgen per la LAN |
| Maquinari | El PC de Biosfer: Intel Arc Pro B60 de 24 GiB, Ryzen 7 5700G, 27,9 GB de RAM, Windows amb WSL2 | Igual |
| Context | Llarg: OpenCode gasta uns 8.700 tokens abans de la primera pregunta i els fitxers del projecte són grans | Unes 32K per persona |
| Concurrència | 1 | Fins a 8 |
| Velocitat | Prou per a un agent (desenes de tok/s) | Més ràpid que llegir (uns 10 tok/s per persona) |
| Qualitat | Ha de saber fer servir eines i editar fitxers | Seguir instruccions |
| Llicència | Ús comercial | Ús comercial |
| Estabilitat | El PC el fan servir més persones: no pot quedar sense RAM ni penjar-se | Igual |

## 3. Què recomana Jaull i per què

Cerca de Jaull amb el perfil de la B60, programació i Balanced (D124, D126, D127):

| # | Model | Per què hi és |
|---|---|---|
| 1 | Qwen3.6-35B-A3B (variant `huihui`) | Plaça d'abast (D126): un model de 35B que només hi cap en quantitzacions de 3 i 4 bits. Predicció «comfortable» |
| 2 | Qwen3-Coder-30B-A3B | Especialitzat en codi; MoE amb 3B actius |
| 3 | Qwen3.8-27B | Dens i híbrid, de capacitat alta |
| 4 | Qwen2.5-Coder-14B | Codi, hi cap amb molt de marge |
| 5 | Ornith-1.5-9B | Petit i ràpid |

Sense la plaça d'abast el primer era el Qwen2.5-32B. Dues coses que el rànquing no podia saber sense mesurar:

- **La velocitat.** Jaull no la prediu.
- **Si el model sap fer d'agent.** Jaull no ho avalua.

Per això els passos següents són mesures.

## 4. Candidats executats

Tots a la B60, Windows natiu, llama.cpp b11889 amb Vulkan. Fonts: E2, E3, E4, E9, E10 i E11 de `sintesi-experiments.md`,
i `b60-taula-comparativa.md`.

| Model | Fitxer | Context màxim que hi cap (regla de llama.cpp) | Generació (`llama-bench`) | IFEval (prompt estricte) | Com a agent |
|---|---|---|---:|---:|---|
| Qwen3-Coder-30B-A3B | Q4_K_M | ~52.600 | 99,2 tok/s | 0,789 | **No serveix:** a la prova 1 no va escriure cap fitxer; a la 2, més de 55 minuts per al primer pas |
| Qwen2.5-32B | Q4_K_M | ~15.450 | 18,1 tok/s | 0,797 | No provat |
| Qwen3.8-27B | UD-Q4_K_M | ~120.000 | 15,6 tok/s | 0,821 (sense raonament) | No provat |
| Qwen3.6-35B-A3B | UD-IQ4_XS | 262.144 (en queden 1.715 MiB lliures) | 69,9 tok/s | 0,824 | **Sí, amb revisió:** funcionalitat nova que compila i funciona; 6 de 6 tasques pels tests, 3 de 6 amb el criteri complet |

Dues mesures més, només del Qwen3.6:

- **Memòria.** KV i estat recurrent predits i mesurats iguals a 32K, 128K i 256K. A 128K, llama.cpp projecta 19.210 MiB
  de 23.613 lliures.
- **Concurrència.** 1 persona: uns 61 tok/s. 8 alhora amb una bossa compartida: uns 19 a 20 tok/s cadascuna i uns 120
  agregats. El servidor arrencat per Jaull dona el mateix que el fet a mà.

## 5. Recomanació

**S1, agent de programació:**

- Qwen3.6-35B-A3B `UD-IQ4_XS`, a Windows natiu (no a WSL2) amb llama.cpp b11889 i Vulkan, 128K de context i una persona.
  Servidor engegat amb Jaull, que hi posa `-lm dio` i el son de 45 s.
- **Per què aquest:**
  - És l'únic dels quatre que ha funcionat com a agent.
  - Empata en qualitat amb el millor (0,824 contra 0,821) i va unes 4 vegades més ràpid que el 27B.
  - A 128K hi cap amb uns 4 GiB lliures.
- **Per què a Windows:** a WSL2 la mateixa targeta va entre 4,6 i 18 vegades més lenta, i el 27B hi cau (E1).
- **Per què no 256K:** hi cap, però en quedarien 1,7 GiB lliures en un PC compartit, i no s'ha provat l'agent amb aquest
  context.
- **Com s'ha de fer servir:** canvis acotats i revisió humana del codi. Els tests no basten per jutjar-lo (E11). No
  serveix per delegar feina sense supervisió.

**S2, servidor compartit:**

- El mateix model, amb 8 places i una bossa de context compartida (`--users 8 --context 131072 --shared-context` a
  Jaull).
- **Per què:** 8 persones alhora llegeixen a uns 20 tok/s, i una sola pot arribar a 128K.
- **Riscos mesurats:** si la suma de converses omple la bossa, llama.cpp talla **totes** les respostes en curs (E4). Una
  configuració amb 8 places fixes de 32K va penjar el PC.
- **Evidència que falta:** és una càrrega sintètica. No s'ha provat amb diverses persones reals, i per tant la
  recomanació per a S2 és una proposta, no una conclusió.

**S3:** sense recomanació (apartat 1).

**Maquinari:** la resposta val només per a la B60 que l'empresa ja té. No s'ha avaluat cap compra ni cap altra GPU, i no
es pot dir quin maquinari caldria per a un altre equip.

## 6. Valoració amb l'empresa

Font: `valoracio-usuari.md`.

- Una persona de Biosfer fa servir el servidor des del 2026-11-18 amb OpenCode dins del seu WSL2, amb la configuració
  de S1.
- Segons l'usuari, en cinc dies no hi va haver cap incidència. **No s'ha mesurat**: és el que va explicar.
- L'autor va haver d'ajudar en un pas: fer que OpenCode es refiés del certificat HTTPS. **Es va treure HTTPS** per
  avançar.

Això no és una avaluació estructurada, i el tutor ho diu explícitament. El que es pot fer abans d'entregar, sense
construir res:

1. **Una entrevista curta amb preguntes fixes i per escrit** (15 minuts). Per exemple: quines tasques hi ha fet; quantes
   han funcionat a la primera, quantes amb correccions i quantes ha abandonat; quant temps creu que li ha estalviat o
   costat; què el va fer dubtar del resultat; si el continuaria fent servir. Les respostes van tal qual a la memòria, com
   a valoració d'un usuari, no com a mesura.
2. **Tornar a posar HTTPS.** El pas que va fallar ara està resolt a Jaull: quan el servidor és a Windows i es comparteix
   amb HTTPS, Jaull dona la comanda exacta per a OpenCode dins de WSL (`NODE_EXTRA_CA_CERTS=/mnt/c/...`). Seria la
   comprovació que la correcció funciona amb un usuari real.
3. **Mirar la regla del tallafocs del port** en aquest PC (pendent a `valoracio-usuari.md`).

Sense el punt 1, la memòria ha de dir que la valoració de l'empresa és d'un sol usuari, relatada i no mesurada, i que
l'objectiu d'aplicar Jaull a Biosfer queda **parcialment assolit**.

## 7. Seguretat del servidor compartit

Punt del tutor a la revisió formal. Estat actual del cas real:

- El servidor escolta a tota la LAN. No és per compartir-lo, sinó perquè WSL2 no arriba al `127.0.0.1` de Windows.
- La clau d'API és obligatòria, però **sense HTTPS viatja en clar** a qualsevol client que hi arribi per la LAN. Ara
  mateix només hi ha un usuari i el seu trànsit va de WSL a Windows dins del mateix PC, però el port és obert a la xarxa.
- Recomanació: tornar a HTTPS (punt 2 de l'apartat anterior). Un mode que limiti el port a la xarxa interna de WSL2 està
  dissenyat i no construït; per al TFG queda com a treball futur.

## 8. Conclusió que es pot defensar

- Per a l'escenari confirmat (S1), hi ha una recomanació concreta i justificada per mesures de memòria, velocitat,
  qualitat i ús com a agent, i està en ús real.
- La recomanació no ha sortit sola del rànquing de Jaull. Jaull va fer que el model entrés a la llista i va encertar la
  memòria; la tria final la va fer l'autor amb mesures que Jaull no recull automàticament.
- Per a S2 hi ha una proposta basada en càrrega sintètica. Per a S3 no hi ha evidència.
- La valoració de l'empresa és d'un usuari i cinc dies, sense mesures.
- **Valoració global: objectiu parcialment assolit.**
