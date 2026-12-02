# Revisió formal: tests, versió de llama.cpp i seguretat

Document de treball per al punt 6 de la revisió del tutor, amb les comprovacions que es poden fer des del repositori. Fet el
2026-12-02. La resta del punt 6 (treure les marques PENDENT, acabar apartats, comprovar objectius contra conclusions) és
feina sobre el document de la memòria.

## 1. Proves automatitzades per versió

Recompte de les proves que recull `pytest --collect-only` a cada etiqueta, extretes amb `git archive` (sense tocar el repositori),
i els `#[test]` de Rust de l'aplicació d'escriptori.

| Versió | Commit | Data | Fitxers de proves | Proves de Python | Proves de Rust |
|---|---|---|---:|---:|---:|
| v0.1.0 | `2dd0eca` | 2026-10-11 | 139 | 2.726 | 0 |
| v0.2.0 | `7f162cb` | 2026-11-30 | 207 | 3.763 | 7 |
| v0.2.1 | `0ab076f` | 2026-11-30 | 208 | 3.770 | 10 |
| v0.2.2 | `17755bc` | 2026-12-02 | 212 | 3.801 | 17 |
| v0.2.3 | `83b0a51` + canvi de versió | 2026-12-02 | 213 | 3.810 | 17 |

- **Proposta per a la memòria:** citar «3.810 proves de Python i 17 de Rust a la v0.2.3». És la primera versió amb la regla de CPU
  validada (D131) i les opcions `--vram-gib`, `--ram-gib` i `--brief`. Si la memòria s'entrega amb una versió posterior,
  actualitzar-la amb aquesta mateixa ordre.
- **El tag v0.2.2 està mal posat:** apunta a `17755bc`, anterior al commit que va pujar la versió (`94cfb3e`), i allà
  `pyproject.toml` encara diu 0.2.1. La release v0.2.2 es va compilar dient-se 0.2.1. No es reescriu (ja és publicat); la v0.2.3
  és la que s'ha de citar.
- Una prova «recollida» no vol dir que s'executi a tots els sistemes: algunes se salten fora de Linux o de Windows. Al `master` d'aquest dia
  totes passen a Windows, amb una de saltada; el resultat de la integració contínua s'ha de mirar a GitHub per a cada versió.
- Les xifres de suite del mini-benchmark agèntic (2.972 a 3.272) són de commits antics de Jaull, que és el codi on treballava
  l'agent. No s'han de confondre amb les d'aquesta taula.

## 2. Versió de llama.cpp

Jaull fixa el build **b11889** (`LLAMA_CPP_PINNED_BUILD`, `src/jaull/runtime/policies.py`), que correspon al commit
`d854d98bae598388ecea1ed84396587e5edc326d` de `ggml-org/llama.cpp` (comprovat amb `git ls-remote` el 2026-12-02).

| Build | Commit | On es va fer servir |
|---|---|---|
| **b11889** | `d854d98bae59` | Totes les campanyes de la memòria: B60 (E1 a E4, E8, E9, E10, E11), CPU 1, 2 i 3, offload a la RTX 2060 (E7). És el que instal·la Jaull. |
| b10357 | `689e227db485` | Campanyes inicials a la RTX 2060 dins de WSL2 (B001) i l'IFEval auditat del pilot de qualitat. El codi de qualitat de Jaull només accepta aquests registres si porten aquest build (`recommendation/quality.py`). |
| b11258 | `ba0ba54d93b2` | Campanya de la RTX 4060. |
| b10427 | `65091386227` | Una sola referència, a `docs/vulkan-windows-wsl2.md`. |

**Per a la bibliografia:** citar llama.cpp amb el build b11889 i el commit `d854d98bae59`. Si la bibliografia diu un altre commit,
s'ha de canviar, o explicar que la majoria de mesures són d'aquest. Les mesures amb b10357 i b11258 són anteriors i no
s'haurien de presentar com a mesures del mateix runtime.

## 3. Seguretat del servidor compartit

Revisió del codi de `jaull serve` i una prova amb llama-server b11889. **COMPROVAT** vol dir llegit al codi o provat.

| Aspecte | Què fa Jaull | Estat |
|---|---|---|
| Accés a la xarxa | Per defecte escolta a `127.0.0.1`. Només amb `--lan` escolta a `0.0.0.0`. | COMPROVAT (codi) |
| Clau d'API | Sempre n'hi ha una: 32 bytes aleatoris (`secrets.token_urlsafe`), 256 bits. | COMPROVAT (codi) |
| La clau no es filtra | Es passa a llama.cpp amb `--api-key-file`: no surt a la línia d'ordres, a la llista de processos ni a l'script d'arrencada. | COMPROVAT (codi) |
| Què es pot fer sense la clau | Només `/health`. Models, `/props`, `/slots`, xat, completions i tokenització tornen 401. | COMPROVAT (prova a b11889, 2026-12-02) |
| HTTPS | Per defecte quan es comparteix (`--lan`). Jaull fa un certificat propi si no se'n dona cap; sense HTTPS ho avisa abans i després d'arrencar. | COMPROVAT (codi) |
| Certificat propi | Xifra el trànsit, però cada client se n'ha de refiar a mà. Jaull dona l'ordre per a opencode, també dins de WSL (`NODE_EXTRA_CA_CERTS=/mnt/c/...`). | COMPROVAT (codi) |
| Tallafocs | Jaull no el toca: mostra l'ordre perquè l'administrador l'executi, limitada a la xarxa local (`LocalSubnet`, perfils Domini i Privat). | COMPROVAT (codi) |
| Interfície web de llama.cpp | Desactivada per defecte (`--web-ui` per activar-la). | COMPROVAT (codi) |
| `/slots` | Només en builds on s'ha comprovat que dona números i no text de les converses (b11889). | COMPROVAT (codi) |
| Fitxers amb la clau (Linux) | Clau, configuració d'opencode i clau privada del certificat, creats amb permís `0600`. | COMPROVAT (codi) |
| Fitxers amb la clau (Windows) | El `0600` no s'aplica a Windows: el fitxer hereta els permisos de la carpeta de l'usuari. En aquest PC, un grup creat per una altra eina (`CodexSandboxUsers`) el pot llegir. | **Troballa** |
| Diverses persones | Totes comparteixen una sola clau; les places (`slots`) no són comptes, i la memòria cau de prompts pot fer notar que algú altre ha enviat el mateix inici. Jaull ho diu a l'usuari. | Limitació coneguda, documentada a la interfície |

**El cas real de Biosfer** (`valoracio-usuari.md`): l'usuari va treure l'HTTPS perquè opencode, dins de WSL, no es refiava del
certificat. Jaull ara dona l'ordre exacta per a WSL, de manera que es pot tornar a activar. Recomanació per a la memòria: dir que
l'ús real va funcionar sense HTTPS, que és una configuració que Jaull desaconsella, i que la causa s'ha corregit.

**Propostes, sense aplicar:**
1. A Windows, posar al fitxer de la clau uns permisos explícits només per al propietari (per exemple amb `icacls`), en lloc de
   dependre dels de la carpeta. És un canvi petit i amb una prova; no s'ha fet perquè el tutor ha demanat deixar de construir.
2. Una secció «Seguretat» curta a `docs/serve.md` amb aquesta taula. El manual d'usuari de la memòria la pot reaprofitar.

**No s'ha revisat:** la seguretat interna de llama.cpp (és un programa de tercers) ni el comportament davant d'un atacant a la
mateixa xarxa més enllà de la clau i l'HTTPS.
