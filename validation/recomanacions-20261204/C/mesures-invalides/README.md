# Intents invàlids (4 de desembre, 13:15 i 14:06)

Primera sessió de mesura de la màquina C, feta amb el navegador i la sessió de Claude (WSL) oberts, cosa que el
preregistre no permet (secció 2: es tanquen els programes que no calen). Els dos candidats es van aturar per RAM abans de
carregar cap capa: el registre del servidor s'acaba a `loading model`, és a dir, la RAM disponible ja era a prop d'1 GiB
abans de començar. L'script encara no desava la RAM disponible abans de cada candidat, així que no se'n pot donar la xifra.

No es puntuen. Es tornen a mesurar en condicions, i des d'aquest moment l'script desa la RAM disponible abans de cada
candidat i s'atura sense puntuar si n'hi ha menys de la que van veure les eines en recomanar (7,3 GiB).
