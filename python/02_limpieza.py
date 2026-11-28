# =============================================================================
# 02_limpieza.py. Aprende de una muestra del corpus qué palabras son nombres
# propios y qué pares de palabras forman una expresión.
#
# Se corre desde la RAÍZ del proyecto prensa_institucional/, después de
# 01_corpus.py:
#   python ../prensa-estado-ia/python/02_limpieza.py
#
# LEE (solo lectura)
#   data/<fuente>.csv de todas las fuentes de data/post_corpus/fuentes.json.
#
# MUESTRA
#   Una de cada cinco notas de cada sitio, al azar con semilla fija, y no más
#   de 1.500 por sitio, para que los sitios grandes no dominen.
#
# NOMBRES PROPIOS
#   Se mira solo el cuerpo de la nota, porque muchos sitios escriben los
#   títulos con mayúscula en cada palabra. Una palabra es nombre propio si,
#   cuando no abre oración ni está escrita entera en mayúsculas, va con
#   mayúscula inicial en al menos 75% de sus apariciones (y aparece 30 veces o
#   más). Así caen personas, lugares e instituciones (Boric, Valparaíso,
#   Contraloría). Se exceptúan los términos del diccionario de IA y de la
#   agenda digital, que algunos sitios escriben con mayúscula.
#
# EXPRESIONES
#   Pares de palabras seguidas, sin vacías ni nombres propios, que aparecen 40
#   veces o más en la muestra y juntas al menos ocho veces más de lo que se
#   esperaría si fueran independientes (información mutua puntual de 3 o más,
#   en bits): inteligencia artificial, salud mental, medio ambiente.
#
# ESCRIBE
#   data/post_corpus/limpieza.json   nombres propios y expresiones.
# =============================================================================
import csv
import json
import math
import random
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limpieza import RAIZ, VACIAS, palabras, texto_limpio  # noqa: E402

SALIDA = RAIZ / "data" / "post_corpus"
csv.field_size_limit(2**31 - 1)
FRACCION, MAXIMO = 0.2, 1500
UMBRAL_PROPIO, MIN_PROPIO = 0.75, 30
MIN_PAR, MIN_PMI = 40, 3.0
NO_PROPIOS = {"inteligencia", "artificial", "digital", "transformación", "datos", "algoritmos", "ciberseguridad",
              "gobierno", "estado", "ministerio", "ministra", "ministro", "región", "regional", "nacional",
              "universidad", "salud", "educación", "programa", "ley", "plan", "política", "políticas"}


def procesar(arg):
    archivo, notas = arg
    random.seed(archivo)
    elegir = set(random.sample(range(notas), min(MAXIMO, max(1, round(FRACCION * notas)))))
    may, minus, uni, par = Counter(), Counter(), Counter(), Counter()
    with open(RAIZ / "data" / f"{archivo}.csv", encoding="utf-8", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            if i not in elegir:
                continue
            cuerpo = palabras(texto_limpio(row.get("contenido") or ""))
            for w, lw, ini in cuerpo:
                if len(lw) >= 3 and not ini and not w.isupper():
                    (may if w[0].isupper() else minus)[lw] += 1
            todo = palabras(texto_limpio(f"{row.get('titulo') or ''}\n{row.get('contenido') or ''}"))
            previa = None
            for _, lw, ini in todo:
                ok = len(lw) >= 3 and lw not in VACIAS
                if ok:
                    uni[lw] += 1
                    if previa and not ini:
                        par[(previa, lw)] += 1
                previa = lw if ok else None
    return may, minus, uni, Counter({k: v for k, v in par.items() if v >= 2})


def main():
    fuentes = json.loads((SALIDA / "fuentes.json").read_text(encoding="utf-8"))
    tareas = [(f["archivo"], f["notas"] + f["duplicadas"]) for f in fuentes]
    may, minus, uni, par = Counter(), Counter(), Counter(), Counter()
    with Pool(8) as p:
        for a, b, c, d in p.imap_unordered(procesar, tareas, chunksize=4):
            may.update(a); minus.update(b); uni.update(c); par.update(d)
    propios = sorted(w for w in may if may[w] + minus[w] >= MIN_PROPIO
                     and may[w] / (may[w] + minus[w]) >= UMBRAL_PROPIO and w not in NO_PROPIOS)
    ps = set(propios)
    total = sum(uni.values())
    expresiones = []
    for (a, b), c in par.items():
        if c < MIN_PAR or a == b or a in ps or b in ps:
            continue
        pmi = math.log2(c * total / (uni[a] * uni[b]))
        if pmi >= MIN_PMI:
            expresiones.append((c, a, b, round(pmi, 2)))
    expresiones.sort(reverse=True)
    (SALIDA / "limpieza.json").write_text(json.dumps(
        {"propios": propios, "expresiones": [[a, b, c, pmi] for c, a, b, pmi in expresiones]},
        ensure_ascii=False), encoding="utf-8")
    print(f"{len(propios):,} nombres propios, {len(expresiones):,} expresiones; palabras en la muestra: {total:,}")
    print("propios más frecuentes:", ", ".join(sorted(ps, key=lambda w: -(may[w] + minus[w]))[:60]))
    print("expresiones más frecuentes:", ", ".join(f"{a} {b}" for _, a, b, _ in expresiones[:80]))


if __name__ == "__main__":
    main()
