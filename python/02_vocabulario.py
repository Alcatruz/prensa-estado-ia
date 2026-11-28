# =============================================================================
# 02_vocabulario.py. Frecuencia mensual de las palabras de redacción que más
# ganan peso entre 2018-2022 y 2023-2026 (ver 03_datos.py).
#
# Se corre desde la RAÍZ del proyecto prensa_institucional/, después de
# 01_corpus.py:
#   python ../prensa-estado-ia/python/02_vocabulario.py
#
# LEE (solo lectura)
#   data/post_corpus/palabras.pkl, para usar las mismas fuentes con archivo en
#     los dos períodos.
#   data/<fuente>.csv, las notas.
#
# DECISIONES
#   Las palabras se eligen de la lista de las que más ganan peso, dejando fuera
#   nombres propios y temas: son giros de redacción. Se cuenta la proporción de
#   notas de cada mes que usan cada una en el título o el cuerpo (minúsculas).
#   "Clave" no cuenta cuando es parte de ClaveÚnica. Una palabra de control,
#   "región", muestra la estabilidad del resto del vocabulario. Se quitan las
#   notas repetidas como en 01_corpus.py.
#
# ESCRIBE
#   data/post_corpus/vocabulario.json   notas por mes y notas con cada palabra,
#     y por fuente las mismas cuentas en 2018-2022 y en 2025-2026, para ver si
#     el cambio es general o lo explican unas pocas fuentes.
# =============================================================================
import csv
import json
import pickle
import re
import sys
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

RAIZ = Path.cwd()
sys.path.insert(0, str(RAIZ / "scrapers"))
from fuentes import FUENTES  # noqa: E402

SALIDA = RAIZ / "data" / "post_corpus"
csv.field_size_limit(2**31 - 1)
RE_FECHA = re.compile(r"^((?:19|20)\d{2})-(\d{2})-\d{2}$")
RE_CLAVE_UNICA = re.compile(r"clave\s*[uú]nica")
PALABRAS = {
    "fortalecer": re.compile(r"\bfortalec\w*"),
    "clave": re.compile(r"\bclaves?\b"),
    "hito": re.compile(r"\bhitos?\b"),
    "reafirmar": re.compile(r"\breafirm\w*"),
    "desafíos": re.compile(r"\bdesaf[ií]os?\b"),
    "impacto": re.compile(r"\bimpactos?\b"),
    "región (control)": re.compile(r"\bregi[oó]n\b"),
}


def normal(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def procesar(archivo):
    vistos_url, vistos_tf = set(), set()
    meses, con, per = Counter(), Counter(), Counter()
    with open(RAIZ / "data" / f"{archivo}.csv", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            url = (row.get("url") or "").strip()
            titulo = (row.get("titulo") or "").strip()
            fecha = (row.get("fecha") or "").strip()
            clave = (normal(titulo), fecha)
            if (url and url in vistos_url) or (titulo and clave in vistos_tf):
                continue
            vistos_url.add(url)
            vistos_tf.add(clave)
            m = RE_FECHA.match(fecha)
            if not m or not 2016 <= int(m.group(1)) <= 2026:
                continue
            mes = f"{m.group(1)}-{m.group(2)}"
            meses[mes] += 1
            texto = RE_CLAVE_UNICA.sub(" ", f"{titulo} {row.get('contenido') or ''}".lower())
            a = int(m.group(1))
            periodo = "antes" if 2018 <= a <= 2022 else "despues" if a >= 2025 else None
            if periodo:
                per[f"notas|{periodo}"] += 1
            for k, rx in PALABRAS.items():
                if rx.search(texto):
                    con[f"{k}|{mes}"] += 1
                    if periodo:
                        per[f"{k}|{periodo}"] += 1
    return archivo, meses, con, per


def main():
    with open(SALIDA / "palabras.pkl", "rb") as fh:
        fuentes = pickle.load(fh)["fuentes_periodos"]
    meses, con, por_fuente = Counter(), Counter(), {}
    with Pool(8) as p:
        for archivo, m, c, per in p.imap_unordered(procesar, fuentes, chunksize=2):
            meses.update(m)
            con.update(c)
            por_fuente[archivo] = dict(per)
    orden = sorted(meses)
    salida = {"fuentes": len(fuentes), "meses": orden, "notas": [meses[m] for m in orden],
              "palabras": {k: [con[f"{k}|{m}"] for m in orden] for k in PALABRAS}, "por_fuente": por_fuente}
    (SALIDA / "vocabulario.json").write_text(json.dumps(salida, ensure_ascii=False), encoding="utf-8")
    print(f"{len(fuentes)} fuentes, {sum(meses.values()):,} notas entre {orden[0]} y {orden[-1]}")


if __name__ == "__main__":
    main()
