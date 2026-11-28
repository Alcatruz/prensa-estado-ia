# =============================================================================
# 03_texto.py. Limpia el texto de todas las notas y cuenta sus términos por
# tipo de organismo y por período; guarda aparte las notas que nombran la IA.
#
# Se corre desde la RAÍZ del proyecto prensa_institucional/, después de
# 01_corpus.py y 02_limpieza.py:
#   python ../prensa-estado-ia/python/03_texto.py
#
# LEE (solo lectura)
#   data/post_corpus/fuentes.json y limpieza.json.
#   data/<fuente>.csv, las notas.
#
# LIMPIEZA DE CADA NOTA (además de limpieza.py)
#   Se quitan las líneas del cuerpo que se repiten en muchas notas del mismo
#   sitio (en 5 notas o más y en al menos 3% de ellas): firmas, pies de foto
#   fijos, avisos de redes sociales. Se quitan las notas repetidas como en
#   01_corpus.py. El texto es título y cuerpo.
#
# CUENTAS
#   Para cada término, en cuántas notas aparece, llevado a su raíz; cada raíz
#   se muestra con su forma más frecuente. Por tipo
#   de organismo, y por período (2018-2022 y 2023-2026) solo en los sitios con
#   archivo en los dos (20 notas o más en 2018 y 100 o más en cada período).
#   Para cada raíz y sitio se marca si aparece en al menos 1% de sus notas,
#   para exigir después que una palabra no sea de un solo sitio.
#
# NOTAS QUE NOMBRAN LA IA (mismas reglas que 01_corpus.py)
#   Se guarda su secuencia de términos (con huecos), su sitio, grupo y fecha,
#   y un fragmento del texto alrededor de la primera vez que dice
#   "inteligencia artificial", para las concordancias. Para el modelo de
#   tópicos (05_topicos_ia.py) se guardan también su título, su enlace y su
#   texto sin líneas repetidas, HTML ni CSS. Nada de eso se publica.
#
# ESCRIBE
#   data/post_corpus/texto.pkl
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limpieza import RAIZ, nombra_ia, raiz, terminos, texto_limpio  # noqa: E402

SALIDA = RAIZ / "data" / "post_corpus"
csv.field_size_limit(2**31 - 1)
RE_FECHA = re.compile(r"^((?:19|20)\d{2})-\d{2}-\d{2}$")
RE_IA_LARGA = re.compile(r"inteligencia\s+artificial", re.I)
ANTES, RECIENTE = range(2018, 2023), range(2023, 2027)
LIMPIEZA = json.loads((SALIDA / "limpieza.json").read_text(encoding="utf-8"))
PROPIOS = set(LIMPIEZA["propios"])
EXPRESIONES = {(a, b) for a, b, *_ in LIMPIEZA["expresiones"]}


def normal(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return " ".join("".join(c for c in t if not unicodedata.combining(c)).split())


def fragmento(texto: str) -> str:
    m = RE_IA_LARGA.search(texto)
    if not m:
        return ""
    a, b = max(0, m.start() - 170), min(len(texto), m.end() + 170)
    trozo = " ".join(texto[a:b].split())
    if a > 0:
        trozo = "…" + trozo.split(" ", 1)[-1]
    if b < len(texto):
        trozo = trozo.rsplit(" ", 1)[0] + "…"
    return trozo


def procesar(arg):
    archivo, grupo, etiqueta = arg
    ruta = RAIZ / "data" / f"{archivo}.csv"
    # 1. líneas que se repiten en el sitio
    lineas, n = Counter(), 0
    with open(ruta, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            n += 1
            lineas.update({normal(l) for l in (row.get("contenido") or "").splitlines() if l.strip()})
    repetidas = {l for l, c in lineas.items() if c >= max(5, 0.03 * n)}
    # 2. términos de cada nota
    df, por_anio = Counter(), Counter()
    df_per = {"antes": Counter(), "reciente": Counter()}
    n_per = Counter()
    ia, formas = [], Counter()
    vistos_url, vistos_tf = set(), set()
    quitadas = 0
    with open(ruta, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            url = (row.get("url") or "").strip()
            titulo = (row.get("titulo") or "").strip()
            fecha = (row.get("fecha") or "").strip()
            clave = (normal(titulo), fecha)
            if (url and url in vistos_url) or (titulo and clave in vistos_tf):
                continue
            vistos_url.add(url)
            vistos_tf.add(clave)
            cuerpo = []
            for l in (row.get("contenido") or "").splitlines():
                if l.strip() and normal(l) in repetidas:
                    quitadas += 1
                else:
                    cuerpo.append(l)
            texto = titulo + "\n" + "\n".join(cuerpo)
            m = RE_FECHA.match(fecha)
            anio = int(m.group(1)) if m else None
            por_anio[anio] += 1
            seq = terminos(texto, PROPIOS, EXPRESIONES)
            unicos = {t for t in seq if t}
            formas.update(unicos)
            raices = {raiz(t) for t in unicos}
            df.update(raices)
            per = "antes" if anio in ANTES else "reciente" if anio in RECIENTE else None
            if per:
                df_per[per].update(raices)
                n_per[per] += 1
            if nombra_ia(f"{titulo}\n{row.get('resumen') or ''}\n{texto}"):
                limpio = texto_limpio(texto)
                ia.append({"fuente": etiqueta, "grupo": grupo, "fecha": fecha, "anio": anio, "seq": seq,
                           "titulo": titulo, "url": url, "texto": limpio, "fragmento": fragmento(limpio)})
    notas = sum(por_anio.values())
    presentes = {r for r, c in df.items() if c >= max(2, 0.01 * notas)}
    periodos = None
    if por_anio.get(2018, 0) >= 20 and n_per["antes"] >= 100 and n_per["reciente"] >= 100:
        periodos = {p: (Counter({r: c for r, c in df_per[p].items() if c >= 2}), n_per[p],
                        {r for r, c in df_per[p].items() if c >= max(2, 0.01 * n_per[p])}) for p in df_per}
    return (archivo, grupo, notas, Counter({r: c for r, c in df.items() if c >= 2}), presentes, periodos, ia,
            quitadas, len(repetidas), Counter({t: c for t, c in formas.items() if c >= 2}))


def main():
    fuentes = json.loads((SALIDA / "fuentes.json").read_text(encoding="utf-8"))
    tareas = [(f["archivo"], f["grupo"], f["etiqueta"]) for f in fuentes]
    grupos, ia = {}, []
    periodos = {p: {"df": Counter(), "fuentes": Counter(), "notas": 0} for p in ("antes", "reciente")}
    fuentes_periodos, quitadas, repetidas, formas = [], 0, 0, Counter()
    with Pool(8) as p:
        for i, (archivo, grupo, notas, df, presentes, per, notas_ia, q, r, fo) in enumerate(
                p.imap_unordered(procesar, tareas, chunksize=2), 1):
            g = grupos.setdefault(grupo, {"df": Counter(), "fuentes": Counter(), "notas": 0, "n_fuentes": 0})
            g["df"].update(df)
            g["fuentes"].update(presentes)
            g["notas"] += notas
            g["n_fuentes"] += 1
            if per:
                fuentes_periodos.append(archivo)
                for k, (dfp, nn, pres) in per.items():
                    periodos[k]["df"].update(dfp)
                    periodos[k]["notas"] += nn
                    periodos[k]["fuentes"].update(pres)
            ia.extend(notas_ia)
            quitadas += q
            repetidas += r
            formas.update(fo)
            if i % 100 == 0:
                print(f"  {i} fuentes", flush=True)
    ia.sort(key=lambda x: (x["fuente"], x["fecha"], x["url"], x["titulo"]))  # orden fijo entre corridas
    # forma más frecuente de cada raíz, para mostrarla en vez de la raíz
    mostrar = {}
    for t, c in formas.most_common():
        mostrar.setdefault(raiz(t), t)
    with open(SALIDA / "texto.pkl", "wb") as fh:
        pickle.dump({"grupos": grupos, "periodos": periodos, "mostrar": mostrar, "fuentes_periodos": sorted(fuentes_periodos), "ia": ia,
                     "lineas_quitadas": quitadas, "lineas_repetidas": repetidas}, fh)
    print(f"{len(fuentes)} fuentes; {quitadas:,} líneas repetidas quitadas ({repetidas:,} distintas); "
          f"{len(ia):,} notas que nombran la IA; {len(fuentes_periodos)} sitios con archivo en los dos períodos")


if __name__ == "__main__":
    main()
