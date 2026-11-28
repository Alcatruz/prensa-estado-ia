# =============================================================================
# 01_corpus.py. Estadísticas generales de la prensa institucional del Estado
# de Chile y conteos de palabras para comparar tipos de organismo.
#
# Se corre desde la RAÍZ del proyecto prensa_institucional/ (el repositorio de
# los scrapers), después de actualizar los CSV de cada fuente:
#   python ../prensa-estado-ia/python/01_corpus.py
#
# LEE (solo lectura)
#   scrapers/fuentes.py, el catálogo de fuentes con su grupo.
#   data/<fuente>.csv, las notas de cada sala de prensa, con las columnas
#     fecha, institucion, titulo, resumen, url, contenido.
#   analisis/stopwords_es.txt y analisis/topicos_ministerios.py, las palabras
#     vacías y la expresión que reconoce menciones a la inteligencia artificial.
#
# DECISIONES
#   Entran todas las fuentes del consolidado (sin el Congreso ni gob.cl, que se
#   analizan aparte). Dentro de cada fuente se quitan las notas repetidas por
#   URL o por título y fecha. Las palabras de una nota son las de su cuerpo; si
#   el cuerpo trae menos palabras que la bajada, se usa la bajada.
#   Cinco familias de términos se buscan en título, bajada y cuerpo. La sigla
#   IA solo cuenta en mayúsculas y sin puntos, para no confundirla con
#   iniciales, y no cuenta cuando abrevia influenza aviar, inseminación
#   artificial o el Instituto de Astrofísica de la PUC (IA-PUC).
#   Para comparar tipos de organismo se cuentan las palabras de título y cuerpo
#   (minúsculas, solo letras, 3 o más), sin palabras vacías. Para cada fuente
#   se guarda en cuántas notas aparece cada palabra.
#   Para comparar 2023-2026 con 2018-2022 solo entran las fuentes con archivo
#   desde 2018 (20 notas o más ese año) y al menos 100 notas en cada período,
#   para que el cambio no venga de fuentes que entran o salen.
#
# ESCRIBE (en data/post_corpus/, fuera de este repositorio)
#   fuentes.json   una fila por fuente: notas, notas por año, palabras,
#                  familias por año y fuentes con IA.
#   palabras.pkl   por grupo: notas en que aparece cada palabra y en cuántas
#                  fuentes del grupo aparece en al menos 1% de sus notas; y lo
#                  mismo por período (2018-2022 y 2023-2026) para las fuentes
#                  que tienen archivo en los dos.
#   contextos.txt  ejemplos de la sigla IA para revisar a mano.
# =============================================================================
import csv
import json
import pickle
import random
import re
import sys
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

RAIZ = Path.cwd()
sys.path.insert(0, str(RAIZ / "scrapers"))
sys.path.insert(0, str(RAIZ / "analisis"))
from fuentes import FUENTES, FUERA_DEL_CONSOLIDADO  # noqa: E402
from topicos_ministerios import DIAS, MESES, PRENSA, RE_IA  # noqa: E402

SALIDA = RAIZ / "data" / "post_corpus"
csv.field_size_limit(2**31 - 1)

LEY = r"Ley\s*(?:N[°º.]*\s*)?"
FAMILIAS = {
    "ia": RE_IA,
    "algoritmos": re.compile(
        r"algoritm\w*|decisiones\s+automatizadas|big\s+data|ciencia\s+de\s+datos"
        r"|anal[ií]tica\s+(?:de\s+datos|avanzada)", re.I),
    "transformacion_digital": re.compile(
        r"transformaci[oó]n\s+digital|gobierno\s+digital|digitalizaci[oó]n|cero\s+papel"
        r"|clave\s?[uú]nica|interoperabilidad|" + LEY + r"21\.?180|expediente\s+electr[oó]nico", re.I),
    "datos_personales": re.compile(
        r"datos\s+personales|protecci[oó]n\s+de\s+(?:los\s+)?datos|" + LEY + r"(?:21\.?719|19\.?628)", re.I),
    "ciberseguridad": re.compile(
        r"ciberseguridad|ciberataques?|ciberdelit\w*|ciberdelincuen\w*|(?-i:\bCSIRT\b)|ransomware"
        r"|" + LEY + r"21\.?663", re.I),
}
RE_SIGLA = re.compile(r"(?<![\w.])IA(?!\w|\.\w)")
# usos de la sigla IA que no son inteligencia artificial
RE_OTRA_IA = re.compile(r"(?i:influenza\s+aviar|inseminaci[oó]n\s+artificial)\s*\(IA\)|IA-PUC")
ANTES, RECIENTE = range(2018, 2023), range(2023, 2027)
RE_FECHA = re.compile(r"^((?:19|20)\d{2})-\d{2}-\d{2}$")
RE_PALABRA = re.compile(r"[a-záéíóúüñ]{3,}")


def vacias() -> set[str]:
    base = [l.strip() for l in (RAIZ / "analisis" / "stopwords_es.txt").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]
    return set(base) | set(MESES.split()) | set(DIAS.split()) | set(PRENSA.split())


VACIAS = vacias()


def normal(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def procesar(arg):
    archivo, etiqueta, grupo = arg
    ruta = RAIZ / "data" / f"{archivo}.csv"
    if not ruta.exists():
        return None
    vistos_url, vistos_tf = set(), set()
    por_anio, fam = Counter(), Counter()
    palabras, df = [], Counter()
    df_periodo = {"antes": Counter(), "reciente": Counter()}
    n_periodo = Counter()
    ia_titulo = 0
    sigla, n, dup, sin_fecha = [], 0, 0, 0
    with open(ruta, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            url = (row.get("url") or "").strip()
            titulo = (row.get("titulo") or "").strip()
            fecha = (row.get("fecha") or "").strip()
            clave = (normal(titulo), fecha)
            if (url and url in vistos_url) or (titulo and clave in vistos_tf):
                dup += 1
                continue
            vistos_url.add(url)
            vistos_tf.add(clave)
            n += 1
            m = RE_FECHA.match(fecha)
            anio = m.group(1) if m else "s/f"
            sin_fecha += anio == "s/f"
            por_anio[anio] += 1
            cuerpo = row.get("contenido") or ""
            resumen = row.get("resumen") or ""
            palabras.append(max(len(cuerpo.split()), len(resumen.split())))
            texto = f"{titulo}\n{resumen}\n{cuerpo}"
            texto_ia = RE_OTRA_IA.sub(" ", texto)
            for k, rx in FAMILIAS.items():
                if rx.search(texto_ia if k == "ia" else texto):
                    fam[f"{k}|{anio}"] += 1
                    if k == "ia":
                        ia_titulo += bool(rx.search(RE_OTRA_IA.sub(" ", titulo)))
                        s = RE_SIGLA.search(texto_ia)
                        if s and len(sigla) < 200:
                            sigla.append(texto_ia[max(0, s.start() - 80): s.end() + 80].replace("\n", " "))
            vocab = {w for w in RE_PALABRA.findall(f"{titulo} {cuerpo}".lower()) if w not in VACIAS}
            df.update(vocab)
            if anio != "s/f":
                per = "antes" if int(anio) in ANTES else "reciente" if int(anio) in RECIENTE else None
                if per:
                    df_periodo[per].update(vocab)
                    n_periodo[per] += 1
    if n == 0:
        return None
    random.seed(archivo)
    palabras.sort()
    q = lambda p: palabras[min(len(palabras) - 1, int(p * len(palabras)))]  # noqa: E731
    fila = dict(archivo=archivo, etiqueta=etiqueta, grupo=grupo, notas=n, duplicadas=dup, sin_fecha=sin_fecha,
                por_anio=dict(por_anio), palabras_total=sum(palabras), p25=q(0.25), mediana=q(0.5), p75=q(0.75),
                familias=dict(fam), ia_titulo=ia_titulo)
    # solo palabras de al menos 2 notas, para aligerar; los períodos, solo si la fuente tiene archivo en los dos
    periodos = None
    if por_anio.get("2018", 0) >= 20 and n_periodo["antes"] >= 100 and n_periodo["reciente"] >= 100:
        periodos = {p: ({w: c for w, c in df_periodo[p].items() if c >= 2}, n_periodo[p]) for p in df_periodo}
    return fila, palabras, {w: c for w, c in df.items() if c >= 2}, random.sample(sigla, min(4, len(sigla))), periodos


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    fuentes = [f for f in FUENTES if f[0] not in FUERA_DEL_CONSOLIDADO]
    filas, por_grupo = [], {}
    tiempo = {p: {"df": Counter(), "fuentes": Counter(), "notas": 0} for p in ("antes", "reciente")}
    tiempo_fuentes = []
    contextos = []
    with Pool(8) as p:
        for i, r in enumerate(p.imap_unordered(procesar, fuentes, chunksize=2), 1):
            if not r:
                continue
            fila, palabras, df, sig, periodos = r
            if periodos:
                tiempo_fuentes.append(fila["archivo"])
                for p, (dfp, nn) in periodos.items():
                    tiempo[p]["df"].update(dfp)
                    tiempo[p]["notas"] += nn
                    tiempo[p]["fuentes"].update(w for w, c in dfp.items() if c >= max(2, 0.01 * nn))
            filas.append(fila)
            g = por_grupo.setdefault(fila["grupo"], {"df": Counter(), "fuentes": Counter(), "notas": 0,
                                                     "n_fuentes": 0, "palabras": []})
            g["df"].update(df)
            g["notas"] += fila["notas"]
            g["n_fuentes"] += 1
            minimo = max(2, 0.01 * fila["notas"])
            g["fuentes"].update(w for w, c in df.items() if c >= minimo)
            g["palabras"].extend(palabras)
            contextos += [f"[{fila['etiqueta']}] {s}" for s in sig]
            if i % 50 == 0:
                print(f"  {i} fuentes", flush=True)
    filas.sort(key=lambda f: f["archivo"])
    (SALIDA / "fuentes.json").write_text(json.dumps(filas, ensure_ascii=False), encoding="utf-8")
    for g in por_grupo.values():
        pal = sorted(g.pop("palabras"))
        g["palabras_q"] = [pal[int(p * (len(pal) - 1))] for p in (0.25, 0.5, 0.75)]
    with open(SALIDA / "palabras.pkl", "wb") as fh:
        pickle.dump({"grupos": por_grupo, "periodos": tiempo, "fuentes_periodos": sorted(tiempo_fuentes)}, fh)
    (SALIDA / "contextos.txt").write_text("\n".join(sorted(contextos)), encoding="utf-8")
    print(f"{len(filas)} fuentes, {sum(f['notas'] for f in filas):,} notas "
          f"({sum(f['duplicadas'] for f in filas):,} repetidas quitadas)")


if __name__ == "__main__":
    main()
