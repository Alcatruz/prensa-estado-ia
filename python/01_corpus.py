# =============================================================================
# 01_corpus.py. Estadísticas generales de la prensa institucional del Estado
# de Chile: notas, años, largo y familias de términos de la agenda digital.
#
# Se corre desde la RAÍZ del proyecto prensa_institucional/ (el repositorio de
# los scrapers), después de actualizar los CSV de cada fuente:
#   python ../prensa-estado-ia/python/01_corpus.py
#
# LEE (solo lectura)
#   scrapers/fuentes.py, el catálogo de fuentes con su grupo.
#   data/<fuente>.csv, las notas de cada sala de prensa, con las columnas
#     fecha, institucion, titulo, resumen, url, contenido.
#   analisis/topicos_ministerios.py, la expresión que reconoce menciones a la
#     inteligencia artificial.
#
# DECISIONES
#   Entran todas las fuentes del consolidado (sin el Congreso ni gob.cl, que se
#   analizan aparte). Dentro de cada fuente se quitan las notas repetidas por
#   URL o por título y fecha. Las palabras de una nota son las de su cuerpo; si
#   el cuerpo trae menos palabras que la bajada, se usa la bajada.
#   Cinco familias de términos se buscan en título, bajada y cuerpo. La sigla
#   IA solo cuenta en mayúsculas y sin puntos, para no confundirla con
#   iniciales, y no cuenta en las notas donde abrevia otra cosa (influenza
#   aviar, inspector ambiental, el Instituto de Astrofísica de la PUC...).
#   LLM no cuenta cuando es el máster en Derecho. Ver nombra_ia() en
#   limpieza.py.
#   Además se cuentan, en título, bajada y cuerpo, las expresiones con que se
#   suele enmarcar la IA en el Estado (cuarta revolución industrial, valor
#   público, capacidades estatales, gobernanza de la IA o de los datos, sesgo
#   algorítmico, IA en el Estado o en el sector público), cada una sola y junto
#   a la IA; y las notas cuyo título anuncia o reseña un evento (seminario,
#   charla, foro, taller, jornada...).
#
# ESCRIBE (en data/post_corpus/, fuera de este repositorio)
#   fuentes.json   una fila por fuente: notas, notas por año, palabras,
#                  familias por año, notas con la IA en el título, y marco y
#                  eventos por año (también entre las notas de IA).
#   grupos.json    por tipo de organismo, cuartiles de palabras por nota.
#   contextos.txt  ejemplos de la sigla IA para revisar a mano.
# =============================================================================
import csv
import json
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
from topicos_ministerios import RE_IA  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limpieza import nombra_ia  # noqa: E402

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
IA_TXT = r"(?:inteligencia\s+artificial|(?-i:IA)\b)"
MARCO = {
    "cuarta_revolucion": re.compile(
        r"cuarta\s+revoluci[oó]n\s+industrial|4\s*[ªa°º]?\.?\s*revoluci[oó]n\s+industrial|industria\s+4\.0", re.I),
    "valor_publico": re.compile(r"valor\s+p[uú]blico", re.I),
    "capacidades_estatales": re.compile(r"capacidades\s+(?:estatales|del\s+estado)", re.I),
    "gobernanza": re.compile(
        r"gobernanza\s+(?:de\s+(?:la\s+|los\s+)?)?(?:" + IA_TXT + r"|datos|algoritm)", re.I),
    "sesgo_algoritmico": re.compile(
        r"sesgos?\s+(?:algor[ií]tmic|de\s+(?:los\s+)?(?:algoritmos|datos)|de\s+la\s+" + IA_TXT + r")"
        r"|discriminaci[oó]n\s+algor[ií]tmica", re.I),
    "ia_en_el_estado": re.compile(
        IA_TXT + r"\s+(?:en|para)\s+(?:el\s+(?:estado|sector\s+p[uú]blico)"
        r"|la\s+(?:administraci[oó]n|gesti[oó]n)\s+p[uú]blica|los\s+servicios\s+p[uú]blicos)", re.I),
}
RE_EVENTO = re.compile(
    r"\b(?:seminario|charla|conversatorio|webinar|webinario|congreso(?!\s+nacional)|foro|taller|jornada"
    r"|conferencia|panel|simposio|coloquio|encuentro|cumbre|hackat[oó]n|workshop|summit|clase\s+magistral)"
    r"(?:s|es)?\b", re.I)
RE_SIGLA = re.compile(r"(?<![\w.])IA(?!\w|\.\w)")
RE_FECHA = re.compile(r"^((?:19|20)\d{2})-\d{2}-\d{2}$")


def normal(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return " ".join("".join(c for c in t if not unicodedata.combining(c)).split())


def procesar(arg):
    archivo, etiqueta, grupo = arg
    ruta = RAIZ / "data" / f"{archivo}.csv"
    if not ruta.exists():
        return None
    vistos_url, vistos_tf = set(), set()
    por_anio, fam, marco = Counter(), Counter(), Counter()
    palabras, sigla = [], []
    ia_titulo = n = dup = sin_fecha = 0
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
            es_ia = nombra_ia(texto)
            for k, rx in FAMILIAS.items():
                if es_ia if k == "ia" else rx.search(texto):
                    fam[f"{k}|{anio}"] += 1
                    if k == "ia":
                        ia_titulo += nombra_ia(titulo, texto)
                        s = RE_SIGLA.search(texto)
                        if s and len(sigla) < 200:
                            sigla.append(texto[max(0, s.start() - 80): s.end() + 80].replace("\n", " "))
            claves = [k for k, rx in MARCO.items() if rx.search(texto)]
            if RE_EVENTO.search(titulo):
                claves.append("evento")
            for k in claves:
                marco[f"{k}|{anio}"] += 1
                if es_ia:
                    marco[f"{k}|{anio}|ia"] += 1
    if n == 0:
        return None
    random.seed(archivo)
    palabras.sort()
    q = lambda p: palabras[min(len(palabras) - 1, int(p * len(palabras)))]  # noqa: E731
    fila = dict(archivo=archivo, etiqueta=etiqueta, grupo=grupo, notas=n, duplicadas=dup, sin_fecha=sin_fecha,
                por_anio=dict(por_anio), palabras_total=sum(palabras), p25=q(0.25), mediana=q(0.5), p75=q(0.75),
                familias=dict(fam), ia_titulo=ia_titulo, marco=dict(marco))
    return fila, palabras, random.sample(sigla, min(4, len(sigla)))


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    fuentes = [f for f in FUENTES if f[0] not in FUERA_DEL_CONSOLIDADO]
    filas, largo, contextos = [], {}, []
    with Pool(8) as p:
        for i, r in enumerate(p.imap_unordered(procesar, fuentes, chunksize=2), 1):
            if not r:
                continue
            fila, palabras, sig = r
            filas.append(fila)
            largo.setdefault(fila["grupo"], []).extend(palabras)
            contextos += [f"[{fila['etiqueta']}] {s}" for s in sig]
            if i % 100 == 0:
                print(f"  {i} fuentes", flush=True)
    filas.sort(key=lambda f: f["archivo"])
    (SALIDA / "fuentes.json").write_text(json.dumps(filas, ensure_ascii=False), encoding="utf-8")
    grupos = {}
    for g, pal in largo.items():
        pal.sort()
        grupos[g] = {"notas": len(pal), "palabras_q": [pal[int(p * (len(pal) - 1))] for p in (0.25, 0.5, 0.75)]}
    (SALIDA / "grupos.json").write_text(json.dumps(grupos, ensure_ascii=False), encoding="utf-8")
    (SALIDA / "contextos.txt").write_text("\n".join(sorted(contextos)), encoding="utf-8")
    print(f"{len(filas)} fuentes, {sum(f['notas'] for f in filas):,} notas "
          f"({sum(f['duplicadas'] for f in filas):,} repetidas quitadas)")


if __name__ == "__main__":
    main()
