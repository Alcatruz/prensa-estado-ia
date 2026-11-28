# =============================================================================
# limpieza.py. Reglas de limpieza del texto que comparten los scripts.
#
# Se importa desde los scripts, que se corren en la raíz de prensa_institucional/
# (de ahí se leen las palabras vacías y las listas de analisis/).
#
#   texto_limpio()  quita HTML, CSS de los constructores de páginas, enlaces,
#                   correos, cuentas y etiquetas de redes.
#   palabras()      tokens con su forma original y si abren oración, para medir
#                   cuándo una palabra va con mayúscula a mitad de oración.
#   terminos()      la secuencia de términos de una nota: minúsculas, 3 letras
#                   o más, expresiones de dos palabras unidas con "_", y un
#                   hueco (None) en lugar de cada palabra vacía o nombre propio,
#                   para que las ventanas de coocurrencia respeten la distancia.
#   raiz()          la raíz Snowball de un término (de cada parte, si es
#                   expresión), para juntar sus formas: fortalecer, fortalece,
#                   fortaleciendo.
#   DICCIONARIO_IA  raíces de los términos con que se detecta la IA, que no
#                   se cuentan entre los que la acompañan.
#   nombra_ia()     si una nota nombra la IA: la expresión RE_IA de
#                   analisis/topicos_ministerios.py, salvo la sigla IA cuando
#                   en la nota abrevia otra cosa y LLM cuando es el máster en
#                   Derecho (Master of Laws).
# =============================================================================
import re
import sys
from pathlib import Path

from nltk.stem.snowball import SpanishStemmer

RAIZ = Path.cwd()
sys.path.insert(0, str(RAIZ / "analisis"))
from topicos_ministerios import DIAS, GENERICAS, HTML, MESES, PRENSA, RE_IA  # noqa: E402

RE_URL = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\w+|@\w+|#\w+")
RE_HTML = re.compile(r"&[a-zA-Z]+;|&#\d+;|<[^>]+>")
# reglas de estilo ({...}), identificadores con guion bajo (et_pb_column_inner) y propiedades (text-shadow:)
RE_CSS = re.compile(r"\{[^{}]*\}|\b\w+_[\w-]+|\b[a-z]+(?:-[a-z]+)+\s*:[^;\n]*;?")
RE_TOKEN = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+|[.!?¡¿:;\n]")
CORTES = set(".!?¡¿:;\n")

# palabras de los sitios y de la escritura de prensa que no dicen de qué trata una nota
SITIO = ("ver leer nota notas noticia noticias prensa comunicado comunicados foto fotos fotografía fotografías "
         "fuente video videos imagen imágenes galería compartir facebook twitter instagram youtube linkedin "
         "whatsapp tiktok flickr email correo web sitio página link enlace enlaces descargar aquí clic click pdf "
         "señor señora don doña etc vez veces tal tales cosa cosas lugar tipo mucha mucho muchas muchos "
         "otra otro otras otros toda todo todas todos parte partes vamos debe deben debemos")
# palabras en inglés del CSS que se cuela en el cuerpo de algunas notas
CSS = ("column columns row inner outer text shadow header footer wrapper module container section font size "
       "weight margin padding border rgba rgb solid px important display none block inline flex align center "
       "left right top bottom background hover opacity transition auto css javascript function var window "
       "document true false null")


def _vacias() -> set[str]:
    base = [l.strip() for l in (RAIZ / "analisis" / "stopwords_es.txt").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]
    return set(base) | set(f"{MESES} {DIAS} {PRENSA} {GENERICAS} {HTML} {SITIO} {CSS}".split())


VACIAS = _vacias()
_raices: dict[str, str] = {}
_stemmer = SpanishStemmer()


def texto_limpio(t: str) -> str:
    return RE_CSS.sub(" ", RE_HTML.sub(" ", RE_URL.sub(" ", t or "")))


def palabras(texto: str):
    """[(forma original, minúscula, abre oración)] de un texto ya limpio."""
    salida, inicio = [], True
    for m in RE_TOKEN.finditer(texto):
        w = m.group()
        if w in CORTES:
            inicio = True
            continue
        salida.append((w, w.lower(), inicio))
        inicio = False
    return salida


def terminos(texto: str, propios: set, expresiones: set) -> list:
    """Términos de una nota en orden, con None en el lugar de vacías, nombres propios y palabras cortas."""
    pal = palabras(texto_limpio(texto))
    seq, i, n = [], 0, len(pal)
    while i < n:
        lw = pal[i][1]
        if i + 1 < n and (lw, pal[i + 1][1]) in expresiones:
            seq.append(f"{lw}_{pal[i + 1][1]}")
            i += 2
            continue
        seq.append(None if len(lw) < 3 or lw in VACIAS or lw in propios else lw)
        i += 1
    return seq


def raiz(termino: str) -> str:
    r = _raices.get(termino)
    if r is None:
        r = _raices[termino] = "_".join(_stemmer.stem(p) for p in termino.split("_"))
    return r


DICCIONARIO_IA = {raiz(t) for t in ("inteligencia_artificial", "inteligencia", "artificial", "chatgpt",
                                    "machine_learning", "deep_learning", "redes_neuronales", "chatbot", "chatbots",
                                    "aprendizaje_automático", "modelos_lenguaje", "lenguaje")}

# La sigla IA no cuenta en una nota donde abrevia otra cosa: influenza aviar, inseminación artificial,
# impuesto adicional ("IGC o IA"), el Instituto de Astrofísica de la PUC (IA-PUC), o un "(IA)" después de
# dos palabras que empiezan con i y a y no son inteligencia artificial (inspector ambiental, inseguridad
# alimentaria, ingeniería ambiental, investigador asociado). LLM no cuenta cerca de derecho, máster,
# magíster o abogado (Master of Laws) ni de modelo macroeconómico.
RE_IA_OTRA = re.compile(r"(?i:influenza\s+aviar|inseminaci[oó]n\s+artificial|impuesto\s+adicional)|IGC\s+o\s+IA|IA-PUC")
RE_IA_DEFINIDA = re.compile(r"\b([IÍií]\w*)\s+[Aa]\w*\s*\(IA\)")
RE_LLM_OTRO = re.compile(r"(?i:derecho|\blaws?\b|m[aá]ster|mag[ií]ster|abogad|macroecon[oó]mic)")


def nombra_ia(texto: str, contexto: str | None = None) -> bool:
    """Si el texto nombra la IA. contexto es la nota completa, que decide qué abrevia la sigla IA
    cuando el texto es solo el título."""
    contexto = texto if contexto is None else contexto
    sigla = not RE_IA_OTRA.search(contexto) and all(
        re.match(r"(?i)inteligencias?$", a) for a in RE_IA_DEFINIDA.findall(contexto))
    for m in RE_IA.finditer(texto):
        g = m.group()
        if g == "IA":
            if sigla:
                return True
        elif g.startswith("LLM"):
            if not RE_LLM_OTRO.search(texto[max(0, m.start() - 80):m.end() + 80]):
                return True
        else:
            return True
    return False
