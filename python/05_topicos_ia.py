# =============================================================================
# 05_topicos_ia.py. Tópicos de las notas que nombran la IA (BERTopic).
#
# Se corre desde la RAÍZ del proyecto prensa_institucional/, después de
# 03_texto.py:
#   python ../prensa-estado-ia/python/05_topicos_ia.py
#
# LEE (solo lectura)
#   data/post_corpus/texto.pkl, las notas que nombran la IA con su texto limpio.
#
# MODELO
#   Vectores: paraphrase-multilingual-MiniLM-L12-v2 sobre el título y las
#   primeras 100 palabras del cuerpo (el modelo lee hasta 128 subpalabras).
#   Reducción con UMAP a 5 dimensiones (15 vecinos, coseno) y agrupamiento con
#   HDBSCAN (mínimo de MIN_NOTAS notas por tópico).
#   Palabras clave: c-TF-IDF sobre los términos limpios de 03_texto.py llevados
#   a su raíz, contados una vez por nota y sin los términos del diccionario de
#   IA, que están en todas. Una palabra clave debe aparecer en notas de 3
#   sitios o más del tópico, para que no la ponga un solo sitio.
#   Notas sin tópico: se asignan al tópico más parecido (coseno con el centro
#   del tópico) si se le parecen al menos tanto como el cuarto menos parecido
#   de las notas que HDBSCAN puso en él (percentil 25).
#   Cada tópico se nombra a mano (ETIQUETAS) después de leer sus palabras
#   clave y los títulos de sus notas más cercanas al centro, y se agrupa en
#   una de nueve áreas (AREAS), también a mano. Cada etiqueta
#   lleva una palabra clave que el tópico debe tener entre sus diez primeras:
#   si el modelo cambia y no calza, el script se detiene.
#
# ESCRIBE
#   data/post_corpus/ia_vectores.npy y ia_vectores.json, los vectores (caché).
#   data/post_corpus/topicos_ia.json, el tópico de cada nota y si nombra la
#     IA en el título, sin texto.
#   data/post_corpus/topicos_ia_revision.txt, palabras clave, sitios y títulos
#     de cada tópico para nombrarlo. No se publica.
# =============================================================================
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limpieza import DICCIONARIO_IA, RAIZ, nombra_ia, raiz  # noqa: E402

ENTRADA = RAIZ / "data" / "post_corpus"
MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
SEMILLA = 42
MIN_NOTAS = 40
MIN_MUESTRAS = 10
PERCENTIL = 25

# Áreas en que se agrupan los tópicos, a mano, y cada tópico con
# (palabra clave que debe estar entre sus diez primeras, etiqueta, área)
AREAS = ["Salud", "Docencia y educación", "Universidad y ciencia", "Cultura y medios",
         "Fomento, empresas y empleo", "Agro, pesca, minería y energía", "Ciudades, transporte y riesgos",
         "Seguridad y justicia", "Gobierno, política de IA y Estado digital"]
ETIQUETAS = {
    0: ("pacientes", "Salud, medicina y hospitales", "Salud"),
    33: ("cerebro", "Neurociencia", "Salud"),
    1: ("enseñanza", "La IA en la docencia universitaria", "Docencia y educación"),
    10: ("pedagógico", "Escuelas y educación pública", "Docencia y educación"),
    23: ("formación docente", "Formación de profesores", "Docencia y educación"),
    24: ("computación", "Carreras de ingeniería e informática", "Docencia y educación"),
    37: ("cuarto medio", "Liceos y admisión (U. de Valparaíso)", "Docencia y educación"),
    8: ("educación superior", "Gobierno y cooperación universitaria", "Universidad y ciencia"),
    9: ("universitaria", "Encuentros y debates universitarios", "Universidad y ciencia"),
    26: ("adjudicación", "Concursos de investigación", "Universidad y ciencia"),
    35: ("innovación", "Proyectos de innovación universitaria", "Universidad y ciencia"),
    40: ("frontera", "Investigación y postgrado (UFRO, UBB)", "Universidad y ciencia"),
    16: ("pares", "Vida académica (U. de O'Higgins)", "Universidad y ciencia"),
    29: ("galardón", "Premios y nombramientos académicos", "Universidad y ciencia"),
    11: ("divulgación científica", "Congreso Futuro y divulgación", "Universidad y ciencia"),
    39: ("telescopios", "Astronomía", "Universidad y ciencia"),
    2: ("arte", "Artes, patrimonio y bibliotecas", "Cultura y medios"),
    28: ("televisión", "Televisión, radio y periodismo", "Cultura y medios"),
    6: ("emprendedores", "Innovación en empresas (CORFO)", "Fomento, empresas y empleo"),
    15: ("startups", "Startups y exportación de tecnología", "Fomento, empresas y empleo"),
    5: ("empleabilidad", "Capacitación y empleo", "Fomento, empresas y empleo"),
    12: ("mujeres", "Mujeres en ciencia y emprendimiento", "Fomento, empresas y empleo"),
    22: ("polo", "Desarrollo productivo regional", "Fomento, empresas y empleo"),
    18: ("turismo", "Turismo", "Fomento, empresas y empleo"),
    3: ("agricultura", "Agricultura y riego", "Agro, pesca, minería y energía"),
    20: ("pesquera", "Pesca, acuicultura y océano", "Agro, pesca, minería y energía"),
    31: ("minería", "Minería", "Agro, pesca, minería y energía"),
    36: ("energía", "Energía", "Agro, pesca, minería y energía"),
    34: ("smart city", "Ciudades inteligentes", "Ciudades, transporte y riesgos"),
    42: ("transporte público", "Transporte y movilidad", "Ciudades, transporte y riesgos"),
    32: ("incendios forestales", "Incendios forestales", "Ciudades, transporte y riesgos"),
    17: ("satelital", "Sismos, satélites y desastres", "Ciudades, transporte y riesgos"),
    4: ("televigilancia", "Seguridad pública y televigilancia", "Seguridad y justicia"),
    41: ("ciberseguridad", "Ciberseguridad", "Seguridad y justicia"),
    25: ("derecho", "Derecho y justicia", "Seguridad y justicia"),
    38: ("tribunal constitucional", "Tribunal Constitucional y cargos", "Seguridad y justicia"),
    13: ("cenia", "Política de IA: programas y ecosistema", "Gobierno, política de IA y Estado digital"),
    14: ("algoritmos", "Algoritmos éticos en el Estado", "Gobierno, política de IA y Estado digital"),
    19: ("gobierno digital", "Gobierno digital", "Gobierno, política de IA y Estado digital"),
    27: ("modernización", "Modernización y gestión pública", "Gobierno, política de IA y Estado digital"),
    30: ("cuenta pública", "Cuentas públicas y comisiones", "Gobierno, política de IA y Estado digital"),
    21: ("compras públicas", "Compras públicas y probidad", "Gobierno, política de IA y Estado digital"),
    7: ("canciller", "Diplomacia y agenda presidencial", "Gobierno, política de IA y Estado digital"),
}


class Fijo:
    """Reducción UMAP ya calculada, para que BERTopic no la repita."""

    def __init__(self, x):
        self.x = x

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        assert len(X) == len(self.x)
        return self.x


def texto_vector(x):
    titulo, _, cuerpo = x["texto"].partition("\n")
    return " ".join(((x["titulo"] or titulo).strip() + ". " + " ".join(cuerpo.split()[:100])).split())


def vectores(notas):
    ruta, claves = ENTRADA / "ia_vectores.npy", ENTRADA / "ia_vectores.json"
    ids = [f'{x["fuente"]}|{x["url"]}|{x["titulo"]}' for x in notas]
    if ruta.exists() and claves.exists() and json.loads(claves.read_text(encoding="utf-8")) == ids:
        return np.load(ruta)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODELO, device="cpu")
    m.max_seq_length = 128
    e = m.encode([texto_vector(x) for x in notas], batch_size=64, normalize_embeddings=True,
                 show_progress_bar=False).astype(np.float32)
    np.save(ruta, e)
    claves.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    return e


def reducir(emb):
    from umap import UMAP
    ruta = ENTRADA / "ia_umap.npy"
    if ruta.exists() and len(r := np.load(ruta)) == len(emb) and (ENTRADA / "ia_vectores.npy").stat().st_mtime \
            <= ruta.stat().st_mtime:
        return r
    r = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEMILLA).fit_transform(emb)
    np.save(ruta, r)
    return r


def modelar(notas, emb, min_notas=MIN_NOTAS, min_muestras=MIN_MUESTRAS, seleccion="eom"):
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer

    docs = [" ".join(sorted({raiz(t) for t in x["seq"] if t} - DICCIONARIO_IA)) for x in notas]
    vect = CountVectorizer(token_pattern=r"\S+", lowercase=False, min_df=5)
    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)
    modelo = BERTopic(language="multilingual", umap_model=Fijo(reducir(emb)),
                      hdbscan_model=HDBSCAN(min_cluster_size=min_notas, min_samples=min_muestras,
                                            cluster_selection_method=seleccion, prediction_data=True),
                      vectorizer_model=vect, ctfidf_model=ctfidf, top_n_words=40, calculate_probabilities=False)
    topicos = np.array(modelo.fit_transform(docs, emb)[0])

    # notas sin tópico: al más parecido si se le parecen tanto como las del propio tópico
    ids = sorted(t for t in set(topicos) if t >= 0)
    centros = np.vstack([emb[topicos == t].mean(0) for t in ids])
    centros /= np.linalg.norm(centros, axis=1, keepdims=True)
    dentro = topicos >= 0
    propia = (emb[dentro] * centros[np.searchsorted(ids, topicos[dentro])]).sum(1)
    umbral = float(np.percentile(propia, PERCENTIL))
    sim = emb[~dentro] @ centros.T
    final = topicos.copy()
    final[~dentro] = np.where(sim.max(1) >= umbral, np.array(ids)[sim.argmax(1)], -1)
    modelo.update_topics(docs, topics=final.tolist(), vectorizer_model=vect, ctfidf_model=ctfidf, top_n_words=40)
    return modelo, topicos, final, centros, ids, umbral


def palabras_clave(modelo, t, notas_t, mostrar, n=12):
    """Palabras clave del tópico que aparecen en notas de 3 sitios o más del tópico."""
    sitios = {}
    for x in notas_t:
        for r in {raiz(w) for w in x["seq"] if w}:
            sitios.setdefault(r, set()).add(x["fuente"])
    return [mostrar.get(r, r).replace("_", " ") for r, _ in modelo.get_topic(t) if len(sitios.get(r, ())) >= 3][:n]


def main():
    with open(ENTRADA / "texto.pkl", "rb") as fh:
        TX = pickle.load(fh)
    mostrar = TX["mostrar"]
    notas = TX["ia"]  # ordenadas por fuente, fecha, enlace y título en 03_texto.py
    emb = vectores(notas)
    modelo, hdb, final, centros, ids, umbral = modelar(notas, emb)
    print(f"{len(notas):,} notas, {len(ids)} tópicos; sin tópico {100 * (hdb == -1).mean():.1f}% "
          f"y {100 * (final == -1).mean():.1f}% tras reasignar (umbral {umbral:.3f})")

    topicos, revision = [], []
    for k, t in enumerate(ids):
        pos = np.flatnonzero(final == t)
        nt = [notas[i] for i in pos]
        clave = palabras_clave(modelo, t, nt, mostrar)
        cerca = pos[np.argsort(-(emb[pos] @ centros[k]))[:12]]
        sitios = Counter(x["fuente"] for x in nt).most_common(6)
        anios = Counter(x["anio"] for x in nt)
        revision.append(f"== {t} · {len(pos)} notas · {', '.join(clave)}\n"
                        f"   sitios: {'; '.join(f'{s} {n}' for s, n in sitios)}\n"
                        f"   años: {' '.join(f'{a}:{anios[a]}' for a in range(2018, 2027))}\n"
                        + "".join(f"   - {notas[i]['titulo'][:140]} ({notas[i]['fuente']}, {notas[i]['fecha']})\n"
                                  for i in cerca))
        assert t in ETIQUETAS, f"el tópico {t} no tiene etiqueta: {clave[:10]}"
        debe, etiqueta, area = ETIQUETAS[t]
        assert debe in clave[:10], f"el tópico {t} ya no tiene «{debe}» entre sus palabras clave: {clave[:10]}"
        topicos.append({"id": int(t), "etiqueta": etiqueta, "area": area, "palabras": clave, "notas": int(len(pos))})
    assert len(ids) == len(ETIQUETAS), "cambió el número de tópicos"
    (ENTRADA / "topicos_ia_revision.txt").write_text("\n".join(revision), encoding="utf-8")
    salida = {
        "modelo": MODELO, "min_notas": MIN_NOTAS, "percentil": PERCENTIL, "umbral": round(umbral, 4),
        "sin_topico_hdbscan": round(100 * float((hdb == -1).mean()), 1),
        "sin_topico": round(100 * float((final == -1).mean()), 1),
        "areas": AREAS, "topicos": topicos,
        "notas": [{"fuente": x["fuente"], "grupo": x["grupo"], "anio": x["anio"], "topico": int(t),
                   "titulo_ia": nombra_ia(x["titulo"] or "", x["texto"])}
                  for x, t in zip(notas, final)],
    }
    (ENTRADA / "topicos_ia.json").write_text(json.dumps(salida, ensure_ascii=False), encoding="utf-8")
    print("Revisión:", ENTRADA / "topicos_ia_revision.txt")


if __name__ == "__main__":
    main()
