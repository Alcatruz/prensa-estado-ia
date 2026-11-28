# =============================================================================
# 06_datos.py. Calcula las medidas del post y escribe datos/datos.js, lo único
# que lee la página.
#
# Se corre desde la RAÍZ del proyecto prensa_institucional/, después de
# 01_corpus.py a 05_topicos_ia.py:
#   python ../prensa-estado-ia/python/06_datos.py
#
# LEE (solo lectura)
#   data/post_corpus/fuentes.json, grupos.json, limpieza.json, texto.pkl,
#     vocabulario.json y topicos_ia.json.
#
# MEDIDAS
#   Por mil notas: notas del año que cumplen la condición sobre todas las
#   notas del año del grupo.
#   Keyness: log-odds con previa de Dirichlet informativa (Monroe, Colaresi y
#   Quinn, 2008) sobre el número de notas en que aparece cada término (raíz),
#   con la previa de todo lo comparado y alfa0 = 10.000. Se ordena por el z
#   del log-odds y se exige además que el término pase el valor crítico de G²
#   (10,83, p < 0,001) en la tabla de notas con y sin el término. Para que no
#   ganen los términos de un solo sitio, el término debe aparecer en al menos
#   1% de las notas de varios sitios (un cuarto de los del grupo, 10 en la
#   comparación entre períodos).
#   IA: notas que la nombran frente al resto del corpus; dentro de ellas,
#   2023-2026 frente a 2018-2022, y universidades frente al resto del Estado.
#   Red: coocurrencias, a menos de cinco términos de distancia (los huecos de
#   las vacías cuentan), entre los 40 términos que más distinguen a las notas
#   de IA. La fuerza de cada unión es el coseno: coocurrencias divididas por
#   la raíz del producto de las apariciones de los dos términos, para que no
#   dominen los más frecuentes. Se dibujan las 80 uniones más fuertes y la
#   posición se calcula con Kamada-Kawai sobre todos los pares, con distancia
#   inversa a la fuerza de la unión.
#   Concordancias: seis fragmentos alrededor de "inteligencia artificial", tres
#   de 2018-2022 y tres de 2024-2026, al azar con semilla fija, de tipos de
#   organismo distintos.
#   Tópicos de las notas de IA (05_topicos_ia.py): por tópico y por área,
#   notas, parte que viene de universidades estatales, porcentaje con la IA
#   en el título, organismos que más publican y peso en las notas de IA de
#   cada período (todas las notas y solo los 182 sitios con archivo en los dos).
#   Marco: cuántos sitios nombran la IA y cuánto se concentra; porcentaje de
#   las notas de IA que usa palabras de promesa y de riesgo (en el título y el
#   texto limpio, con expresiones regulares); expresiones con que se enmarca la
#   IA en el Estado, por mil notas del año; y notas cuyo título anuncia o
#   reseña un evento, entre las de IA y en todo el corpus.
#
# ESCRIBE
#   ../prensa-estado-ia/datos/datos.js
# =============================================================================
import json
import math
import pickle
import random
import re
import sys
from collections import Counter
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limpieza import DICCIONARIO_IA, RAIZ, raiz  # noqa: E402

POST = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "data" / "post_corpus"

DESDE, HASTA = 2010, 2026
ALFA0 = 10_000
CRITICO = 10.83
SEMILLA = 20261128
CATEGORIA = {
    "Ministerios y subsecretarías": "Ministerios y Presidencia", "Presidencia": "Ministerios y Presidencia",
    "Servicios públicos": "Servicios públicos", "Salud": "Servicios públicos", "Educación pública": "Servicios públicos",
    "Educación superior estatal": "Universidades estatales",
    "Municipios": "Municipios",
    "Gobiernos regionales y delegaciones": "Gobiernos regionales y delegaciones",
    "Organismos autónomos y otros": "Autónomos, FF.AA. y empresas", "Fuerzas Armadas": "Autónomos, FF.AA. y empresas",
    "Empresas públicas": "Autónomos, FF.AA. y empresas",
}
CATEGORIAS = ["Ministerios y Presidencia", "Servicios públicos", "Universidades estatales", "Municipios",
              "Gobiernos regionales y delegaciones", "Autónomos, FF.AA. y empresas"]
FAMILIAS = ["ia", "algoritmos", "transformacion_digital", "datos_personales", "ciberseguridad"]
MARCO = ["cuarta_revolucion", "valor_publico", "capacidades_estatales", "gobernanza", "sesgo_algoritmico",
         "ia_en_el_estado"]
PROMESA = {"desafío": r"\bdesaf[ií]os?\b", "innovación": r"\binnova\w*", "oportunidad": r"\boportunidad(?:es)?\b",
           "transformación": r"\btransforma\w*", "futuro": r"\bfuturos?\b", "eficiencia": r"\beficien\w*"}
RIESGO = {"riesgo": r"\briesgos?\b", "ética": r"\b[eé]tic[ao]s?\b", "regulación": r"\bregulaci[oó]n\b|\bregulatori\w*",
          "privacidad o datos personales": r"\bprivacidad\b|\bdatos\s+personales\b", "sesgo": r"\bsesg\w*",
          "discriminación": r"\bdiscrimin\w*", "desigualdad o exclusión": r"\bdesigualdad\w*|\bexclusi[oó]n\b"}
DANOS = ["privacidad o datos personales", "sesgo", "discriminación", "desigualdad o exclusión"]
TRAMOS = ["Ninguna", "1 a 9", "10 a 99", "100 o más"]


def por_mil(a, b):
    return round(1000 * a / b, 2) if b else None


def g2(a, n1, b, n2):
    """G² de la tabla 2x2: notas con y sin el término en cada lado."""
    tot = n1 + n2
    obs = [(a, n1, a + b), (n1 - a, n1, tot - a - b), (b, n2, a + b), (n2 - b, n2, tot - a - b)]
    return 2 * sum(o * math.log(o / (fila * col / tot)) for o, fila, col in obs if o > 0)


def keyness(y_i, n_i, y_j, n_j, candidatos=None):
    """{término: (z del log-odds, G²)} de i frente a j, con notas con el término (y) y notas totales (n)."""
    previa = y_i + y_j
    s_i, s_j, s_p = sum(y_i.values()), sum(y_j.values()), sum(previa.values())
    salida = {}
    for w in candidatos if candidatos is not None else previa:
        a = ALFA0 * previa[w] / s_p
        if a <= 0:
            continue
        yi, yj = y_i.get(w, 0), y_j.get(w, 0)
        delta = math.log((yi + a) / (s_i + ALFA0 - yi - a)) - math.log((yj + a) / (s_j + ALFA0 - yj - a))
        salida[w] = (delta / math.sqrt(1 / (yi + a) + 1 / (yj + a)), g2(yi, n_i, yj, n_j))
    return salida


def nombre(f):
    """Nombre legible de una fuente en las tablas."""
    e = f["etiqueta"]
    if f["grupo"] == "Ministerios y subsecretarías" and not e.startswith(("Ministerio", "Subsecretaría")):
        return "Ministerio del Interior" if e == "Interior" else "Ministerio de " + e
    return e


def main():
    F = json.loads((ENTRADA / "fuentes.json").read_text(encoding="utf-8"))
    GQ = json.loads((ENTRADA / "grupos.json").read_text(encoding="utf-8"))
    LIMPIEZA = json.loads((ENTRADA / "limpieza.json").read_text(encoding="utf-8"))
    with open(ENTRADA / "texto.pkl", "rb") as fh:
        TX = pickle.load(fh)
    G, TM, MOSTRAR = TX["grupos"], TX["periodos"], TX["mostrar"]
    ver = lambda r: MOSTRAR.get(r, r).replace("_", " ")  # noqa: E731
    anios = [str(a) for a in range(DESDE, HASTA + 1)]

    # ---------------- resumen y grupos ----------------
    ia = lambda f: sum(v for k, v in f["familias"].items() if k.startswith("ia|"))  # noqa: E731
    por_anio_total = Counter()
    for f in F:
        por_anio_total.update({a: n for a, n in f["por_anio"].items() if a != "s/f"})
    resumen = {
        "fuentes": len(F), "notas": sum(f["notas"] for f in F), "palabras": sum(f["palabras_total"] for f in F),
        "duplicadas": sum(f["duplicadas"] for f in F), "sin_fecha": sum(f["sin_fecha"] for f in F),
        "antes_de_desde": sum(n for a, n in por_anio_total.items() if int(a) < DESDE),
        "ia": sum(ia(f) for f in F), "ia_titulo": sum(f["ia_titulo"] for f in F),
        "lineas_quitadas": TX["lineas_quitadas"], "propios": len(LIMPIEZA["propios"]),
        "expresiones": len(LIMPIEZA["expresiones"]),
        "ejemplos_expresiones": [f"{a} {b}" for a, b, *_ in LIMPIEZA["expresiones"][:40]],
    }
    grupos = []
    for g, q in GQ.items():
        fs = [f for f in F if f["grupo"] == g]
        n_ia = sum(ia(f) for f in fs)
        grupos.append({"grupo": g, "categoria": CATEGORIA[g], "fuentes": len(fs), "notas": q["notas"],
                       "palabras": sum(f["palabras_total"] for f in fs), "p25": q["palabras_q"][0],
                       "mediana": q["palabras_q"][1], "p75": q["palabras_q"][2],
                       "ia": n_ia, "ia_por_mil": por_mil(n_ia, q["notas"])})
    grupos.sort(key=lambda g: -g["notas"])

    # ---------------- notas por año y familias ----------------
    notas_anio = {c: Counter() for c in CATEGORIAS}
    fam_anio = {k: Counter() for k in FAMILIAS}
    ia_cat = {c: Counter() for c in CATEGORIAS}
    for f in F:
        c = CATEGORIA[f["grupo"]]
        notas_anio[c].update(f["por_anio"])
        for k, v in f["familias"].items():
            fam, a = k.split("|")
            fam_anio[fam][a] += v
            if fam == "ia":
                ia_cat[c][a] += v
    total_anio = Counter()
    for c in CATEGORIAS:
        total_anio.update(notas_anio[c])
    sin_uni, notas_sin_uni = Counter(), Counter()
    for c in CATEGORIAS:
        if c != "Universidades estatales":
            sin_uni.update(ia_cat[c])
            notas_sin_uni.update(notas_anio[c])
    serie = {
        "anios": [int(a) for a in anios],
        "notas": {c: [notas_anio[c][a] for a in anios] for c in CATEGORIAS},
        "familias": {k: [por_mil(fam_anio[k][a], total_anio[a]) for a in anios] for k in FAMILIAS},
        "familias_n": {k: [fam_anio[k][a] for a in anios] for k in FAMILIAS},
        "ia_categoria": {c: [por_mil(ia_cat[c][a], notas_anio[c][a]) if notas_anio[c][a] >= 200 else None
                             for a in anios] for c in CATEGORIAS},
        "ia_categoria_n": {c: [ia_cat[c][a] for a in anios] for c in CATEGORIAS},
        "ia_sin_universidades": [por_mil(sin_uni[a], notas_sin_uni[a]) for a in anios],
        "notas_total": [total_anio[a] for a in anios],
    }

    def desde(f):
        a = sorted(int(x) for x, n in f["por_anio"].items() if x != "s/f" and n >= 20)
        return a[0] if a else None
    cobertura = Counter(desde(f) for f in F)
    tabla_inst = [{"etiqueta": nombre(f), "grupo": f["grupo"], "notas": f["notas"], "desde": desde(f),
                   "mediana": f["mediana"]} for f in sorted(F, key=lambda f: -f["notas"])[:12]]
    tabla_ia = sorted(({"etiqueta": nombre(f), "grupo": f["grupo"], "notas": f["notas"], "ia": ia(f),
                        "por_mil": por_mil(ia(f), f["notas"])} for f in F if f["notas"] >= 300),
                      key=lambda x: -x["ia"])[:12]

    # ---------------- términos que distinguen a cada tipo de organismo ----------------
    total = Counter()
    for d in G.values():
        total.update(d["df"])
    n_total = sum(d["notas"] for d in G.values())
    distintivas = []
    for g, d in G.items():
        min_fuentes = 1 if d["n_fuentes"] == 1 else max(2, math.ceil(0.25 * d["n_fuentes"]))
        cand = [w for w, c in d["df"].items() if c >= 0.005 * d["notas"] and d["fuentes"][w] >= min_fuentes]
        k = keyness(d["df"], d["notas"], total - d["df"], n_total - d["notas"], cand)
        top = sorted(((z, w) for w, (z, gg) in k.items() if z > 0 and gg >= CRITICO), reverse=True)[:12]
        distintivas.append({"grupo": g, "palabras": [{"w": ver(w), "z": round(z, 1),
                                                      "pct": round(100 * d["df"][w] / d["notas"], 1)} for z, w in top]})
    orden = {g["grupo"]: i for i, g in enumerate(grupos)}
    distintivas.sort(key=lambda x: orden[x["grupo"]])

    # ---------------- términos que ganan y pierden peso ----------------
    ya, yr, na, nr = TM["antes"]["df"], TM["reciente"]["df"], TM["antes"]["notas"], TM["reciente"]["notas"]
    cand = {w for w in ya | yr if (TM["reciente"]["fuentes"][w] >= 10 and yr[w] >= 0.002 * nr)
            or (TM["antes"]["fuentes"][w] >= 10 and ya[w] >= 0.002 * na)}
    kt = keyness(yr, nr, ya, na, cand)

    def lista(signo, per, y, nn):
        sel = [(signo * z, w) for w, (z, gg) in kt.items()
               if signo * z > 0 and gg >= CRITICO and TM[per]["fuentes"][w] >= 10 and y[w] >= 0.002 * nn]
        return [{"w": ver(w), "z": round(signo * z, 1), "antes": round(100 * ya[w] / na, 2),
                 "reciente": round(100 * yr[w] / nr, 2)} for z, w in sorted(sel, reverse=True)[:15]]
    tiempo = {"fuentes": len(TX["fuentes_periodos"]), "notas_antes": na, "notas_reciente": nr,
              "suben": lista(1, "reciente", yr, nr), "bajan": lista(-1, "antes", ya, na)}

    # ---------------- de qué se habla cuando se habla de IA ----------------
    notas_ia = TX["ia"]
    for x in notas_ia:
        x["raices"] = {raiz(t) for t in x["seq"] if t} - DICCIONARIO_IA
    y_ia, fuentes_ia = Counter(), {}
    for x in notas_ia:
        y_ia.update(x["raices"])
        for r in x["raices"]:
            fuentes_ia.setdefault(r, set()).add(x["fuente"])
    n_ia = len(notas_ia)
    cand = [w for w, c in y_ia.items() if c >= 40 and len(fuentes_ia[w]) >= 10]
    k_ia = keyness(y_ia, n_ia, total - y_ia, n_total - n_ia, cand)
    acompanan = [w for z, w in sorted(((z, w) for w, (z, gg) in k_ia.items() if z > 0 and gg >= CRITICO),
                                      reverse=True)[:40]]

    def comparar(f1, f2, n_top=12, min_df=15, min_fuentes=5):
        s1 = [x for x in notas_ia if f1(x)]
        s2 = [x for x in notas_ia if f2(x)]
        y1, y2, fu = Counter(), Counter(), {}
        for x in s1:
            y1.update(x["raices"])
        for x in s2:
            y2.update(x["raices"])
        for x in s1 + s2:
            for r in x["raices"]:
                fu.setdefault(r, set()).add(x["fuente"])
        cand = [w for w in y1 | y2 if (y1[w] >= min_df or y2[w] >= min_df) and len(fu[w]) >= min_fuentes]
        k = keyness(y1, len(s1), y2, len(s2), cand)

        def top(signo):
            sel = sorted(((signo * z, w) for w, (z, gg) in k.items() if signo * z > 0 and gg >= CRITICO), reverse=True)
            return [{"w": ver(w), "z": round(z, 1), "pct1": round(100 * y1[w] / len(s1), 1),
                     "pct2": round(100 * y2[w] / len(s2), 1)} for z, w in sel[:n_top]]
        return {"n1": len(s1), "n2": len(s2), "primero": top(1), "segundo": top(-1)}, k

    ia_tiempo, z_t = comparar(lambda x: x["anio"] in range(2023, 2027), lambda x: x["anio"] in range(2018, 2023))
    ia_uni, _ = comparar(lambda x: x["grupo"] == "Educación superior estatal",
                         lambda x: x["grupo"] != "Educación superior estatal" and (x["anio"] or 0) >= 2018)

    # red de coocurrencias entre los términos que acompañan a la IA
    nodos = set(acompanan)
    pares, apariciones = Counter(), Counter()
    for x in notas_ia:
        pos = [(i, raiz(t)) for i, t in enumerate(x["seq"]) if t and raiz(t) in nodos]
        apariciones.update(r for _, r in pos)
        for j, (i, a) in enumerate(pos):
            for i2, b in pos[j + 1:]:
                if i2 - i > 5:
                    break
                if a != b:
                    pares[tuple(sorted((a, b)))] += 1
    coseno = {par: c / math.sqrt(apariciones[par[0]] * apariciones[par[1]]) for par, c in pares.items()}
    tope = max(coseno.values())
    aristas = sorted(coseno.items(), key=lambda kv: -kv[1])[:80]
    red = nx.Graph()
    lista_nodos = sorted(nodos)
    for i, a in enumerate(lista_nodos):
        for b in lista_nodos[i + 1:]:
            fuerza = coseno.get(tuple(sorted((a, b))), 0) / tope
            red.add_edge(a, b, dist=1 / (0.08 + fuerza))
    xy = nx.kamada_kawai_layout(red, weight="dist")
    xs, ys = [p[0] for p in xy.values()], [p[1] for p in xy.values()]
    esc = lambda v, lo, hi: round((v - lo) / (hi - lo), 4) if hi > lo else 0.5  # noqa: E731
    red_datos = {
        "nodos": [{"w": ver(w), "x": esc(xy[w][0], min(xs), max(xs)), "y": esc(xy[w][1], min(ys), max(ys)),
                   "notas": y_ia[w], "pct": round(100 * y_ia[w] / n_ia, 1),
                   "tiempo": ("reciente" if z_t.get(w, (0, 0))[0] >= 2 else "antes" if z_t.get(w, (0, 0))[0] <= -2
                              else "ambos")} for w in acompanan],
        "aristas": [{"a": ver(a), "b": ver(b), "w": round(w, 4), "n": pares[(a, b)]} for (a, b), w in aristas],
    }

    # concordancias
    random.seed(SEMILLA)
    def legible(t):
        """Sin texto en mayúsculas y con pocas palabras con mayúscula inicial (nombres de personas)."""
        ws = [w for w in t.split() if w[:1].isalpha()]
        return bool(ws) and sum(w.isupper() and len(w) > 2 for w in ws) <= 1 \
            and sum(w[0].isupper() for w in ws[1:]) / len(ws) <= 0.08
    candidatas = [x for x in notas_ia if x["fragmento"] and 180 <= len(x["fragmento"]) <= 420
                  and legible(x["fragmento"])]

    def elegir(filtro, n):
        pool = [x for x in candidatas if filtro(x)]
        random.shuffle(pool)
        sel, usados = [], set()
        for x in pool:
            if x["grupo"] in usados:
                continue
            sel.append({"fuente": nombre({"etiqueta": x["fuente"], "grupo": x["grupo"]}), "grupo": x["grupo"],
                        "fecha": x["fecha"], "texto": x["fragmento"]})
            usados.add(x["grupo"])
            if len(sel) == n:
                break
        return sorted(sel, key=lambda s: s["fecha"])
    concordancias = elegir(lambda x: x["anio"] in range(2018, 2023), 3) + \
        elegir(lambda x: x["anio"] in range(2024, 2027), 3)
    ia_texto = {
        "notas": n_ia,
        "acompanan": [{"w": ver(w), "z": round(k_ia[w][0], 1), "pct": round(100 * y_ia[w] / n_ia, 1),
                       "pct_resto": round(100 * (total[w] - y_ia[w]) / (n_total - n_ia), 2)} for w in acompanan[:20]],
        "tiempo": ia_tiempo, "universidades": ia_uni, "red": red_datos, "concordancias": concordancias,
    }

    # ---------------- vocabulario por trimestre ----------------
    V = json.loads((ENTRADA / "vocabulario.json").read_text(encoding="utf-8"))
    tri_n, tri_p = Counter(), {k: Counter() for k in V["palabras"]}
    for i, m in enumerate(V["meses"]):
        a, mm = m.split("-")
        q = int(a) + (int(mm) - 1) // 3 / 4
        tri_n[q] += V["notas"][i]
        for k, serie_k in V["palabras"].items():
            tri_p[k][q] += serie_k[i]
    trimestres = sorted(tri_n)

    def consistencia(k):
        sube = baja = 0
        for d in V["por_fuente"].values():
            n1, n2 = d.get("notas|antes", 0), d.get("notas|despues", 0)
            if n1 >= 50 and n2 >= 50:
                p1, p2 = d.get(f"{k}|antes", 0) / n1, d.get(f"{k}|despues", 0) / n2
                sube += p2 > p1
                baja += p2 < p1
        return {"suben": sube, "bajan": baja}
    vocabulario = {
        "fuentes": V["fuentes"], "trimestres": [round(q + 0.125, 3) for q in trimestres],
        "etiquetas": [f"{int(q)}, {int(round((q - int(q)) * 4)) + 1}.º trimestre" for q in trimestres],
        "notas": [tri_n[q] for q in trimestres],
        "palabras": {k: [round(100 * tri_p[k][q] / tri_n[q], 1) for q in trimestres] for k in V["palabras"]},
        "consistencia": {k: consistencia(k) for k in V["palabras"]},
    }

    # ---------------- tópicos de las notas que nombran la IA ----------------
    TI = json.loads((ENTRADA / "topicos_ia.json").read_text(encoding="utf-8"))
    NT = TI["notas"]
    assert len(NT) == n_ia
    UNI = "Educación superior estatal"
    nombres = {f["etiqueta"]: nombre(f) for f in F}
    archivos = set(TX["fuentes_periodos"])
    en_periodos = {f["etiqueta"] for f in F if f["archivo"] in archivos}

    def periodo(x):
        a = x["anio"] or 0
        return "antes" if 2018 <= a <= 2022 else "reciente" if 2023 <= a <= 2026 else None
    n_per = Counter(periodo(x) for x in NT)
    n_182 = Counter(periodo(x) for x in NT if x["fuente"] in en_periodos)

    def medir(g):
        c = Counter(periodo(x) for x in g)
        c182 = Counter(periodo(x) for x in g if x["fuente"] in en_periodos)
        pct = lambda a, b: round(100 * a / b, 1)  # noqa: E731
        return {"notas": len(g), "universidades": sum(x["grupo"] == UNI for x in g),
                "titulo": pct(sum(x["titulo_ia"] for x in g), len(g)),
                "antes": pct(c["antes"], n_per["antes"]), "reciente": pct(c["reciente"], n_per["reciente"]),
                "antes_182": pct(c182["antes"], n_182["antes"]), "reciente_182": pct(c182["reciente"], n_182["reciente"]),
                "fuentes": [nombres.get(f, f) for f, _ in Counter(x["fuente"] for x in g).most_common(3)]}
    por_topico = {}
    for x in NT:
        por_topico.setdefault(x["topico"], []).append(x)
    areas = []
    for a in TI["areas"]:
        ts = sorted((t for t in TI["topicos"] if t["area"] == a), key=lambda t: -t["notas"])
        areas.append({"area": a, **medir([x for t in ts for x in por_topico[t["id"]]]),
                      "topicos": [{"etiqueta": t["etiqueta"], "palabras": t["palabras"][:6], **medir(por_topico[t["id"]])}
                                  for t in ts]})
    areas.sort(key=lambda a: -a["notas"])
    topicos_ia = {
        "notas": len(NT), "n_topicos": len(TI["topicos"]), "sin_topico": TI["sin_topico"],
        "sin_topico_hdbscan": TI["sin_topico_hdbscan"], "n_antes": n_per["antes"], "n_reciente": n_per["reciente"],
        "n_antes_182": n_182["antes"], "n_reciente_182": n_182["reciente"],
        "universidades": sum(x["grupo"] == UNI for x in NT),
        "titulo": round(100 * sum(x["titulo_ia"] for x in NT) / len(NT), 1),
        "areas": areas, "sin": medir(por_topico.get(-1, [])),
    }

    # ---------------- el marco ----------------
    # cuántos sitios nombran la IA y cuánto se concentra
    tramo = lambda n: 0 if n == 0 else 1 if n < 10 else 2 if n < 100 else 3  # noqa: E731
    por_sitio = sorted(F, key=lambda f: -ia(f))
    islas_cat = {c: [0] * 4 for c in CATEGORIAS}
    notas_tramo = [0] * 4
    for f in F:
        islas_cat[CATEGORIA[f["grupo"]]][tramo(ia(f))] += 1
        notas_tramo[tramo(ia(f))] += ia(f)
    tot_ia = resumen["ia"]
    islas = {
        "tramos": TRAMOS, "categorias": islas_cat, "notas_tramo": notas_tramo,
        "primero": {"etiqueta": nombre(por_sitio[0]), "ia": ia(por_sitio[0]),
                    "pct": round(100 * ia(por_sitio[0]) / tot_ia, 1)},
        "top10_pct": round(100 * sum(ia(f) for f in por_sitio[:10]) / tot_ia, 1),
        "top10_universidades": sum(f["grupo"] == UNI for f in por_sitio[:10]),
        "sin_ia": sum(ia(f) == 0 for f in F),
        "sin_ia_municipios": sum(ia(f) == 0 for f in F if f["grupo"] == "Municipios"),
        "municipios": sum(f["grupo"] == "Municipios" for f in F),
        "cien_o_mas": sum(ia(f) >= 100 for f in F),
    }

    # palabras de promesa y de riesgo en las notas de IA
    rx = {k: re.compile(v, re.I) for k, v in {**PROMESA, **RIESGO}.items()}
    lados = {"todas": lambda x: True, "universidades": lambda x: x["grupo"] == UNI,
             "resto": lambda x: x["grupo"] != UNI, "antes": lambda x: periodo(x) == "antes",
             "reciente": lambda x: periodo(x) == "reciente"}
    usa = []
    for x in notas_ia:
        t = f"{x['titulo']}\n{x['texto']}"
        usa.append({k for k, r in rx.items() if r.search(t)})
    n_lado = {l: sum(f(x) for x in notas_ia) for l, f in lados.items()}
    pct_lado = lambda cond, l: round(100 * sum(cond(u) and lados[l](x) for x, u in zip(notas_ia, usa)) / n_lado[l], 1)  # noqa: E731,E501
    palabras_marco = {
        "notas": n_lado,
        "promesa": [{"w": k, **{l: pct_lado(lambda u, k=k: k in u, l) for l in lados}} for k in PROMESA],
        "riesgo": [{"w": k, **{l: pct_lado(lambda u, k=k: k in u, l) for l in lados}} for k in RIESGO],
        "alguna_promesa": {l: pct_lado(lambda u: bool(u & PROMESA.keys()), l) for l in lados},
        "algun_riesgo": {l: pct_lado(lambda u: bool(u & RIESGO.keys()), l) for l in lados},
        "algun_dano": {l: pct_lado(lambda u: bool(u & set(DANOS)), l) for l in lados},
    }
    # en las notas sobre televigilancia, que es donde el Estado anuncia que usa la IA
    tv = next(t for t in TI["topicos"] if t["etiqueta"] == "Seguridad pública y televigilancia")
    sel = [(x, u) for x, t, u in zip(notas_ia, NT, usa) if t["topico"] == tv["id"]]
    palabras_marco["televigilancia"] = {
        "notas": len(sel), "universidades": sum(x["grupo"] == UNI for x, _ in sel),
        "dano": sum(bool(u & set(DANOS)) for _, u in sel),
        "privacidad": sum("privacidad o datos personales" in u for _, u in sel),
        "riesgo": sum(bool(u & RIESGO.keys()) for _, u in sel),
        "por_anio": dict(sorted(Counter(x["anio"] for x, _ in sel if x["anio"]).items())),
        "fuentes": [nombres.get(f, f) for f, _ in Counter(x["fuente"] for x, _ in sel).most_common(6)],
        "grupos": Counter(x["grupo"] for x, _ in sel).most_common(),
    }

    # expresiones del marco por año, y eventos
    m_anio = {k: Counter() for k in MARCO + ["evento"]}
    m_ia, m_uni, m_fuente = Counter(), Counter(), {k: Counter() for k in MARCO}
    for f in F:
        for k, v in f.get("marco", {}).items():
            partes = k.split("|")
            if len(partes) == 3:
                m_ia[partes[0]] += v
                continue
            m_anio[partes[0]][partes[1]] += v
            if partes[0] in m_fuente:
                m_fuente[partes[0]][nombre(f)] += v
                if f["grupo"] == UNI:
                    m_uni[partes[0]] += v
    anios_marco = [str(a) for a in range(2016, HASTA + 1)]
    expresiones = {k: {"por_mil": [por_mil(m_anio[k][a], total_anio[a]) for a in anios_marco],
                       "n": [m_anio[k][a] for a in anios_marco], "total": sum(m_anio[k].values()),
                       "con_ia": m_ia[k], "universidades": m_uni[k],
                       "fuentes": [e for e, _ in m_fuente[k].most_common(4)]} for k in MARCO}
    desde_2018 = [str(a) for a in range(2018, HASTA + 1)]
    ev_ia = sum(v for f in F for k, v in f.get("marco", {}).items()
                if k.startswith("evento|") and k.endswith("|ia") and k.split("|")[1] in desde_2018)
    ia_2018 = sum(fam_anio["ia"][a] for a in desde_2018)
    eventos = {"ia": ev_ia, "ia_notas": ia_2018, "ia_pct": round(100 * ev_ia / ia_2018, 1),
               "todas": sum(m_anio["evento"][a] for a in desde_2018),
               "todas_notas": sum(total_anio[a] for a in desde_2018)}
    eventos["todas_pct"] = round(100 * eventos["todas"] / eventos["todas_notas"], 1)
    marco = {"islas": islas, "palabras": palabras_marco, "anios": [int(a) for a in anios_marco],
             "expresiones": expresiones, "eventos": eventos}

    datos = {"resumen": resumen, "grupos": grupos, "serie": serie, "cobertura": dict(cobertura),
             "instituciones": tabla_inst, "instituciones_ia": tabla_ia, "distintivas": distintivas, "tiempo": tiempo,
             "vocabulario": vocabulario, "ia_texto": ia_texto, "categorias": CATEGORIAS, "topicos_ia": topicos_ia,
             "marco": marco}
    texto = json.dumps(datos, ensure_ascii=False, separators=(",", ":"))
    (POST / "datos").mkdir(exist_ok=True)
    (POST / "datos" / "datos.js").write_text("window.PRENSA = " + texto + ";\n", encoding="utf-8")
    print(f"datos.js: {len(texto) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
