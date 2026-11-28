# =============================================================================
# 05_datos.py. Calcula las medidas del post y escribe datos/datos.js, lo único
# que lee la página.
#
# Se corre desde la RAÍZ del proyecto prensa_institucional/, después de
# 01_corpus.py, 02_limpieza.py, 03_texto.py, 04_vocabulario.py y de las etapas
# preparar, embeber, modelar, analizar y explorador de
# analisis/topicos_ministerios.py:
#   python ../prensa-estado-ia/python/05_datos.py
#
# LEE (solo lectura)
#   data/post_corpus/fuentes.json, grupos.json, limpieza.json, texto.pkl y
#     vocabulario.json.
#   data/topicos_ministerios/explorador/datos.json, los tópicos de la prensa
#     ministerial (BERTopic).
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
#
# ESCRIBE
#   ../prensa-estado-ia/datos/datos.js
# =============================================================================
import json
import math
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limpieza import RAIZ, raiz  # noqa: E402

POST = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "data" / "post_corpus"
TOPICOS = RAIZ / "data" / "topicos_ministerios" / "explorador" / "datos.json"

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
# los términos del diccionario de IA no se listan entre los que acompañan a la IA
DICCIONARIO_IA = {raiz(t) for t in ("inteligencia_artificial", "inteligencia", "artificial", "chatgpt",
                                    "machine_learning", "deep_learning", "redes_neuronales", "chatbot", "chatbots",
                                    "aprendizaje_automático", "modelos_lenguaje", "lenguaje")}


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

    # ---------------- tópicos de la prensa ministerial ----------------
    T = json.loads(TOPICOS.read_text(encoding="utf-8"))
    MIN = [m["nombre"] for m in T["ministerios"]]
    temas = [t for t in T["topicos"] if t["tipo"] == "tema"]

    expresiones = {f"{a} {b}" for a, b, *_ in LIMPIEZA["expresiones"]}

    def etiqueta(palabras, n=3):
        """Primeras palabras clave que no repiten una palabra ya dicha ("dosis · dosis refuerzo"). Los pares de
        palabras solo entran si son una expresión del corpus ("salud mental"), no un par que el vectorizador
        arma al saltar vacías ("entregados departamento")."""
        usadas, salida = set(), []
        for p in palabras:
            ws = p.split()
            if set(ws) & usadas or len(set(ws)) < len(ws) or (len(ws) == 2 and p not in expresiones):
                continue
            salida.append(p)
            usadas |= set(ws)
            if len(salida) == n:
                break
        return " · ".join(salida)

    def fila(t):
        return {"id": t["id"], "etiqueta": etiqueta(t["palabras"]), "serie": t["serie"],
                "ministerio": MIN[t["ministerios"][0][0]], "notas": t["notas"], "antes": t["antes"],
                "reciente": t["reciente"], "pct_ia": t["pct_ia"]}
    es_digital = lambda t: (t["pct_ia"] >= 50 or t["palabras"][0].startswith("transformación digital")  # noqa: E731
                            or t["palabras"][0] == "digital")
    bloque_ia = sorted((t for t in temas if es_digital(t)), key=lambda t: -t["pct_ia"])
    suben = sorted((t for t in temas if t["reciente"] >= 2 and not es_digital(t)), key=lambda t: -t["razon"])[:12]
    bajan = sorted((t for t in temas if t["antes"] >= 2), key=lambda t: t["razon"])[:6]
    top_ia = max((t for t in T["topicos"] if t["notas"] >= 50), key=lambda t: t["ia"] / t["notas"])
    ia_top = dict(map(tuple, T["ia_por_topico"]))
    topicos = {
        "anios": T["anios"], "notas": T["notas"], "notas_total": T["notas_total"], "n_topicos": len(T["topicos"]),
        "autoridad": sum(t["tipo"] == "autoridad" for t in T["topicos"]), "sin_topico": T["sin_topico"],
        "ministerios": len(MIN),
        "bloques": [{"titulo": "Inteligencia artificial y transformación digital", "filas": [fila(t) for t in bloque_ia]},
                    {"titulo": "Los que más crecen", "filas": [fila(t) for t in suben]},
                    {"titulo": "Los que más caen", "filas": [fila(t) for t in bajan]}],
        "ia_topico": fila(top_ia) | {"ia": top_ia["ia"], "en_topico_2014": ia_top.get(top_ia["id"], 0)},
        "ia_notas_2014": sum(T["ia_por_anio"]), "ia_sin_topico": ia_top.get(-1, 0),
        "agenda": sorted(({"ministerio": m["nombre"], "agenda": m["agenda"], "notas": m["notas"]}
                          for m in T["ministerios"]), key=lambda x: -x["agenda"]),
    }

    datos = {"resumen": resumen, "grupos": grupos, "serie": serie, "cobertura": dict(cobertura),
             "instituciones": tabla_inst, "instituciones_ia": tabla_ia, "distintivas": distintivas, "tiempo": tiempo,
             "vocabulario": vocabulario, "ia_texto": ia_texto, "categorias": CATEGORIAS, "topicos": topicos}
    texto = json.dumps(datos, ensure_ascii=False, separators=(",", ":"))
    (POST / "datos").mkdir(exist_ok=True)
    (POST / "datos" / "datos.js").write_text("window.PRENSA = " + texto + ";\n", encoding="utf-8")
    print(f"datos.js: {len(texto) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
