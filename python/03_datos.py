# =============================================================================
# 03_datos.py. Calcula los agregados del post y escribe datos/datos.js, lo
# único que lee la página.
#
# Se corre desde la RAÍZ del proyecto prensa_institucional/, después de
# 01_corpus.py, 02_vocabulario.py y de las etapas preparar, embeber, modelar, analizar y
# explorador de analisis/topicos_ministerios.py:
#   python ../prensa-estado-ia/python/03_datos.py
#
# LEE (solo lectura)
#   data/post_corpus/fuentes.json y palabras.pkl, de 01_corpus.py.
#   data/post_corpus/vocabulario.json, de 02_vocabulario.py.
#   data/topicos_ministerios/explorador/datos.json, los tópicos de la prensa
#     ministerial (BERTopic) con su peso por año y por ministerio.
#
# MEDIDAS
#   Por mil notas: notas del año que cumplen la condición sobre todas las
#   notas del año del grupo.
#   Palabras que distinguen a cada grupo: log-odds con previa de Dirichlet
#   informativa (Monroe, Colaresi y Quinn, 2008), del grupo frente al resto,
#   sobre el número de notas en que aparece cada palabra. La previa son los
#   conteos de todo el corpus, con alfa0 = 10.000. Para que no ganen los
#   nombres propios de un organismo, la palabra debe aparecer en al menos 1%
#   de las notas de un cuarto de las fuentes del grupo (y de 2 fuentes como
#   mínimo), y en al menos 0,5% de sus notas.
#   Palabras que ganan y pierden peso: el mismo log-odds, de 2023-2026 frente
#   a 2018-2022, con las fuentes que tienen archivo en los dos períodos. La
#   palabra debe aparecer en al menos 1% de las notas de 10 de esas fuentes en
#   el período en que es más frecuente, y en al menos 0,2% de sus notas.
#
# ESCRIBE
#   ../prensa-estado-ia/datos/datos.js
# =============================================================================
import json
import math
import pickle
from collections import Counter
from pathlib import Path

RAIZ = Path.cwd()
POST = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "data" / "post_corpus"
TOPICOS = RAIZ / "data" / "topicos_ministerios" / "explorador" / "datos.json"

DESDE, HASTA = 2010, 2026
ALFA0 = 10_000
# grupos del catálogo agrupados en seis para las figuras por año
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


def por_mil(a, b):
    return round(1000 * a / b, 2) if b else None


def log_odds(y_i, y_j, previa):
    """Log-odds con previa de Dirichlet informativa (Monroe, Colaresi y Quinn, 2008): z de cada palabra."""
    n_i, n_j, n_p = sum(y_i.values()), sum(y_j.values()), sum(previa.values())
    z = {}
    for w in set(y_i) | set(y_j):
        a = ALFA0 * previa[w] / n_p
        yi, yj = y_i.get(w, 0), y_j.get(w, 0)
        delta = math.log((yi + a) / (n_i + ALFA0 - yi - a)) - math.log((yj + a) / (n_j + ALFA0 - yj - a))
        z[w] = delta / math.sqrt(1 / (yi + a) + 1 / (yj + a))
    return z


def nombre(f):
    """Nombre legible de una fuente en las tablas."""
    e = f["etiqueta"]
    if f["grupo"] == "Ministerios y subsecretarías" and not e.startswith(("Ministerio", "Subsecretaría")):
        return "Ministerio del Interior" if e == "Interior" else "Ministerio de " + e
    return e


def main():
    F = json.loads((ENTRADA / "fuentes.json").read_text(encoding="utf-8"))
    with open(ENTRADA / "palabras.pkl", "rb") as fh:
        PK = pickle.load(fh)
    G, TM = PK["grupos"], PK["periodos"]
    anios = [str(a) for a in range(DESDE, HASTA + 1)]

    # ---------------- resumen y grupos ----------------
    ia = lambda f: sum(v for k, v in f["familias"].items() if k.startswith("ia|"))  # noqa: E731
    por_anio_total = Counter()
    for f in F:
        por_anio_total.update({a: n for a, n in f["por_anio"].items() if a != "s/f"})
    resumen = {
        "fuentes": len(F), "notas": sum(f["notas"] for f in F), "palabras": sum(f["palabras_total"] for f in F),
        "duplicadas": sum(f["duplicadas"] for f in F), "sin_fecha": sum(f["sin_fecha"] for f in F),
        "por_anio": {a: por_anio_total[a] for a in sorted(por_anio_total)},
        "antes_de_desde": sum(n for a, n in por_anio_total.items() if int(a) < DESDE),
        "ia": sum(ia(f) for f in F),
        "ia_titulo": sum(f["ia_titulo"] for f in F),
    }
    grupos = []
    for g, d in G.items():
        fs = [f for f in F if f["grupo"] == g]
        n_ia = sum(ia(f) for f in fs)
        grupos.append({"grupo": g, "categoria": CATEGORIA[g], "fuentes": len(fs), "notas": d["notas"],
                       "palabras": sum(f["palabras_total"] for f in fs), "p25": d["palabras_q"][0],
                       "mediana": d["palabras_q"][1], "p75": d["palabras_q"][2],
                       "ia": n_ia, "ia_por_mil": por_mil(n_ia, d["notas"])})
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
    serie = {
        "anios": [int(a) for a in anios],
        "notas": {c: [notas_anio[c][a] for a in anios] for c in CATEGORIAS},
        "familias": {k: [por_mil(fam_anio[k][a], total_anio[a]) for a in anios] for k in FAMILIAS},
        "familias_n": {k: [fam_anio[k][a] for a in anios] for k in FAMILIAS},
        "ia_categoria": {c: [por_mil(ia_cat[c][a], notas_anio[c][a]) if notas_anio[c][a] >= 200 else None
                             for a in anios] for c in CATEGORIAS},
        "ia_categoria_n": {c: [ia_cat[c][a] for a in anios] for c in CATEGORIAS},
        "notas_total": [total_anio[a] for a in anios],
    }
    sin_uni = Counter(); notas_sin_uni = Counter()
    for c in CATEGORIAS:
        if c != "Universidades estatales":
            sin_uni.update(ia_cat[c]); notas_sin_uni.update(notas_anio[c])
    serie["ia_sin_universidades"] = [por_mil(sin_uni[a], notas_sin_uni[a]) for a in anios]
    serie["ia_total"] = serie["familias"]["ia"]

    # primer año de archivo: el primero con al menos 20 notas
    def desde(f):
        a = sorted(int(x) for x, n in f["por_anio"].items() if x != "s/f" and n >= 20)
        return a[0] if a else None
    cobertura = Counter(desde(f) for f in F)

    instituciones = sorted(F, key=lambda f: -f["notas"])[:12]
    tabla_inst = [{"etiqueta": nombre(f), "grupo": f["grupo"], "notas": f["notas"], "desde": desde(f),
                   "mediana": f["mediana"]} for f in instituciones]
    con_ia = [f for f in F if f["notas"] >= 300]
    tabla_ia = sorted(({"etiqueta": nombre(f), "grupo": f["grupo"], "notas": f["notas"], "ia": ia(f),
                        "por_mil": por_mil(ia(f), f["notas"])} for f in con_ia), key=lambda x: -x["ia"])[:12]

    # ---------------- palabras que distinguen a cada grupo ----------------
    total = Counter()
    for d in G.values():
        total.update(d["df"])
    n_total = sum(total.values())
    distintivas = []
    for g, d in G.items():
        y_i, n_i = d["df"], sum(d["df"].values())
        n_j = n_total - n_i
        min_fuentes = 1 if d["n_fuentes"] == 1 else max(2, math.ceil(0.25 * d["n_fuentes"]))
        min_notas = 0.005 * d["notas"]
        puntajes = []
        for w, yi in y_i.items():
            if yi < min_notas or d["fuentes"][w] < min_fuentes:
                continue
            yj = total[w] - yi
            a = ALFA0 * total[w] / n_total
            delta = (math.log((yi + a) / (n_i + ALFA0 - yi - a)) - math.log((yj + a) / (n_j + ALFA0 - yj - a)))
            z = delta / math.sqrt(1 / (yi + a) + 1 / (yj + a))
            puntajes.append((z, w, yi))
        puntajes.sort(reverse=True)
        distintivas.append({"grupo": g, "palabras": [{"w": w, "z": round(z, 1), "pct": round(100 * yi / d["notas"], 1)}
                                                     for z, w, yi in puntajes[:12]]})
    # palabras que ganan y pierden peso entre 2018-2022 y 2023-2026
    ya, yr = TM["antes"]["df"], TM["reciente"]["df"]
    na, nr = TM["antes"]["notas"], TM["reciente"]["notas"]
    z = log_odds(yr, ya, yr + ya)

    def lista(signo, per, y, nn):
        sel = [(signo * v, w) for w, v in z.items()
               if signo * v > 0 and TM[per]["fuentes"][w] >= 10 and y.get(w, 0) >= 0.002 * nn]
        return [{"w": w, "z": round(signo * v, 1), "antes": round(100 * ya.get(w, 0) / na, 2),
                 "reciente": round(100 * yr.get(w, 0) / nr, 2)} for v, w in sorted(sel, reverse=True)[:15]]
    tiempo = {"fuentes": len(PK["fuentes_periodos"]), "notas_antes": na, "notas_reciente": nr,
              "suben": lista(1, "reciente", yr, nr), "bajan": lista(-1, "antes", ya, na)}

    orden = {g["grupo"]: i for i, g in enumerate(grupos)}
    distintivas.sort(key=lambda x: orden[x["grupo"]])

    # ---------------- tópicos de la prensa ministerial ----------------
    T = json.loads(TOPICOS.read_text(encoding="utf-8"))
    MIN = [m["nombre"] for m in T["ministerios"]]
    temas = [t for t in T["topicos"] if t["tipo"] == "tema"]

    def fila(t):
        return {"id": t["id"], "etiqueta": " · ".join(t["palabras"][:3]), "serie": t["serie"],
                "ministerio": MIN[t["ministerios"][0][0]], "notas": t["notas"], "antes": t["antes"],
                "reciente": t["reciente"], "pct_ia": t["pct_ia"]}
    es_digital = lambda t: (t["pct_ia"] >= 50 or t["palabras"][0].startswith("transformación digital")  # noqa: E731
                            or t["palabras"][0] == "digital")
    bloque_ia = sorted((t for t in temas if es_digital(t)), key=lambda t: -t["pct_ia"])
    suben = sorted((t for t in temas if t["reciente"] >= 2 and not es_digital(t)), key=lambda t: -t["razon"])[:12]
    bajan = sorted((t for t in temas if t["antes"] >= 2), key=lambda t: t["razon"])[:6]
    top_ia = max((t for t in T["topicos"] if t["notas"] >= 50), key=lambda t: t["ia"] / t["notas"])
    en_top = dict(map(tuple, T["ia_por_topico"])).get(top_ia["id"], 0)
    sin_top = dict(map(tuple, T["ia_por_topico"])).get(-1, 0)
    agenda = sorted(({"ministerio": m["nombre"], "agenda": m["agenda"], "notas": m["notas"]} for m in T["ministerios"]),
                    key=lambda x: -x["agenda"])
    topicos = {
        "anios": T["anios"], "notas": T["notas"], "notas_total": T["notas_total"], "n_topicos": len(T["topicos"]),
        "autoridad": sum(t["tipo"] == "autoridad" for t in T["topicos"]), "sin_topico": T["sin_topico"],
        "sin_topico_hdbscan": T["sin_topico_hdbscan"], "ministerios": len(MIN),
        "bloques": [{"titulo": "Inteligencia artificial y transformación digital", "filas": [fila(t) for t in bloque_ia]},
                    {"titulo": "Los que más crecen", "filas": [fila(t) for t in suben]},
                    {"titulo": "Los que más caen", "filas": [fila(t) for t in bajan]}],
        "ia_topico": fila(top_ia) | {"ia": top_ia["ia"], "en_topico_2014": en_top},
        "ia_notas_2014": sum(T["ia_por_anio"]), "ia_sin_topico": sin_top, "agenda": agenda,
        "ia_otros": [{"etiqueta": " · ".join(next(t for t in T["topicos"] if t["id"] == i)["palabras"][:3]), "notas": n}
                     for i, n in T["ia_por_topico"] if i not in (-1, top_ia["id"])][:6],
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
            na, nd = d.get("notas|antes", 0), d.get("notas|despues", 0)
            if na >= 50 and nd >= 50:
                pa, pd_ = d.get(f"{k}|antes", 0) / na, d.get(f"{k}|despues", 0) / nd
                sube += pd_ > pa
                baja += pd_ < pa
        return {"suben": sube, "bajan": baja}
    vocabulario = {
        "fuentes": V["fuentes"], "trimestres": [round(q + 0.125, 3) for q in trimestres],
        "etiquetas": [f"{int(q)}, {int(round((q - int(q)) * 4)) + 1}.º trimestre" for q in trimestres],
        "notas": [tri_n[q] for q in trimestres],
        "palabras": {k: [round(100 * tri_p[k][q] / tri_n[q], 1) for q in trimestres] for k in V["palabras"]},
        "consistencia": {k: consistencia(k) for k in V["palabras"]},
    }

    datos = {"resumen": resumen, "vocabulario": vocabulario, "grupos": grupos, "serie": serie, "cobertura": dict(cobertura),
             "instituciones": tabla_inst, "instituciones_ia": tabla_ia, "distintivas": distintivas, "tiempo": tiempo,
             "categorias": CATEGORIAS, "topicos": topicos}
    texto = json.dumps(datos, ensure_ascii=False, separators=(",", ":"))
    (POST / "datos").mkdir(exist_ok=True)
    (POST / "datos" / "datos.js").write_text("window.PRENSA = " + texto + ";\n", encoding="utf-8")
    print(f"datos.js: {len(texto) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
