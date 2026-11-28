# Setecientas mil notas

Qué publican 631 organismos del Estado de Chile en sus salas de prensa, cuándo empiezan a nombrar la inteligencia artificial y cómo cambió la forma en que escriben. Estadísticas generales del corpus, palabras que distinguen a cada tipo de organismo, cambios de vocabulario entre 2018-2022 y 2023-2026, y los tópicos de la prensa ministerial.

[Leer el análisis](https://alcatruz.github.io/prensa-estado-ia/)

El post está en `index.html` y se publica con GitHub Pages.

## Contenido

| Ruta | Qué es |
|---|---|
| `index.html` | El post, con gráficos interactivos (Plotly) |
| `python/01_corpus.py` | Recorre las notas de cada sitio: notas por año, largo, familias de términos (IA, algoritmos, transformación digital, datos personales, ciberseguridad) y palabras por tipo de organismo y por período |
| `python/02_vocabulario.py` | Frecuencia mensual de las palabras de redacción que más ganan peso, en total y por sitio |
| `python/03_datos.py` | Log-odds por tipo de organismo y entre períodos, y escribe `datos/datos.js` |
| `datos/datos.js` | Lo único que lee la página: agregados por tipo de organismo, año y trimestre, palabras distintivas y los tópicos de la prensa ministerial. No lleva el texto de las notas |

## Datos y decisiones

- Las notas vienen del repositorio [prensa-institucional](https://github.com/Alcatruz/prensa-institucional), que tiene los programas que recorren cada sala de prensa y el modelo de tópicos de los ministerios (`analisis/topicos_ministerios.py`). Los CSV de notas no se publican.
- Los scripts de `python/` se corren desde la raíz de ese proyecto, en orden, después de las etapas `preparar`, `embeber`, `modelar`, `analizar` y `explorador` del modelo de tópicos.
- Una nota nombra la IA si menciona inteligencia artificial, machine learning, deep learning, redes neuronales, ChatGPT, chatbots, aprendizaje automático o modelos de lenguaje, o la sigla IA en mayúsculas y sin puntos, salvo cuando abrevia influenza aviar, inseminación artificial o el Instituto de Astrofísica de la PUC.
- Las palabras que distinguen a un grupo o a un período se miden con log-odds y previa de Dirichlet informativa (Monroe, Colaresi y Quinn, 2008), sobre el número de notas en que aparece cada palabra.
- La comparación entre períodos usa solo los 182 sitios con archivo desde 2018 y al menos 100 notas en cada período.

## Referencia

Monroe, B. L., Colaresi, M. P. y Quinn, K. M. (2008). Fightin' words: Lexical feature selection and evaluation for identifying the content of political conflict. *Political Analysis, 16*(4), 372–403. https://doi.org/10.1093/pan/mpn018
