# Setecientas mil notas

Qué publican 631 organismos del Estado de Chile en sus salas de prensa, cuándo empiezan a nombrar la inteligencia artificial, con qué palabras la nombran y cómo cambió la forma en que escriben. Estadísticas generales del corpus, términos que distinguen a cada tipo de organismo, cambios de vocabulario entre 2018-2022 y 2023-2026, la red de términos que acompaña a la IA y los tópicos de la prensa ministerial.

[Leer el análisis](https://alcatruz.github.io/prensa-estado-ia/)

El post está en `index.html` y se publica con GitHub Pages.

## Contenido

| Ruta | Qué es |
|---|---|
| `index.html` | El post, con gráficos interactivos (Plotly) |
| `python/limpieza.py` | Reglas de limpieza que comparten los scripts: HTML, CSS, enlaces, términos, raíces |
| `python/01_corpus.py` | Recorre las notas de cada sitio: notas por año, largo y familias de términos (IA, algoritmos, transformación digital, datos personales, ciberseguridad) |
| `python/02_limpieza.py` | Aprende de una muestra qué palabras son nombres propios (por su mayúscula a mitad de oración) y qué pares de palabras forman una expresión (información mutua) |
| `python/03_texto.py` | Limpia todas las notas (líneas repetidas en un sitio, HTML, nombres propios, expresiones, raíces) y cuenta sus términos por tipo de organismo y por período; guarda aparte las notas que nombran la IA |
| `python/04_vocabulario.py` | Frecuencia mensual de los giros de redacción que más ganan peso, en total y por sitio |
| `python/05_datos.py` | Keyness (log-odds y G²), red de coocurrencias, concordancias y tópicos, y escribe `datos/datos.js` |
| `datos/datos.js` | Lo único que lee la página: agregados por tipo de organismo, año y trimestre, términos distintivos, la red y seis fragmentos breves de notas públicas. No lleva el texto de las notas |

## Datos y decisiones

- Las notas vienen del repositorio [prensa-institucional](https://github.com/Alcatruz/prensa-institucional), que tiene los programas que recorren cada sala de prensa y el modelo de tópicos de los ministerios (`analisis/topicos_ministerios.py`). Los CSV de notas no se publican.
- Los scripts de `python/` se corren desde la raíz de ese proyecto, en orden, después de las etapas `preparar`, `embeber`, `modelar`, `analizar` y `explorador` del modelo de tópicos.
- Una nota nombra la IA si menciona inteligencia artificial, machine learning, deep learning, redes neuronales, ChatGPT, chatbots, aprendizaje automático o modelos de lenguaje, o la sigla IA en mayúsculas y sin puntos, salvo cuando abrevia influenza aviar, inseminación artificial o el Instituto de Astrofísica de la PUC.
- Limpieza: se quitan las líneas que se repiten en muchas notas de un sitio, el HTML y el CSS, los enlaces y las cuentas de redes; se sacan los nombres propios, se unen las expresiones de dos palabras y cada palabra se lleva a su raíz (Snowball).
- Los términos que distinguen a un grupo o a un período se miden con log-odds y previa de Dirichlet informativa (Monroe, Colaresi y Quinn, 2008), sobre el número de notas en que aparece cada término, y deben pasar el valor crítico de G² (Dunning, 1993).
- La comparación entre períodos usa solo los 182 sitios con archivo desde 2018 y al menos 100 notas en cada período.

## Referencias

Church, K. W. y Hanks, P. (1990). Word association norms, mutual information, and lexicography. *Computational Linguistics, 16*(1), 22–29. https://aclanthology.org/J90-1003/

Dunning, T. (1993). Accurate methods for the statistics of surprise and coincidence. *Computational Linguistics, 19*(1), 61–74. https://aclanthology.org/J93-1003/

Monroe, B. L., Colaresi, M. P. y Quinn, K. M. (2008). Fightin' words: Lexical feature selection and evaluation for identifying the content of political conflict. *Political Analysis, 16*(4), 372–403. https://doi.org/10.1093/pan/mpn018
