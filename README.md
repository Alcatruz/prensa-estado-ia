# Desafíos y oportunidades

Cómo nombra la inteligencia artificial la prensa de 631 organismos del Estado de Chile: quién la promueve, con qué palabras y qué deja fuera. El post pone a prueba el marco con que suele discutirse la IA en el Estado (una transformación en curso que hay que gobernar y difundir más allá de sus islas de excelencia) con lo que el propio Estado publica: cuándo y dónde aparece la IA, cuánto se concentra, el vocabulario de promesa y de riesgo con que se la nombra, los tópicos de las notas que la nombran, las expresiones del marco a lo largo del tiempo y el cambio en la forma de escribir.

[Leer el análisis](https://alcatruz.github.io/prensa-estado-ia/)

El post está en `index.html` y se publica con GitHub Pages.

## Contenido

| Ruta | Qué es |
|---|---|
| `index.html` | El post, con gráficos interactivos (Plotly) |
| `python/limpieza.py` | Reglas de limpieza que comparten los scripts: HTML, CSS, enlaces, términos, raíces |
| `python/01_corpus.py` | Recorre las notas de cada sitio: notas por año, largo, familias de términos (IA, algoritmos, transformación digital, datos personales, ciberseguridad), expresiones del marco y títulos que anuncian eventos |
| `python/02_limpieza.py` | Aprende de una muestra qué palabras son nombres propios (por su mayúscula a mitad de oración) y qué pares de palabras forman una expresión (información mutua) |
| `python/03_texto.py` | Limpia todas las notas (líneas repetidas en un sitio, HTML, nombres propios, expresiones, raíces) y cuenta sus términos por tipo de organismo y por período; guarda aparte las notas que nombran la IA |
| `python/04_vocabulario.py` | Frecuencia mensual de los giros de redacción que más ganan peso, en total y por sitio |
| `python/05_topicos_ia.py` | Tópicos de las notas que nombran la IA (BERTopic), con su nombre y su área |
| `python/06_datos.py` | Keyness (log-odds y G²), red de coocurrencias, concordancias, medidas de los tópicos, concentración, palabras de promesa y de riesgo y expresiones del marco, y escribe `datos/datos.js` |
| `datos/datos.js` | Lo único que lee la página: agregados por tipo de organismo, año y trimestre, términos distintivos, la red y seis fragmentos breves de notas públicas. No lleva el texto de las notas |

## Datos y decisiones

- Las notas vienen del repositorio [prensa-institucional](https://github.com/Alcatruz/prensa-institucional), que tiene los programas que recorren cada sala de prensa. Los CSV de notas no se publican.
- Los scripts de `python/` se corren desde la raíz de ese proyecto, en orden. Usan las palabras vacías y la expresión que reconoce la IA de `analisis/topicos_ministerios.py`.
- Una nota nombra la IA si menciona inteligencia artificial, machine learning, deep learning, redes neuronales, ChatGPT, chatbots, aprendizaje automático o modelos de lenguaje, o la sigla IA en mayúsculas y sin puntos. La sigla no cuenta en las notas donde abrevia otra cosa (influenza aviar, inseminación artificial, inspector ambiental, inseguridad alimentaria, impuesto adicional, el Instituto de Astrofísica de la PUC), y LLM no cuenta cuando es el máster en Derecho.
- Limpieza: se quitan las líneas que se repiten en muchas notas de un sitio, el HTML y el CSS, los enlaces y las cuentas de redes; se sacan los nombres propios, se unen las expresiones de dos palabras y cada palabra se lleva a su raíz (Snowball).
- Los términos que distinguen a un grupo o a un período se miden con log-odds y previa de Dirichlet informativa (Monroe, Colaresi y Quinn, 2008), sobre el número de notas en que aparece cada término, y deben pasar el valor crítico de G² (Dunning, 1993).
- La comparación entre períodos usa solo los 182 sitios con archivo desde 2018 y al menos 100 notas en cada período.
- Promesa y riesgo: expresiones regulares sobre el título y el texto limpio de las notas que nombran la IA (desafío, innovación, oportunidad, transformación, futuro y eficiencia; riesgo, ética, regulación, privacidad o datos personales, sesgo, discriminación y desigualdad o exclusión).
- Expresiones del marco, en todas las notas: cuarta revolución industrial, valor público, capacidades estatales, gobernanza de la IA o de los datos, sesgo algorítmico e IA en el Estado o en el sector público. Un título anuncia un evento si nombra un seminario, charla, foro, taller, jornada, conferencia u otro formato parecido.
- Tópicos de las notas sobre IA: BERTopic (Grootendorst, 2022) con vectores de `paraphrase-multilingual-MiniLM-L12-v2` sobre el título y las primeras 100 palabras, UMAP a 5 dimensiones, HDBSCAN con un mínimo de 40 notas y términos con c-TF-IDF sobre el texto limpio. Las notas sin tópico se asignan al más parecido si se le parecen tanto como el cuarto menos parecido de sus notas. Los 43 tópicos se nombraron y agruparon en nueve áreas a mano, después de leer sus términos y los títulos de sus notas más típicas.

## Referencias

Bareis, J. y Katzenbach, C. (2022). Talking AI into being: The narratives and imaginaries of national AI strategies and their performative politics. *Science, Technology, & Human Values, 47*(5), 855–881. https://doi.org/10.1177/01622439211030007

Church, K. W. y Hanks, P. (1990). Word association norms, mutual information, and lexicography. *Computational Linguistics, 16*(1), 22–29. https://aclanthology.org/J90-1003/

Dunning, T. (1993). Accurate methods for the statistics of surprise and coincidence. *Computational Linguistics, 19*(1), 61–74. https://aclanthology.org/J93-1003/

Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure (arXiv:2203.05794). https://doi.org/10.48550/arXiv.2203.05794

Monroe, B. L., Colaresi, M. P. y Quinn, K. M. (2008). Fightin' words: Lexical feature selection and evaluation for identifying the content of political conflict. *Political Analysis, 16*(4), 372–403. https://doi.org/10.1093/pan/mpn018
