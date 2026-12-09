# Análisis temático de proyectos H2020 (CORDIS)

**Proyecto final · Tratamiento de Datos · Máster en Ingeniería de Telecomunicación · UC3M (2026/27)**

Clasificación multiclase de los resúmenes de proyectos de investigación financiados por la Comisión Europea dentro de Horizonte 2020. Cada proyecto se asigna a su categoría temática EuroSciVoc de **segundo nivel** (39 clases). Comparamos tres representaciones del texto (TF-IDF, Word2Vec y embeddings contextuales), varios clasificadores (Scikit-learn, una red neuronal en PyTorch y un Transformer con fine-tuning) y analizamos críticamente dónde y por qué fallan.

> Este README es el **informe del proyecto**, no una guía de instalación. Todas las figuras y tablas en las que se apoya la discusión están incluidas aquí. Las instrucciones para reproducir los resultados están en la [sección 9](#9-reproducibilidad).

---

## Índice

1. [Problema y conjunto de datos](#1-problema-y-conjunto-de-datos)
2. [Análisis exploratorio](#2-análisis-exploratorio)
3. [Protocolo experimental](#3-protocolo-experimental)
4. [Representaciones vectoriales](#4-representaciones-vectoriales)
5. [Modelos](#5-modelos)
6. [Resultados y evaluación comparativa](#6-resultados-y-evaluación-comparativa)
7. [Extensión](#7-extensión)
8. [Conclusiones y limitaciones](#8-conclusiones-y-limitaciones)
9. [Reproducibilidad](#9-reproducibilidad)
10. [Equipo y contribuciones](#10-equipo-y-contribuciones)
11. [Referencias y reconocimiento de autoría](#11-referencias-y-reconocimiento-de-autoría)

---

## 1. Problema y conjunto de datos

### 1.1. Datos

El conjunto `projects.xlsx` contiene **35.378 proyectos H2020** y 19 variables, construidas a partir del [portal de datos de CORDIS](https://data.europa.eu/data/datasets/cordish2020projects). Las variables principales son:

| Variable | Descripción |
|---|---|
| `projectID`, `acronym`, `title` | Identificación del proyecto |
| `summary` | Resumen del proyecto (**entrada de los modelos**) |
| `startDate`, `endDate` | Fechas de ejecución |
| `totalCost`, `ecMaxContribution` | Coste total y financiación de la UE |
| `countryContr`, `coordinatorCountry` | Financiación por país y país coordinador |
| `euroSciVocCode` | Lista de códigos EuroSciVoc (**origen de la etiqueta**) |
| `publicationID`, `patentID` | Publicaciones y patentes asociadas |
| `masterCall`, `subCall`, `fundingScheme`, `topic`, … | Convocatoria e instrumento de financiación (no descritas en el enunciado) |

`SciVocCodes.xlsx` contiene la jerarquía EuroSciVoc: más de mil conceptos en un máximo de seis niveles, que cuelgan de siete raíces.

> `projects.xlsx` **no se sube al repositorio**. El código lo lee desde una ruta local (ver [sección 9](#9-reproducibilidad)).

### 1.2. Construcción de la variable objetivo

Seguimos el criterio fijado en el enunciado:

1. Para cada código EuroSciVoc de un proyecto, recorremos la jerarquía hacia arriba hasta su ancestro de **nivel 2**. Los códigos que no alcanzan el nivel 2 se descartan.
2. **Una etiqueta por proyecto:** se toma la primera categoría para la que se obtiene un ancestro válido de nivel 2.
3. Se descartan los proyectos sin ninguna categoría válida.

En la práctica, el punto 2 se implementa tomando **el primer código EuroSciVoc** de cada proyecto y descartando el proyecto si ese código no alcanza el nivel 2. Si en su lugar se recorrieran todos los códigos hasta encontrar uno válido, se conservarían 31 proyectos más (31.982, 90,40 %). Elegimos la primera interpretación porque es la que reproduce exactamente el punto de control del enunciado.

**Resultado:** se conservan **31.951 proyectos (90,31 %)**, que coincide con el punto de control del enunciado. Quedan **39 clases de nivel 2** y **6 clases de nivel 1**. El nivel 1 se usa como experimento de control.

### 1.3. El coste de la simplificación

Pasar de multietiqueta a etiqueta única es una decisión de modelado que condiciona la interpretación de los resultados:

| | Nivel 2 | Nivel 1 |
|---|---|---|
| Proyectos inequívocos (todos sus términos en la misma clase) | 32,2 % | 47,2 % |
| Etiquetas que cambiarían con la regla de la mayoría | 12,1 % | 11,5 % |

Por tanto **existe un techo**: buena parte de los desacuerdos entre clasificador y etiqueta se deben a haber elegido arbitrariamente una de las varias áreas reales del proyecto. Además, las etiquetas se sugirieron con herramientas automáticas de NLP aplicadas al mismo texto que usamos como entrada, así que una puntuación muy alta debe interpretarse con cautela.

---

## 2. Análisis exploratorio

Notebook: [`proyecto-1.ipynb`](proyecto-1.ipynb) (sección 4.1).

### 2.1. Descripción general

- 35.378 instancias y 19 variables. El texto (`summary`) está completo.
- `euroSciVocCode` falta en el ~9,4 % de los proyectos, que no pueden tener etiqueta.
- En `publicationID`/`patentID`, un nulo significa *ninguna publicación/patente*, no un dato ausente.
- Calidad de datos: 25 resúmenes duplicados, 28 resúmenes con menos de 20 palabras y una celda de `publicationID` truncada por el límite de caracteres de Excel.

### 2.2. Distribución de clases y desbalance

![Distribución de clases de nivel 2](figures/eda_class_distribution.png)

| | Nivel 2 | Nivel 1 |
|---|---|---|
| Clases | 39 | 6 |
| Clase mayoritaria (n) | 3.462 (*biological sciences*) | 12.511 |
| Clase minoritaria (n) | 9 (*other medical sciences*) | 646 |
| Ratio mayoritaria/minoritaria | 384,7 | 19,4 |
| Entropía normalizada | 0,851 | 0,835 |
| Nº efectivo de clases (exp H) | 22,6 | 4,5 |
| Clases con < 100 ejemplos | 7 | 0 |
| Clases con < 1 % de los datos | 19 | 0 |

El desbalance es fuerte. Por eso usamos una **partición estratificada** y medimos con **macro-F1** y desglose por clase.

### 2.3. Modelo de referencia (*baseline*)

| Nivel | Estrategia | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|
| Nivel 2 | Clase mayoritaria | 0,108 | 0,005 | 0,021 |
| Nivel 2 | Aleatorio estratificado | 0,055 | 0,026 | 0,055 |
| Nivel 1 | Clase mayoritaria | 0,392 | 0,094 | 0,220 |
| Nivel 1 | Aleatorio estratificado | 0,256 | 0,167 | 0,257 |

Todos los modelos posteriores deben superar claramente estos valores.

### 2.4. Estadísticas básicas

- **Longitud de los resúmenes:** media de 265 palabras y mediana de 276. Son muy homogéneos. Se estima que solo el 0,1 % supera los 512 tokens, pero el 92,7 % supera los 256 (esto importa para los Transformers).
- **Países:** 57 países coordinadores distintos. Los 5 primeros concentran el 57,2 % de los proyectos.
- **Instrumentos:** los más frecuentes son MSCA-IF-EF-ST (6.748), SME-1 (3.980) y RIA (3.637).

![Longitud de los resúmenes](figures/eda_summary_length.png)
![Proyectos por año y por país](figures/eda_year_country.png)

### 2.5. Análisis preliminar del texto

Los términos más frecuentes son genéricos (*project*, *new*, *research*, *based*, *data*…). Se comportan como **stopwords de dominio**: 15 términos aparecen en más del 25 % de los documentos. En cambio, los términos característicos de cada clase son muy específicos, lo que sugiere que TF-IDF con poda por `max_df` debería funcionar bien.

![Nube de palabras](figures/eda_wordcloud.png)

---

## 3. Protocolo experimental

- **Partición:** train / validación / test (70 / 15 / 15) **estratificada por la etiqueta de nivel 2**, con semilla fija (`RANDOM_STATE = 42`). Los índices se guardan en `data/splits/` para que **todos los experimentos usen exactamente los mismos conjuntos**.

| Conjunto | Nº proyectos | % |
|---|---|---|
| Entrenamiento | 22.365 | 70,0 % |
| Validación | 4.793 | 15,0 % |
| Test | 4.793 | 15,0 % |

Las 39 clases están presentes en los tres conjuntos. Al estratificar por nivel 2 también queda bien repartido el nivel 1, porque cada clase de nivel 2 cuelga de una única raíz.

- **Selección de hiperparámetros:** solo con el conjunto de validación (o validación cruzada sobre train). El test se usa **una única vez**, para la evaluación final.
- **Ajustes solo con train:** el vocabulario TF-IDF, los embeddings Word2Vec (si se entrenan) y cualquier escalado se ajustan exclusivamente con el conjunto de entrenamiento.
- **Métricas:** accuracy, **macro-F1** (métrica principal, por el desbalance), weighted-F1 y desglose por clase (precisión, *recall* y F1).
- **Incertidumbre:** intervalos de confianza al 95 % por *bootstrap* sobre el conjunto de test. Solo interpretamos las diferencias que superan esa incertidumbre (ver [6.3](#63-significación-de-las-diferencias)).

---

## 4. Representaciones vectoriales

### 4.1. Preprocesado y TF-IDF

Notebook: [`notebooks/02_tfidf_sklearn.ipynb`](notebooks/02_tfidf_sklearn.ipynb). Código del preprocesado: [`src/preprocessing.py`](src/preprocessing.py).

| Decisión | Valor elegido | Justificación |
|---|---|---|
| Tokenización | spaCy `en_core_web_sm` (sin *parser* ni NER) | Gestiona guiones y acrónimos mejor que una expresión regular. *Parser* y NER no se usan. |
| Minúsculas | Sí | Reduce el vocabulario. La pérdida de distinciones como *US*/*us* es irrelevante para la temática. |
| Stopwords | Lista estándar de spaCy + poda por `max_df` | La poda por `max_df` elimina las stopwords de dominio (*research*, *aim*, *provide*, *base*… aparecen en más del 40 % de los resúmenes) sin enumerarlas a mano. |
| Tokens eliminados | No alfabéticos (puntuación, números) y de ≤ 2 caracteres | No aportan información temática. |
| Lematización / stemming | Lematización (spaCy) | Produce palabras reales, lo que hace interpretables los términos más relevantes de cada clase. Efecto curioso: spaCy lematiza *data* como *datum*. |
| `min_df` / `max_df` | 3 / 0,25 | Elegidos en validación (ver §5.1). |
| `ngram_range` | (1, 2) | Elegido en validación: los bigramas mejoran ~0,03 el macro-F1 (*machine learning*, *climate change*…). |
| `sublinear_tf` | Sí | 1 + log(tf): repetir un término muchas veces no multiplica su peso. |
| Tamaño del vocabulario | 225.745 términos | Matriz dispersa: solo ~0,6 % de entradas distintas de cero con unigramas. |

Tras el preprocesado, los resúmenes pasan de 265 palabras de media a 156 lemas. El vectorizador se ajusta **solo con el conjunto de entrenamiento**. La lematización se aplica a cada documento de forma independiente, así que hacerla antes de partir los datos no introduce fuga de información.

### 4.2. Word2Vec

Notebook: [`notebooks/03_word2vec_pytorch.ipynb`](notebooks/03_word2vec_pytorch.ipynb), sección 1.

- **Embeddings entrenados sobre el corpus**, solo con los 22.365 resúmenes de **train** (3,5 millones de tokens). No usamos vectores preentrenados: el vocabulario es muy técnico (*qubit*, *photovoltaic*, *pertussis*…) y muchos de estos términos faltarían en un modelo general. A cambio, 35.000 resúmenes es un corpus pequeño para estimar buenos embeddings.
- **Entrada:** los mismos lemas que el TF-IDF (§4.1), sin bigramas.
- **Hiperparámetros:** `window = 5`, `min_count = 5`, 10 épocas. Vocabulario resultante: 22.787 palabras. La dimensión, el algoritmo (CBOW o skip-gram) y la forma de promediar se eligieron en validación (tabla inferior).
- **Vector de documento:** media de los embeddings de sus palabras, **ponderada por el IDF** de cada palabra (calculado solo con train). Así los términos específicos pesan más que los genéricos (*project*, *research*), que en una media simple diluyen el vector.
- **Palabras fuera de vocabulario (OOV):** se ignoran al promediar. Un documento sin ninguna palabra conocida se representa con un vector de ceros.

| Conjunto | Tokens OOV | Documentos sin ningún token útil |
|---|---|---|
| Train | 2,59 % | 1 |
| Validación | 3,58 % | 0 |
| Test | 3,53 % | 0 |

Las palabras OOV son las que aparecen menos de 5 veces en train. En validación y test hay algo más porque contienen palabras que Word2Vec no ha visto. El único documento vacío es un resumen de una sola palabra (§4.1).

- **Reproducibilidad:** Word2Vec se entrena con un solo hilo (`workers = 1`), semilla fija y una función de hash estable (MD5). Con el `hash()` por defecto de Python, que cambia en cada sesión, los vectores serían distintos en cada ejecución aunque se fije la semilla.
- **Estandarización:** los vectores se estandarizan (`StandardScaler`, ajustado solo con train) antes de cualquier clasificador.

**Elección de la configuración.** Se entrenaron 4 modelos Word2Vec (dimensión 100 o 300 × CBOW o skip-gram) y, para cada uno, dos formas de promediar. Cada una de las 8 representaciones se evaluó con el mismo clasificador fijo (regresión logística, `C = 1`, `class_weight = balanced`), de modo que las diferencias se deben solo a la representación.

| Dimensión | Algoritmo | Promedio | Macro-F1 val | Accuracy val | Entrenamiento (s) |
|---|---|---|---|---|---|
| **300** | **skip-gram** | **ponderado IDF** | **0,288** | **0,386** | 287 |
| 100 | skip-gram | ponderado IDF | 0,280 | 0,370 | 176 |
| 300 | CBOW | ponderado IDF | 0,276 | 0,379 | 75 |
| 300 | skip-gram | simple | 0,274 | 0,373 | 287 |
| 100 | skip-gram | simple | 0,270 | 0,360 | 176 |
| 100 | CBOW | ponderado IDF | 0,268 | 0,359 | 45 |
| 300 | CBOW | simple | 0,265 | 0,364 | 75 |
| 100 | CBOW | simple | 0,255 | 0,348 | 45 |

Tabla completa: [`results/w2v_config_val_search.csv`](results/w2v_config_val_search.csv).

- **La media ponderada por IDF mejora siempre**, en torno a +0,01 de macro-F1 en las cuatro parejas.
- **Skip-gram supera a CBOW** con la misma dimensión, a costa de tardar unas 4 veces más.
- **300 dimensiones superan a 100.**
- Las diferencias son pequeñas frente a la incertidumbre de validación (IC 95 % ≈ ±0,027, §5.1): las tres mejores configuraciones están a menos de 0,012 entre sí. Elegimos la primera, pero no podemos afirmar que sea mejor que las dos siguientes.

**Comprobación cualitativa.** Las palabras más cercanas (similitud del coseno) muestran que los embeddings capturan relaciones temáticas aprendidas solo de los resúmenes:

| Palabra | Palabras más cercanas |
|---|---|
| *vaccine* | vaccination, neutralise, influenza, isolda, pertussis, etec |
| *solar* | photovoltaic, concentrating, concentrator, hcpv, cpv, sunlight |
| *quantum* | qip, ultracold, qubit, qed, decoherence, teleportation |
| *migration* | migratory, migrating, detention, irrm, emigration, cbi |
| *robot* | humanoid, robotic, hri, dexterous, manipulator, gripper |

Aparecen también siglas de proyectos y organismos (*isolda*, *etec*, *irrm*): el modelo solo conoce este corpus, y aprende como "vecinas" las palabras que se usan juntas en él.

### 4.3. Embeddings contextuales (Transformer congelado)

<!-- TODO (Isa) -->

- **Modelo:** _TODO (p. ej., `bert-base-uncased`, `roberta-base`)_.
- **Entrada:** texto **sin preprocesar**.
- **De tokens a documento:** _TODO (token `[CLS]` / *mean pooling* con máscara de atención)_.
- **Textos largos:** _TODO (truncado a 512 tokens / troceado y promedio)_. Afecta al ~0,1 % de los resúmenes.
- **Dimensión resultante:** _TODO_. Tiempo de extracción y hardware: _TODO_.

---

## 5. Modelos

### 5.1. Scikit-learn

Notebook: [`notebooks/02_tfidf_sklearn.ipynb`](notebooks/02_tfidf_sklearn.ipynb). Búsqueda: [`src/sklearn_models.py`](src/sklearn_models.py).

**Modelos.** Sobre TF-IDF probamos tres clasificadores:
- **SVM lineal** (`LinearSVC`): los modelos lineales son la opción natural con vectores dispersos de alta dimensión.
- **Regresión logística** multinomial (`saga`).
- **Complement Naive Bayes**: variante de NB pensada para texto con clases desbalanceadas, usada como referencia barata.

**Búsqueda de hiperparámetros.** Todos los modelos se entrenan con train y se evalúan en validación (macro-F1). El test no interviene en ninguna decisión.
- TF-IDF + SVM, rejilla conjunta de 64 combinaciones (el mejor `C` depende del tamaño del vocabulario):
  - `ngram_range` ∈ {(1,1), (1,2)}, `min_df` ∈ {3, 10}, `max_df` ∈ {0,25; 0,5}
  - `C` ∈ {0,1; 0,3; 1; 3}, `class_weight` ∈ {None, balanced}
- Regresión logística, con el mejor TF-IDF: `C` ∈ {3, 10, 30}, `class_weight = balanced`.
- Complement NB, con el mejor TF-IDF: `alpha` ∈ {0,03; 0,1; 0,3; 1}.

El modelo final de cada tipo se reentrena con sus mejores hiperparámetros sobre train (no train+val), igual que el resto de modelos del equipo.

![Curva de validación TF-IDF + SVM](figures/tfidf_svc_val_curve.png)

**Resultados en validación (nivel 2)**

| Modelo | Hiperparámetros elegidos | Macro-F1 val | Accuracy val |
|---|---|---|---|
| SVM lineal | `C = 1`, `class_weight = balanced` | **0,435** | 0,546 |
| Regresión logística | `C = 30`, `class_weight = balanced` | 0,398 | 0,542 |
| Complement NB | `alpha = 0,03` | 0,283 | 0,472 |

**Observaciones**
- **`class_weight = balanced` es la decisión que más pesa.** El mejor macro-F1 sube de 0,399 a 0,435. La accuracy apenas cambia: se gana en las clases minoritarias sin perder en las grandes.
- **Bigramas:** el mejor macro-F1 sube de 0,407 (solo unigramas) a 0,435.
- **Las mejores configuraciones están empatadas.** El IC 95 % por *bootstrap* del macro-F1 en validación es de ±0,027 y las cinco mejores configuraciones están a menos de 0,01 de la primera. `max_df` = 0,25 o 0,5 da prácticamente lo mismo: solo cambia una veintena de términos.
- **La regresión logística no llegó a converger** con `max_iter = 300` (aviso de scikit-learn), y su mejor `C` está en el borde de la rejilla. Es unas 30 veces más lenta que la SVM con este vocabulario, así que su resultado debe tomarse como orientativo.
- **Nivel 1 (control):** con el mismo TF-IDF, la SVM (`C = 1`, balanced) obtiene macro-F1 = 0,639 y accuracy = 0,694 en validación.
- **Interpretación:** entre los términos con más peso de cada clase aparecen nombres literales de conceptos EuroSciVoc (*virtual reality*, *sustainable energy*, *drug discovery*…). Es coherente con la advertencia de que las etiquetas se sugirieron con NLP sobre el mismo texto (§1.3).

### 5.2. Red neuronal en PyTorch

Notebook: [`notebooks/03_word2vec_pytorch.ipynb`](notebooks/03_word2vec_pytorch.ipynb), sección 2. Código: [`src/nn_models.py`](src/nn_models.py).

**Arquitectura.** Perceptrón multicapa (MLP) con una capa oculta:

```
entrada (d) → Linear(d, hidden) → ReLU → Dropout(p) → Linear(hidden, 39) → logits
```

La salida no lleva *softmax*: la aplica internamente la función de pérdida. Es una red deliberadamente pequeña: con 22.000 ejemplos de entrenamiento, una red más profunda sobreajustaría con facilidad. El mismo código se usa para las tres representaciones, de modo que las filas "MLP (PyTorch)" de §6.1 son comparables entre sí.

**Entrenamiento**
- **Entrada:** vectores estandarizados (`StandardScaler` ajustado solo con train). Las etiquetas se codifican como enteros 0–38 con un `LabelEncoder` ajustado con train, y las predicciones se devuelven a códigos EuroSciVoc antes de guardarlas.
- **Optimizador:** Adam, lotes de 256 resúmenes barajados en cada época.
- **Pérdida:** entropía cruzada, opcionalmente **ponderada por clase** (pesos `balanced` calculados en train, el equivalente a `class_weight = balanced` de scikit-learn).
- ***Early stopping*:** hasta 50 épocas. Después de cada época se calcula el macro-F1 de validación; si no mejora en 5 épocas seguidas, el entrenamiento para y se recuperan los pesos de la mejor época.
- **Reproducibilidad:** semilla fija (42) para PyTorch, NumPy y el barajado. Los resultados se repiten exactamente en el mismo ordenador, pero pueden variar ligeramente entre ordenadores por diferencias de redondeo en las operaciones numéricas.

**Búsqueda de hiperparámetros (Word2Vec).** Rejilla de 16 combinaciones, cada una con su propio *early stopping*: `hidden` ∈ {256, 512} × `dropout` ∈ {0,3; 0,5} × tasa de aprendizaje ∈ {0,001; 0,0003} × pérdida ponderada ∈ {sí, no}. Unos 5 minutos en CPU en total. Tabla completa: [`results/w2v_mlp_val_search.csv`](results/w2v_mlp_val_search.csv).

| `hidden` | `dropout` | Tasa de aprendizaje | Pérdida ponderada | Mejor época | Macro-F1 val | Accuracy val |
|---|---|---|---|---|---|---|
| **512** | **0,5** | **0,001** | **No** | **30** | **0,357** | **0,479** |
| 512 | 0,3 | 0,001 | No | 17 | 0,349 | 0,475 |
| 512 | 0,5 | 0,0003 | Sí | 47 | 0,341 | 0,428 |
| 512 | 0,3 | 0,0003 | Sí | 30 | 0,335 | 0,423 |
| 256 | 0,3 | 0,0003 | No | 35 | 0,330 | 0,483 |
| 512 | 0,5 | 0,001 | Sí | 16 | 0,327 | 0,414 |
| 256 | 0,5 | 0,001 | No | 17 | 0,327 | 0,481 |
| 256 | 0,3 | 0,0003 | Sí | 37 | 0,326 | 0,410 |
| 256 | 0,5 | 0,0003 | No | 42 | 0,326 | 0,479 |
| 512 | 0,3 | 0,001 | Sí | 9 | 0,326 | 0,413 |
| 256 | 0,3 | 0,001 | No | 10 | 0,324 | 0,478 |
| 512 | 0,3 | 0,0003 | No | 15 | 0,323 | 0,478 |
| 256 | 0,3 | 0,001 | Sí | 9 | 0,322 | 0,406 |
| 256 | 0,5 | 0,0003 | Sí | 29 | 0,320 | 0,396 |
| 512 | 0,5 | 0,0003 | No | 15 | 0,320 | 0,479 |
| 256 | 0,5 | 0,001 | Sí | 9 | 0,313 | 0,390 |

- **512 neuronas funcionan mejor que 256:** las cuatro mejores configuraciones las usan.
- **Ponderar la pérdida no ayuda con Word2Vec.** Sin ponderar gana en 6 de las 8 parejas, y ponderar baja siempre la accuracy (de ~0,48 a ~0,41), porque la red predice más a menudo las clases pequeñas y se equivoca más en las grandes. Es lo mismo que observamos con la regresión logística sobre Word2Vec (§5.1) y lo contrario que con TF-IDF.
- **La tasa de aprendizaje baja (0,0003) necesita más épocas** (15–47 frente a 9–30) y no da mejores resultados.
- **Las diferencias entre las mejores configuraciones son pequeñas** frente a la incertidumbre de validación (±0,027, §5.1).

**Curvas de aprendizaje** de la configuración elegida:

![Curvas de aprendizaje](figures/mlp_learning_curves.png)

- **Pérdida (izquierda):** la de train baja durante todo el entrenamiento; la de validación alcanza su mínimo hacia la época 10 y después sube lentamente. A partir de ahí la red empieza a sobreajustar: se ajusta cada vez más a train y se vuelve demasiado segura de sus predicciones en validación.
- **Macro-F1 (derecha):** sube rápidamente hasta la época 10 y después mejora poco y con oscilaciones grandes (por ejemplo, 0,313 → 0,351 → 0,334 → 0,357 entre las épocas 27 y 30). El *early stopping* elige la época 30.
- **Pérdida y macro-F1 no coinciden:** desde la época 10 la pérdida de validación empeora pero el macro-F1 aún mejora un poco. La pérdida penaliza la confianza excesiva en los errores; el macro-F1 solo mira si la clase predicha es correcta.
- **Por qué oscila tanto el macro-F1:** en validación hay clases con muy pocos proyectos (una con 1 y tres con 4–5). En una clase de 4 proyectos, acertar uno más cambia su F1 de 0 a ~0,4, y como el macro-F1 promedia las 39 clases por igual, el total se mueve un 1 %. Varias clases así cambiando a la vez explican saltos de 0,03–0,04 entre épocas.
- **Consecuencia:** el macro-F1 de validación de la época elegida está **sesgado al alza**, porque es el máximo de una curva ruidosa, seleccionado entre 16 redes. La estimación sin sesgo es la de test (§6.1).

**Resultados en validación (nivel 2)**

| Representación | Modelo | Hiperparámetros elegidos | Macro-F1 val | Accuracy val |
|---|---|---|---|---|
| Word2Vec | Regresión logística (§5.1) | `C = 0,1`, sin ponderar | 0,317 | 0,458 |
| Word2Vec | **MLP** | 512 neuronas, `dropout = 0,5`, tasa 0,001, sin ponderar, 30 épocas | **0,357** | 0,479 |
| TF-IDF | SVM lineal (§5.1) | `C = 1`, `class_weight = balanced` | **0,435** | 0,546 |
| TF-IDF | MLP | 256 neuronas, `dropout = 0,5`, tasa 0,001, ponderada, 6 épocas | 0,389 | 0,519 |
| BERT congelado (*mean pooling*) | MLP | 256 neuronas, `dropout = 0,3`, tasa 0,001, sin ponderar, 14 épocas | 0,331 | 0,452 |

Sobre Word2Vec, la red mejora a la regresión logística en unos 0,04 puntos de macro-F1 en validación. Parte de esa ventaja puede deberse al sesgo de selección descrito arriba; la comparación definitiva se hace en test (§6.1). Sobre TF-IDF ocurre lo contrario: la red queda 0,046 por debajo de la SVM lineal (ver abajo). Sobre los embeddings contextuales congelados, la red (0,331) queda ligeramente por debajo de la red sobre Word2Vec (0,357), con una diferencia del orden de la incertidumbre de validación (ver abajo).

**MLP sobre TF-IDF.** Se usa exactamente el mejor TF-IDF del notebook 02 (`min_df = 3`, `max_df = 0,25`, unigramas y bigramas, 225.745 términos), reconstruido ajustándolo solo con train, para que la comparación con la SVM sea justa. No se estandariza: el TF-IDF ya está normalizado por filas.

- **Implementación:** la primera capa tendría 225.745 × 256 ≈ 58 millones de pesos. Con entrada dispersa, `src/nn_models.py` la implementa con `nn.EmbeddingBag` (suma ponderada por los valores TF-IDF de los vectores de los términos presentes), que es la misma operación lineal que `nn.Linear` pero solo calcula y actualiza los pesos de los términos que aparecen en cada lote (optimizador `SparseAdam` para esa capa). Así cada época tarda ~6–15 s en CPU en lugar de más de un minuto.
- **Búsqueda reducida** por coste: 256 neuronas y tasa de aprendizaje 0,001 fijas; `dropout` ∈ {0,3; 0,5} × pérdida ponderada ∈ {sí, no}. Tabla: [`results/tfidf_mlp_val_search.csv`](results/tfidf_mlp_val_search.csv).

| `dropout` | Pérdida ponderada | Mejor época | Macro-F1 val | Accuracy val |
|---|---|---|---|---|
| **0,5** | **Sí** | **6** | **0,389** | **0,519** |
| 0,3 | Sí | 4 | 0,372 | 0,493 |
| 0,5 | No | 9 | 0,349 | 0,525 |
| 0,3 | No | 7 | 0,347 | 0,522 |

- **Sobreajuste muy rápido.** La pérdida de train cae de 3,56 a 0,04 en 11 épocas (la red prácticamente memoriza train), mientras la de validación toca fondo en la época 5 (2,18) y luego sube. La mejor época por macro-F1 es la 6. Con 58 millones de pesos para 22.365 ejemplos, la red tiene capacidad de sobra para memorizar; el *dropout* alto (0,5) ayuda, pero no lo evita. Historial: [`results/tfidf_mlp_history.csv`](results/tfidf_mlp_history.csv).
- **Con TF-IDF, ponderar la pérdida sí ayuda** (+0,04 de macro-F1), igual que en la SVM de Marco y al contrario que con Word2Vec.
- **La SVM lineal es mejor opción para TF-IDF** (0,435 frente a 0,389): con vectores dispersos de muy alta dimensión, un modelo lineal bien regularizado generaliza mejor que una red con millones de parámetros, como anticipa el Apéndice A.2 del enunciado.

**MLP sobre embeddings contextuales (BERT congelado).** Embeddings calculados por Isa (§4.3): `google-bert/bert-base-uncased` sin *fine-tuning*, *mean pooling* de la última capa excluyendo *padding* y tokens especiales, hasta 512 tokens, sobre el resumen original (768 dimensiones). Antes de entrenar se comprueban las huellas SHA-256 de los archivos frente a `metadata.json`, que los identificadores coinciden con la partición común y que no hay valores no finitos; las etiquetas se asocian por `projectID`, respetando el orden de los vectores. Se estandarizan con un `StandardScaler` ajustado solo con train y se aplica la misma búsqueda de 16 configuraciones que con Word2Vec. Tabla: [`results/ctx_mlp_val_search.csv`](results/ctx_mlp_val_search.csv).

| `hidden` | `dropout` | Tasa de aprendizaje | Pérdida ponderada | Mejor época | Macro-F1 val | Accuracy val |
|---|---|---|---|---|---|---|
| **256** | **0,3** | **0,001** | **No** | **14** | **0,331** | **0,452** |
| 512 | 0,5 | 0,001 | No | 16 | 0,331 | 0,458 |
| 512 | 0,3 | 0,001 | Sí | 18 | 0,331 | 0,419 |
| 512 | 0,5 | 0,001 | Sí | 30 | 0,328 | 0,415 |
| 512 | 0,3 | 0,0003 | Sí | 27 | 0,327 | 0,416 |
| … | | | | | | |
| 256 | 0,3 | 0,0003 | Sí | 9 | 0,296 | 0,375 |

- **Las tres mejores configuraciones están empatadas** (0,3313, 0,3311 y 0,3307): la elección entre ellas es arbitraria dentro del ruido de validación.
- **La tasa de aprendizaje 0,001 funciona mejor** que 0,0003: las cuatro mejores la usan.
- **Ponderar la pérdida no tiene un efecto claro** con BERT: gana en 4 de las 8 parejas y pierde en las otras 4, aunque, como siempre, baja la accuracy (de ~0,45 a ~0,41).

- **BERT congelado no mejora a Word2Vec:** 0,331 frente a 0,357 en nivel 2, una diferencia del orden de la incertidumbre de validación (±0,027), y prácticamente un empate en nivel 1 (0,594 frente a 0,593). Con el clasificador fijo de referencia ocurría lo mismo (0,273 frente a 0,288). Un modelo de 110 millones de parámetros preentrenado con texto general, usado como extractor sin *fine-tuning*, no captura mejor estas categorías que unos vectores entrenados con el propio corpus. El *mean pooling* de 512 tokens también promedia y diluye el contenido, como la media de Word2Vec.
- La comparación relevante para BERT es con el *fine-tuning* (§5.3), en el que los pesos del Transformer sí se adaptan a las etiquetas.

### 5.3. Fine-tuning de un Transformer

<!-- TODO (Isa) -->

- Modelo base: _TODO_. Biblioteca: Hugging Face Transformers.
- Hiperparámetros: tasa de aprendizaje, épocas, tamaño de lote, `max_length`, *warmup*.
- Hardware: GPU gratuita de Google Colab (_TODO: modelo de GPU y tiempo de entrenamiento_).
- Diferencia con 4.3: aquí **se actualizan los pesos del Transformer** con las etiquetas. En 4.3 el Transformer solo extrae características y sus pesos permanecen congelados.

---

## 6. Resultados y evaluación comparativa

<!-- TODO (Adri): rellenar con los resultados sobre TEST -->

### 6.1. Comparación de representaciones y modelos (nivel 2, test)

| Representación | Modelo | Accuracy | Macro-F1 [IC 95 %] | Weighted-F1 |
|---|---|---|---|---|
| — | Baseline (clase mayoritaria) | 0,108 | 0,005 | 0,021 |
| TF-IDF | _Scikit-learn_ | | | |
| TF-IDF | MLP (PyTorch) | | | |
| Word2Vec | _Scikit-learn_ | | | |
| Word2Vec | MLP (PyTorch) | | | |
| Embeddings contextuales | _Scikit-learn_ | | | |
| Embeddings contextuales | MLP (PyTorch) | | | |
| — | Transformer con fine-tuning | | | |

![Comparación de macro-F1](figures/comparison_macro_f1.png)

### 6.2. Nivel 1 frente a nivel 2

¿Cambia el ranking de las tres representaciones al variar la granularidad?

| Representación | Macro-F1 nivel 2 | Macro-F1 nivel 1 | Ranking nivel 2 | Ranking nivel 1 |
|---|---|---|---|---|
| TF-IDF | | | | |
| Word2Vec | | | | |
| Embeddings contextuales | | | | |

### 6.3. Significación de las diferencias

_TODO:_ con un test de _N_ proyectos, el intervalo de confianza del macro-F1 tiene una anchura aproximada de _±X_ puntos. Por tanto, solo consideramos significativas las diferencias mayores de _X_ puntos. Las diferencias menores se reportan como **empates**.

### 6.4. Desglose por clase

_TODO:_ F1 por clase de la mejor configuración, ordenado por número de ejemplos. ¿Las clases minoritarias son las peores?

![F1 por clase](figures/per_class_f1.png)

### 6.5. Análisis de errores

![Matriz de confusión de la mejor configuración](figures/confusion_matrix_best.png)

- **¿Entre categorías hermanas o no relacionadas?** _TODO:_ porcentaje de errores en los que la clase predicha comparte la raíz de nivel 1 con la clase real.
- **¿Ambigüedad de la etiqueta o fallo del modelo?** _TODO:_ porcentaje de errores en los que la clase predicha es **una de las categorías de nivel 2 descartadas** del propio proyecto. Esos errores no son realmente fallos del modelo, sino consecuencia de la simplificación a etiqueta única.
- Ejemplos cualitativos de errores representativos.

---

## 7. Extensión

<!-- TODO (Adri): título y descripción de la extensión elegida -->

**Propuesta: ¿qué aporta el texto?** Comparamos tres clasificadores:

1. Solo metadatos: coste, contribución de la UE, duración, país coordinador y número de países.
2. Solo texto: la mejor configuración del proyecto básico.
3. Metadatos y texto combinados.

| Entrada | Accuracy | Macro-F1 [IC 95 %] |
|---|---|---|
| Solo metadatos | | |
| Solo texto | | |
| Combinado | | |

Discusión: _TODO_.

---

## 8. Conclusiones y limitaciones

<!-- TODO (todo el equipo) -->

**Conclusiones**
- _TODO_

**Limitaciones**
- Una sola etiqueta por proyecto: el techo de rendimiento está limitado por la ambigüedad de la etiqueta (§1.3).
- Posible sesgo por cómo se generaron las etiquetas: con NLP automático sobre el mismo texto de entrada.
- Clases con muy pocos ejemplos (7 clases con menos de 100): su F1 tiene una varianza muy alta en test.
- _TODO_

---

## 9. Reproducibilidad

### 9.1. Estructura del repositorio

```
.
├── README.md                 # Este informe
├── requirements.txt
├── proyecto-1.ipynb          # 4.1 Análisis exploratorio
├── notebooks/                # TODO: un notebook por bloque
│   ├── 01_target_and_split.ipynb
│   ├── 02_tfidf_sklearn.ipynb
│   ├── 03_word2vec_pytorch.ipynb
│   ├── 04_transformers.ipynb       # embeddings + fine-tuning (Colab)
│   ├── 05_evaluation.ipynb
│   └── 06_extension.ipynb
├── src/                      # Código compartido (etiqueta, split, métricas)
├── data/splits/              # Índices de train/val/test (sin datos brutos)
└── figures/                  # Figuras usadas en este README
```

### 9.2. Datos

Coloca `projects.xlsx` y `SciVocCodes.xlsx` en una carpeta local e indica su ruta:

```bash
export CORDIS_DATA_DIR=/ruta/a/los/datos   # Linux/macOS
set CORDIS_DATA_DIR=C:\ruta\a\los\datos    # Windows
```

Si no se define, se buscan en la carpeta del notebook.

### 9.3. Entorno

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Los notebooks de Transformers están pensados para ejecutarse en **Google Colab con GPU**.

### 9.4. Orden de ejecución

1. `01_target_and_split`: construye la etiqueta y guarda los índices de la partición.
2. `02`–`04`: generan las representaciones y entrenan los modelos.
3. `05_evaluation`: evalúa sobre test y genera las tablas y figuras de la sección 6.
4. `06_extension`.

Semilla global: `RANDOM_STATE = 42`.

---

## 10. Equipo y contribuciones

| Miembro | Contribución principal |
|---|---|
| Marco | Construcción de la etiqueta y partición común; preprocesado y TF-IDF; modelos de Scikit-learn |
| Dani | Representación Word2Vec (entrenamiento, elección de configuración en validación, tratamiento de OOV); Word2Vec + regresión logística; red neuronal en PyTorch (`src/nn_models.py`, con primera capa dispersa para TF-IDF) y su aplicación a TF-IDF, Word2Vec y los embeddings de BERT; repetición con nivel 1 de Word2Vec y BERT |
| Isa | Embeddings contextuales (Transformer congelado); fine-tuning con Hugging Face |
| Adri | Módulo de métricas e intervalos de confianza; análisis de errores; extensión; integración del README |

El análisis exploratorio (§2) lo realizó _TODO_.

---

## 11. Referencias y reconocimiento de autoría

- CORDIS – EU research projects under Horizon 2020: <https://data.europa.eu/data/datasets/cordish2020projects>
- EuroSciVoc – European Science Vocabulary: <https://op.europa.eu/en/web/eu-vocabularies/euroscivoc>
- Bibliotecas: scikit-learn, PyTorch, Hugging Face Transformers, Gensim, spaCy, pandas, matplotlib, seaborn, wordcloud.
- Mikolov, T., Chen, K., Corrado, G. y Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781. (Word2Vec: CBOW y skip-gram.)
- Řehůřek, R. y Sojka, P. (2010). *Software Framework for Topic Modelling with Large Corpora*. LREC Workshop on New Challenges for NLP Frameworks. (Gensim, usado para entrenar Word2Vec.)
- El código de las secciones 1 y 2 del notebook 03 y `src/nn_models.py` se escribió con ayuda de un asistente de IA (Claude, Anthropic) y fue revisado y ejecutado por el equipo.
- _TODO: indicar aquí cualquier fragmento de código externo o material de terceros que se haya utilizado, con su fuente._
