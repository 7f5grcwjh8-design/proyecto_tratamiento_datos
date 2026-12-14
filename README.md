# Análisis temático de proyectos H2020 (CORDIS)

**Proyecto final · Tratamiento de Datos · Máster en Ingeniería de Telecomunicación · UC3M (2026/27)**

Clasificación multiclase de los resúmenes de proyectos de investigación financiados por la Comisión Europea dentro de Horizonte 2020. Cada proyecto se asigna a su categoría temática EuroSciVoc de **segundo nivel** (39 clases). Comparamos tres representaciones del texto (TF-IDF, Word2Vec y embeddings contextuales), varios clasificadores (Scikit-learn, una red neuronal en PyTorch y un Transformer con fine-tuning) y analizamos críticamente dónde y por qué fallan.

---

## Índice

1. [Problema y conjunto de datos](#1-problema-y-conjunto-de-datos)
2. [Análisis exploratorio](#2-análisis-exploratorio)
3. [Protocolo experimental](#3-protocolo-experimental)
4. [Representaciones vectoriales](#4-representaciones-vectoriales)
5. [Modelos](#5-modelos)
6. [Resultados y evaluación comparativa](#6-resultados-y-evaluación-comparativa)
7. [Extensión: ¿qué aporta el texto?](#7-extensión-qué-aporta-el-texto)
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


### 1.2. Construcción de la variable objetivo

Seguimos el criterio fijado en el enunciado:

1. A cada código EuroSciVoc de un proyecto le asignamos su **etiqueta de nivel 2**: subimos por la jerarquía hasta la categoría de nivel 2 de la que cuelga. Los códigos que no llegan al nivel 2 se descartan.
2. **Una etiqueta por proyecto:** se toma la primera categoría que tiene una etiqueta válida de nivel 2.
3. Se descartan los proyectos sin ninguna categoría válida.

En la práctica, el punto 2 se implementa tomando **el primer código EuroSciVoc** de cada proyecto y descartando el proyecto si ese código no alcanza el nivel 2. Si en su lugar se recorrieran todos los códigos hasta encontrar uno válido, se conservarían 31 proyectos más (31.982, 90,40 %). Elegimos la primera interpretación porque es la que reproduce exactamente el punto de control del enunciado.

**Resultado:** se conservan **31.951 proyectos (90,31 %)**, que coincide con el punto de control del enunciado. Quedan **39 clases de nivel 2** y **6 clases de nivel 1**. El nivel 1 se usa como experimento de control.

### 1.3. El coste de la simplificación

Pasar de multietiqueta a etiqueta única es una decisión de modelado que condiciona la interpretación de los resultados:

| | Nivel 2 | Nivel 1 |
|---|---|---|
| Proyectos inequívocos (todos sus términos en la misma clase) | 32,2 % | 47,2 % |
| Proyectos cuya etiqueta cambiaría si se eligiera la categoría que más se repite entre sus términos (en vez de la primera) | 12,1 % | 11,5 % |

Por tanto **existe un techo**: buena parte de los desacuerdos entre clasificador y etiqueta se deben a haber elegido arbitrariamente una de las varias áreas reales del proyecto. Además, las etiquetas se sugirieron con herramientas automáticas de NLP aplicadas al mismo texto que usamos como entrada, así que una puntuación muy alta debe interpretarse con cautela.

---

## 2. Análisis exploratorio

Notebook: [`00_eda.ipynb`](notebooks/00_eda.ipynb).

### 2.1. Descripción general

- 35.378 instancias y 19 variables. El texto (`summary`) está completo.
- `euroSciVocCode` falta en el ~9,4 % de los proyectos, que no pueden tener etiqueta.
- En `publicationID`/`patentID`, un nulo significa *ninguna publicación/patente*, no un dato ausente.
- Calidad de datos: 25 resúmenes duplicados, 28 resúmenes con menos de 20 palabras y una celda de `publicationID` truncada por el límite de caracteres de Excel. Con la partición común, solo 6 resúmenes de test (0,1 %) aparecen también en train, así que la fuga por duplicados es despreciable.

### 2.2. Distribución de clases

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

**Las clases están muy desequilibradas.** La mayor (*biological sciences*) reúne 3.462 proyectos, el 10,8 % del total, y la menor (*other medical sciences*) solo 9, el 0,03 %: unas 385 veces menos. La mitad de las clases (19 de 39) tiene menos del 1 % de los proyectos. Por eso:

- al repartir los proyectos entre train, validación y test, cada conjunto **mantiene la misma proporción de cada clase** que el total (§3);
- medimos con **macro-F1**, que da el mismo peso a todas las clases, y con el desglose por clase.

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
![Proyectos por año de inicio](figures/eda_year.png)
![Proyectos por país coordinador y participante](figures/eda_country.png)

### 2.5. Análisis preliminar del texto

Los términos más frecuentes son genéricos (*project*, *new*, *research*, *based*, *data*…). Se comportan como **stopwords de dominio**: 15 términos aparecen en más del 25 % de los documentos. En cambio, los términos característicos de cada clase son muy específicos, lo que sugiere que TF-IDF debería funcionar bien si se eliminan las palabras que aparecen en demasiados resúmenes (parámetro `max_df`).

![Nube de palabras](figures/eda_wordcloud.png)

**Ejemplos por clase.** Un proyecto al azar de siete clases de distinto tamaño (de la mayor a la menor):

| Clase (nivel 2) | Proyecto | ¿Encaja el resumen con la etiqueta? |
|---|---|---|
| *biological sciences* | DNA DS: almacenamiento de datos digitales en ADN | En parte: es biología molecular aplicada a la informática |
| *computer and information sciences* | GLIOHAB: imagen multiparamétrica de glioblastomas para decidir el tratamiento | En parte: también es medicina |
| *physical sciences* | NEXT: núcleos pesados ricos en neutrones | Sí |
| *social geography* | GEM in-wheel: motor eléctrico integrado en la rueda | No a simple vista: el resumen habla de un motor; la etiqueta viene de la parte de movilidad urbana |
| *civil engineering* | PASSME: sistemas de aeropuerto para reducir el tiempo de viaje | Sí |
| *chemical engineering* | CO2LIFE: fijación biomimética de CO₂ | Sí |
| *other medical sciences* | PyroProf: perfil químico de explosivos para investigación forense | En parte: también es química |

Los ejemplos confirman lo que se vio en §1.3: muchos proyectos son interdisciplinares, y la etiqueta (la primera de sus categorías) no siempre es la que un lector elegiría a partir del resumen. Notebook 00, §4.1.

---

## 3. Protocolo experimental

- **Partición:** train / validación / test (70 / 15 / 15), con **la misma proporción de cada clase de nivel 2 en los tres conjuntos** que en el total, y con semilla fija (`RANDOM_STATE = 42`). Los índices se guardan en `data/splits/` para que **todos los experimentos usen exactamente los mismos conjuntos**.

| Conjunto | Nº proyectos | % |
|---|---|---|
| Entrenamiento | 22.365 | 70,0 % |
| Validación | 4.793 | 15,0 % |
| Test | 4.793 | 15,0 % |

Las 39 clases están presentes en los tres conjuntos. Al mantener las proporciones del nivel 2 también queda bien repartido el nivel 1, porque cada clase de nivel 2 cuelga de una única raíz.

- **Selección de hiperparámetros:** solo con el conjunto de validación (o validación cruzada sobre train). El test se usa **una única vez**, para la evaluación final.
- **Ajustes solo con train:** el vocabulario TF-IDF, los embeddings Word2Vec (si se entrenan) y cualquier escalado se ajustan exclusivamente con el conjunto de entrenamiento.
- **Métricas:** accuracy, **macro-F1** (métrica principal, porque las clases están muy desequilibradas), weighted-F1 y desglose por clase (precisión, *recall* y F1).
- **Incertidumbre:** cada métrica se da con un **intervalo de confianza al 95 % calculado por *bootstrap***. El test tiene 4.793 proyectos; con otros 4.793 la métrica saldría algo distinta, y el intervalo mide cuánto. Como no tenemos más datos, el *bootstrap* los simula: se generan 1.000 conjuntos de test nuevos, cada uno sacando al azar 4.793 proyectos del test original **con reemplazo** (un mismo proyecto puede salir varias veces y otro ninguna), y se calcula la métrica en cada uno. El intervalo va del percentil 2,5 al 97,5 de esos 1.000 valores, es decir, deja fuera el 2,5 % más bajo y el 2,5 % más alto (por eso se llama *bootstrap percentil*). Para comparar dos modelos usamos un **bootstrap pareado**: en cada réplica se remuestrean los mismos proyectos para ambos modelos y se calcula la diferencia de macro-F1. La diferencia es significativa si su IC 95 % no contiene el 0. Este criterio es más adecuado que comprobar si los dos IC individuales se solapan, porque ambos modelos aciertan y fallan en muchos proyectos comunes. Solo interpretamos las diferencias significativas (ver [6.3](#63-son-significativas-las-diferencias)). Implementación: [`src/metrics.py`](src/metrics.py).
- **Una sola evaluación común:** cada modelo guarda sus predicciones de validación y test en `results/preds_<modelo>_<split>.csv` ([`src/results.py`](src/results.py)). El notebook [`05_evaluation`](notebooks/05_evaluation.ipynb) las evalúa todas con el mismo código, elige la mejor configuración **por macro-F1 en validación** y solo entonces mira el test.

---

## 4. Representaciones vectoriales

### 4.1. Preprocesado y TF-IDF

Notebook: [`notebooks/02_tfidf_sklearn.ipynb`](notebooks/02_tfidf_sklearn.ipynb). Código del preprocesado: [`src/preprocessing.py`](src/preprocessing.py).

| Decisión | Valor elegido | Justificación |
|---|---|---|
| Tokenización | spaCy `en_core_web_sm` (sin *parser* ni NER) | Gestiona guiones y acrónimos mejor que una expresión regular. *Parser* y NER no se usan. |
| Minúsculas | Sí | Reduce el vocabulario. La pérdida de distinciones como *US*/*us* es irrelevante para la temática. |
| Stopwords | Lista estándar de spaCy + eliminar los términos que aparecen en demasiados resúmenes (`max_df`) | Así se quitan las stopwords de dominio (*research*, *aim*, *provide*, *base*… aparecen en más del 40 % de los resúmenes) sin enumerarlas a mano. |
| Tokens eliminados | No alfabéticos (puntuación, números) y de ≤ 2 caracteres | No aportan información temática. |
| Lematización / stemming | Lematización (spaCy) | Produce palabras reales, lo que hace interpretables los términos más relevantes de cada clase. Efecto curioso: spaCy lematiza *data* como *datum*. |
| `min_df` / `max_df` | 3 / 0,25 | Elegidos en validación (ver §5.1). |
| `ngram_range` | (1, 2) | Elegido en validación: los bigramas mejoran ~0,03 el macro-F1 (*machine learning*, *climate change*…). |
| `sublinear_tf` | Sí | 1 + log(tf): repetir un término muchas veces no multiplica su peso. |
| Tamaño del vocabulario | 225.745 términos | Matriz dispersa: solo ~0,6 % de entradas distintas de cero con unigramas. |

Tras el preprocesado, los resúmenes pasan de 265 palabras de media a 156 lemas. El vectorizador se ajusta **solo con el conjunto de entrenamiento**. La lematización se aplica a cada documento de forma independiente, así que hacerla antes de partir los datos no introduce fuga de información.

### 4.2. Word2Vec

Notebook: [`notebooks/03_word2vec_pytorch.ipynb`](notebooks/03_word2vec_pytorch.ipynb), sección 1.

- **Embeddings entrenados sobre el corpus**, solo con los 22.365 resúmenes de **train** (3,5 millones de tokens). No usamos vectores preentrenados: el vocabulario es muy técnico (*qubit*, *photovoltaic*, *pertussis*…) y muchos de estos términos faltarían en un modelo general. A cambio, 22.365 resúmenes es un corpus pequeño para estimar buenos embeddings.
- **Entrada:** los mismos lemas que el TF-IDF (§4.1), sin bigramas.
- **Hiperparámetros:** `window = 5`, `min_count = 5`, 10 épocas. Vocabulario resultante: 22.787 palabras. La dimensión, el algoritmo (CBOW o skip-gram) y la forma de promediar se eligieron en validación (tabla inferior).
- **Vector de documento:** media de los embeddings de sus palabras, **ponderada por el IDF** de cada palabra (calculado solo con train). Así los términos específicos pesan más que los genéricos (*project*, *research*), que en una media simple diluyen el vector.
- **Palabras fuera de vocabulario (OOV):** se ignoran al promediar. Un documento sin ninguna palabra conocida se representa con un vector de ceros.

| Conjunto | Tokens OOV | Documentos sin ningún token útil |
|---|---|---|
| Train | 2,59 % | 1 |
| Validación | 3,58 % | 0 |
| Test | 3,53 % | 0 |

Las palabras OOV son las que aparecen menos de 5 veces en train. En validación y test hay algo más porque contienen palabras que Word2Vec no ha visto. El único documento vacío es un resumen de una sola palabra.

- **Reproducibilidad:** Word2Vec se entrena con un solo hilo (`workers = 1`), semilla fija y una función de hash estable (MD5). Con el `hash()` por defecto de Python, que cambia en cada sesión, los vectores serían distintos en cada ejecución aunque se fije la semilla.
- **Estandarización:** los vectores se estandarizan (`StandardScaler`, ajustado solo con train) antes de cualquier clasificador.

**Elección de la configuración.** Se entrenaron 4 modelos Word2Vec (dimensión 100 o 300 × CBOW o skip-gram) y, para cada uno, dos formas de promediar. Cada una de las 8 representaciones se evaluó con el mismo clasificador fijo (regresión logística, `C = 1`, `class_weight = balanced`), de modo que las diferencias se deben solo a la representación.

| Dimensión | Algoritmo | Promedio | Macro-F1 val | Accuracy val | Entrenamiento (s) |
|---|---|---|---|---|---|
| **300** | **skip-gram** | **ponderado IDF** | **0,288** | **0,386** | 401 |
| 100 | skip-gram | ponderado IDF | 0,280 | 0,370 | 252 |
| 300 | CBOW | ponderado IDF | 0,276 | 0,379 | 106 |
| 300 | skip-gram | simple | 0,274 | 0,373 | 401 |
| 100 | skip-gram | simple | 0,270 | 0,360 | 252 |
| 100 | CBOW | ponderado IDF | 0,268 | 0,359 | 125 |
| 300 | CBOW | simple | 0,265 | 0,364 | 106 |
| 100 | CBOW | simple | 0,255 | 0,348 | 125 |

Tabla completa: [`results/w2v_config_val_search.csv`](results/w2v_config_val_search.csv).

- **La media ponderada por IDF mejora siempre**, en torno a +0,01 de macro-F1 en las cuatro parejas.
- **Skip-gram supera a CBOW** con la misma dimensión, a costa de tardar entre 2 y 4 veces más.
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

### 4.3. Embeddings contextuales (Transformer sin ajustar)

Notebook: [`04_transformers.ipynb`](notebooks/04_transformers.ipynb). Funciones auxiliares: [`src/contextual_embeddings.py`](src/contextual_embeddings.py).

Comparamos `google-bert/bert-base-uncased` y `allenai/scibert_scivocab_uncased` como extractores sin ajustar: sus pesos no se modifican, solo se usan para obtener los vectores. Ambos reciben el `summary` original, sin lematización ni eliminación de stopwords. De su última capa obtenemos dos representaciones de 768 dimensiones: el vector de `[CLS]` y la media de los tokens de contenido, excluyendo padding y tokens especiales. Ambos poolings se calculan en una misma pasada, con el modelo en modo evaluación y sin gradientes.

Las longitudes se midieron sobre train con cada tokenizador. Superaban 512 posiciones el 0,09 % de los documentos con BERT y el 0,06 % con SciBERT; el truncamiento suponía perder aproximadamente el 0,03 % y el 0,02 % del contenido total, respectivamente. Fijamos por ello un máximo de 512 posiciones, incluidos los tokens especiales, con truncamiento y padding dinámico. Esta pequeña pérdida global puede concentrarse en algunos documentos largos.

Seleccionamos la representación mediante una regresión logística fija (`C=1`, `class_weight="balanced"`, `max_iter=1000`), precedida de un `StandardScaler` ajustado solo con train. El criterio fue macro-F1 de validación:

| Modelo (sin ajustar) | Pooling | Macro-F1 val |
|---|---|---:|
| BERT | CLS | 0,2191 |
| BERT | Mean | **0,2735** |
| SciBERT | CLS | 0,2252 |
| SciBERT | Mean | 0,2672 |

![Comparación de embeddings sin ajustar](figures/isa_embeddings_val.png)

Seleccionamos **BERT + mean pooling** por su mayor puntuación observada. La diferencia respecto a SciBERT + mean es pequeña y no demuestra superioridad estadística. Posteriormente ajustamos la regresión logística sobre esa representación: entre ocho combinaciones de `C` y ponderación, ganó `C=0.01`, sin ponderación, con macro-F1 de validación **0,3149**. Todos los ajustes finales terminaron sin avisos de convergencia.

La extracción se realizó en una Tesla T4 de Colab, con batches de 8. Train y validación requirieron aproximadamente 764 s para BERT y 687 s para SciBERT, excluyendo escritura y validación de archivos. Los embeddings seleccionados se entregan en `bert_train.npz`, `bert_val.npz` y `bert_test.npz`, con claves `projectID` y `embeddings`, tipo `float32` y sin estandarizar. Las predicciones de la regresión logística están en `results/preds_bert_mean_logreg_{val,test}.csv`.

Como control de nivel 1, repetimos BERT mean y la misma regresión logística
seleccionada (`C=0.01`, sin ponderación), cambiando únicamente las etiquetas
a las seis categorías superiores y manteniendo las particiones comunes.
En validación obtenemos accuracy **0,6453**, macro-F1 **0,5671** y
weighted-F1 **0,6424**, sin avisos de convergencia (160 iteraciones).
Las predicciones están en `results/preds_bert_mean_logreg_l1_{val,test}.csv`
y la configuración en `results/bert_mean_logreg_l1_metadata.json`.
El control `GUARDAR_LOGREG_L1` del notebook 04 permite reproducir este
experimento con los NPZ originales; las nuevas salidas se guardan en
`results/transformers/reproduccion/nivel1/`. Test se evalúa en el notebook 05.

Las revisiones de los modelos, la búsqueda y los detalles de ejecución están documentados en [`results/transformers/EXPERIMENTOS.md`](results/transformers/EXPERIMENTOS.md).

---

## 5. Modelos

### 5.1. Scikit-learn

Notebook: [`notebooks/02_tfidf_sklearn.ipynb`](notebooks/02_tfidf_sklearn.ipynb). Búsqueda: [`src/sklearn_models.py`](src/sklearn_models.py).

**Modelos.** Sobre TF-IDF probamos tres clasificadores:
- **SVM lineal** (`LinearSVC`): los modelos lineales son la opción natural con vectores dispersos de alta dimensión.
- **Regresión logística** multinomial (`saga`).
- **Complement Naive Bayes**: variante de NB pensada para texto con clases desequilibradas, usada como referencia barata.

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
- **Ponderar la pérdida no ayuda con Word2Vec.** Sin ponderar gana en 6 de las 8 parejas, y ponderar baja siempre la accuracy (de ~0,48 a ~0,41), porque la red predice más a menudo las clases pequeñas y se equivoca más en las grandes. Es lo mismo que observamos con la regresión logística sobre Word2Vec (notebook 03, sección 1.5) y lo contrario que con TF-IDF.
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
| Word2Vec | Regresión logística (notebook 03, sección 1.5) | `C = 0,1`, sin ponderar | 0,317 | 0,458 |
| Word2Vec | **MLP** | 512 neuronas, `dropout = 0,5`, tasa 0,001, sin ponderar, 30 épocas | **0,357** | 0,479 |
| TF-IDF | SVM lineal (§5.1) | `C = 1`, `class_weight = balanced` | **0,435** | 0,546 |
| TF-IDF | MLP | 256 neuronas, `dropout = 0,5`, tasa 0,001, ponderada, 6 épocas | 0,389 | 0,519 |
| BERT sin ajustar (*mean pooling*) | MLP | 256 neuronas, `dropout = 0,3`, tasa 0,001, sin ponderar, 14 épocas | 0,331 | 0,452 |

Sobre Word2Vec, la red mejora a la regresión logística en unos 0,04 puntos de macro-F1 en validación. Parte de esa ventaja puede deberse al sesgo de selección descrito arriba; la comparación definitiva se hace en test (§6.1). Sobre TF-IDF ocurre lo contrario: la red queda 0,046 por debajo de la SVM lineal (ver abajo). Sobre los embeddings contextuales sin ajustar, la red (0,331) queda ligeramente por debajo de la red sobre Word2Vec (0,357), con una diferencia del orden de la incertidumbre de validación (ver abajo).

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

**MLP sobre embeddings contextuales (BERT sin ajustar).** Embeddings calculados por Isabel (§4.3): `google-bert/bert-base-uncased` sin *fine-tuning*, *mean pooling* de la última capa excluyendo *padding* y tokens especiales, hasta 512 tokens, sobre el resumen original (768 dimensiones). Antes de entrenar se comprueban las huellas SHA-256 de los archivos frente a `metadata.json`, que los identificadores coinciden con la partición común y que no hay valores no finitos; las etiquetas se asocian por `projectID`, respetando el orden de los vectores. Se estandarizan con un `StandardScaler` ajustado solo con train y se aplica la misma búsqueda de 16 configuraciones que con Word2Vec. Tabla: [`results/ctx_mlp_val_search.csv`](results/ctx_mlp_val_search.csv).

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

- **BERT sin ajustar no mejora a Word2Vec:** 0,331 frente a 0,357 en nivel 2, una diferencia del orden de la incertidumbre de validación (±0,027), y prácticamente un empate en nivel 1 (0,594 frente a 0,593). Con el clasificador fijo de referencia ocurría lo mismo (0,273 frente a 0,288). Un modelo de 110 millones de parámetros preentrenado con texto general, usado como extractor sin *fine-tuning*, no captura mejor estas categorías que unos vectores entrenados con el propio corpus. El *mean pooling* de 512 tokens también promedia y diluye el contenido, como la media de Word2Vec.
- La comparación relevante para BERT es con el *fine-tuning* (§5.3), en el que los pesos del Transformer sí se adaptan a las etiquetas.

### 5.3. Fine-tuning de un Transformer

Notebook: [`04_transformers.ipynb`](notebooks/04_transformers.ipynb). Funciones auxiliares: [`src/transformer_finetuning.py`](src/transformer_finetuning.py).

Este experimento es independiente de los embeddings sin ajustar: partimos de BERT base uncased, añadimos una cabeza de clasificación de 39 categorías y actualizamos todos sus parámetros. Utilizamos los textos originales y las mismas particiones. Los códigos EuroSciVoc se convierten en índices consecutivos durante el entrenamiento y se recuperan antes de guardar las predicciones.

Comparamos dos entrenamientos independientes: **FT1**, con CrossEntropy estándar, y **FT2**, con CrossEntropy ponderada. Los pesos de clase de FT2 se calculan exclusivamente con train mediante `w_c = N / (39 · n_c)`. En ambos experimentos se suman las pérdidas y se normalizan por el número de ejemplos del lote acumulado.

El protocolo común fue: AdamW, learning rate `2e-5`, weight decay `0.01`, máximo de 3 épocas, batch físico 8, acumulación de 4 batches —batch efectivo habitual de 32—, 210 pasos de warmup y descenso lineal del learning rate. Se utilizaron FP16, longitud máxima 512, padding dinámico y semilla 42. La evaluación y el guardado se realizaron por época, con selección por macro-F1 de validación y early stopping con paciencia de dos evaluaciones.

| Experimento | Mejor época | Accuracy val | Macro-F1 val | Weighted-F1 val |
|---|---:|---:|---:|---:|
| FT1: pérdida estándar | 3 | **0,5854** | 0,3487 | **0,5673** |
| FT2: pérdida ponderada | 3 | 0,4736 | **0,3870** | 0,4781 |

![Curvas del fine-tuning](figures/isa_finetuning_curvas.png)

Seleccionamos **FT2** por su mayor macro-F1 de validación, aunque obtiene menor accuracy. Ambos experimentos mejoraron hasta la última época permitida; estos resultados no demuestran convergencia ni un óptimo global. Las pérdidas estándar y ponderada tienen distinta ponderación y no se comparan directamente para seleccionar el modelo.

Los entrenamientos se ejecutaron en una Tesla T4 de Colab y duraron aproximadamente 28 min 30 s y 28 min 19 s, incluyendo validaciones y guardados de checkpoints. Se verificó la restauración completa de los pesos del checkpoint seleccionado.

Las predicciones finales se guardan en `results/preds_bert_ft_ponderada_{val,test}.csv`, con columnas `projectID`, `y_true`, `y_pred` y códigos EuroSciVoc originales. La evaluación conjunta de test corresponde al notebook 05; test no intervino en ninguna selección.

El protocolo, los historiales por época y la comparación están en [`results/transformers/finetuning/`](results/transformers/finetuning/). Las versiones, revisiones y comprobaciones se detallan en [`EXPERIMENTOS.md`](results/transformers/EXPERIMENTOS.md).

---

## 6. Resultados y evaluación comparativa

Notebook: [`05_evaluation`](notebooks/05_evaluation.ipynb). Todas las cifras son sobre **test** (4.793 proyectos), que solo se usa aquí. La mejor configuración se elige **por macro-F1 en validación** antes de mirar el test.

### 6.1. Comparación de representaciones y modelos (nivel 2, test)

| Representación | Modelo | Accuracy | Macro-F1 [IC 95 %] | Weighted-F1 | Macro-F1 val |
|---|---|---|---|---|---|
| — | Baseline (clase mayoritaria) | 0,108 | 0,005 [0,005–0,005] | 0,021 | 0,005 |
| — | Baseline (aleatorio estratificado) | 0,058 | 0,024 [0,021–0,027] | 0,057 | 0,026 |
| TF-IDF | **SVM lineal** | **0,532** | **0,391 [0,373–0,416]** | **0,530** | **0,435** |
| TF-IDF | Regresión logística | 0,524 | 0,375 [0,357–0,398] | 0,519 | 0,398 |
| TF-IDF | Complement NB | 0,470 | 0,273 [0,256–0,293] | 0,449 | 0,283 |
| TF-IDF | MLP (PyTorch) | 0,505 | 0,367 [0,349–0,392] | 0,502 | 0,389 |
| Word2Vec | Regresión logística | 0,450 | 0,301 [0,285–0,322] | 0,442 | 0,317 |
| Word2Vec | MLP (PyTorch) | 0,468 | 0,324 [0,307–0,347] | 0,462 | 0,357 |
| Embeddings contextuales (BERT, *mean pooling*) | Regresión logística | 0,462 | 0,303 [0,288–0,323] | 0,452 | 0,315 |
| Embeddings contextuales (BERT, *mean pooling*) | MLP (PyTorch) | 0,451 | 0,308 [0,288–0,332] | 0,442 | 0,331 |
| — | BERT con *fine-tuning* (pérdida ponderada) | 0,471 | 0,381 [0,363–0,404] | 0,476 | 0,387 |

![Comparación de macro-F1](figures/comparison_macro_f1.png)

- **La mejor configuración en validación es TF-IDF + SVM lineal**, y también es la de mayor macro-F1 en test. Pero **no gana a todos**: frente al BERT con *fine-tuning* la diferencia (+0,010) es un **empate** según el bootstrap pareado (§6.3).
- **Hay tres escalones claros.** Arriba, la SVM, el *fine-tuning*, la regresión logística y el MLP sobre TF-IDF (0,37–0,39). En medio, los cuatro modelos sobre vectores densos (Word2Vec y embeddings contextuales sin ajustar, con regresión logística o MLP), entre 0,30 y 0,32 y de 0,07 a 0,09 por debajo de la SVM. Abajo, Complement NB (0,27).
- **La red neuronal ayuda con vectores densos, pero no con TF-IDF.** Sobre Word2Vec, el MLP mejora a la regresión logística (0,324 frente a 0,301; en validación, 0,357 frente a 0,317), y sobre BERT sin ajustar, ligeramente (0,308 frente a 0,303). Con 300–768 dimensiones densas, una capa oculta puede combinar dimensiones de forma no lineal. Con TF-IDF ocurre lo contrario (§6.3).
- **BERT usado tal cual, sin ajustarlo a la tarea, no supera a Word2Vec.** Un vector denso de 768 dimensiones, promediado sobre todo el resumen y no adaptado a la tarea, pierde los términos muy específicos que distinguen 39 disciplinas. En cambio, TF-IDF los conserva como columnas individuales. Cuando BERT se ajusta a la tarea (*fine-tuning*), sube de 0,30–0,31 a 0,38 y alcanza a TF-IDF, con un coste de cómputo muy superior (≈ 30 min de GPU por entrenamiento, §5.3).
- **Accuracy frente a macro-F1.** El *fine-tuning* con pérdida ponderada tiene un macro-F1 similar al de la SVM, pero una accuracy 0,06 menor (0,471 frente a 0,532). La pérdida ponderada desplaza predicciones hacia las clases pequeñas, a costa de fallar más en las grandes. En todos los modelos, la accuracy es claramente mayor que el macro-F1: aciertan mucho más en las clases grandes que en las pequeñas (§6.4).
- **Validación frente a test.** El macro-F1 de la SVM baja de 0,435 en validación a 0,391 en test. Es lo esperable: se eligió por ser la mejor entre 64 combinaciones, así que su resultado en validación es optimista. En el *fine-tuning*, que solo compitió entre dos entrenamientos, la caída es mínima (0,387 → 0,381). A eso se suma la variabilidad de muestreo: el IC 95 % del macro-F1 es de unos ±0,02 (§6.3).

### 6.2. Nivel 1 frente a nivel 2

¿Cambia el ranking de las tres representaciones si clasificamos en 6 grandes áreas (nivel 1) en vez de en 39 disciplinas (nivel 2)? Para cada representación tomamos su mejor modelo **elegido en validación en cada nivel** (en ambos niveles resulta ser la SVM para TF-IDF y el MLP para Word2Vec y para BERT sin ajustar) y lo evaluamos en test.

| Representación | Macro-F1 nivel 2 [IC 95 %] | Macro-F1 nivel 1 [IC 95 %] | Ranking nivel 2 | Ranking nivel 1 |
|---|---|---|---|---|
| TF-IDF (SVM lineal) | 0,391 [0,373–0,416] | 0,627 [0,606–0,647] | 1 | 1 |
| Word2Vec (MLP) | 0,324 [0,307–0,347] | 0,592 [0,570–0,613] | 2 (empate con BERT) | 2 |
| Embeddings contextuales (BERT + MLP) | 0,308 [0,288–0,332] | 0,559 [0,539–0,579] | 2 (empate con Word2Vec) | 3 |
| Baseline (aleatorio estratificado) | 0,024 [0,021–0,027] | 0,168 [0,158–0,178] | — | — |

Diferencias con bootstrap pareado (mismo criterio que en §6.3):

| Comparación | Nivel 2 | Nivel 1 |
|---|---|---|
| TF-IDF − Word2Vec | +0,067 [+0,047; +0,087] → significativa | +0,035 [+0,016; +0,053] → significativa |
| Word2Vec − BERT sin ajustar | +0,016 [−0,004; +0,039] → **empate** | +0,033 [+0,015; +0,049] → significativa |

Cálculo: notebook 05, sección 3; tabla en [`results/levels_pairwise.csv`](results/levels_pairwise.csv).

- **El ranking no cambia en lo esencial: TF-IDF es la mejor representación en los dos niveles.** Lo único que cambia es que, en nivel 2, Word2Vec y BERT sin ajustar están empatados, y en nivel 1 Word2Vec queda claramente por delante.
- **La ventaja de TF-IDF se reduce a la mitad en nivel 1** (de 0,067 a 0,035 sobre Word2Vec). Tiene sentido: distinguir 39 disciplinas exige términos muy específicos, que TF-IDF conserva y el promedio de vectores densos diluye. Para separar 6 grandes áreas basta con el «tema general» del resumen, que los vectores densos sí capturan.
- **Con 6 clases en lugar de 39 el macro-F1 sube mucho** (TF-IDF, de 0,39 a 0,63). Parte de la subida es mecánica (hay menos clases entre las que equivocarse y ninguna con muy pocos ejemplos), pero también refleja que muchas confusiones de nivel 2 ocurren dentro de la misma raíz (§6.5): al pasar a nivel 1 dejan de contar como errores.

### 6.3. ¿Son significativas las diferencias?

Con un test de **4.793 proyectos**, el IC 95 % del macro-F1 de la mejor configuración tiene una semianchura de **±0,022**. Es el orden de magnitud de una diferencia que podemos detectar: diferencias de unas pocas milésimas no significan nada.

Para comparar dos modelos no basta con mirar si sus IC se solapan: ambos se evalúan sobre los mismos proyectos y aciertan y fallan en muchos de ellos a la vez. Usamos el **bootstrap pareado** (§3): una diferencia es significativa si su IC 95 % no contiene el 0. Las diferencias no significativas se reportan como **empates**.

| TF-IDF + SVM lineal frente a… | Δ macro-F1 [IC 95 %] | ¿Significativa? |
|---|---|---|
| BERT con *fine-tuning* (ponderada) | +0,010 [−0,011; +0,033] | **No: empate** |
| TF-IDF + regresión logística | +0,016 [+0,004; +0,030] | Sí, pero pequeña |
| TF-IDF + MLP (PyTorch) | +0,024 [+0,011; +0,039] | Sí, pero pequeña |
| Word2Vec + MLP (PyTorch) | +0,067 [+0,047; +0,087] | Sí |
| BERT sin ajustar + MLP (PyTorch) | +0,083 [+0,058; +0,109] | Sí |
| BERT sin ajustar + regresión logística | +0,088 [+0,068; +0,110] | Sí |
| Word2Vec + regresión logística | +0,090 [+0,071; +0,111] | Sí |
| TF-IDF + Complement NB | +0,118 [+0,098; +0,140] | Sí |
| Baseline (aleatorio estratificado) | +0,367 [+0,349; +0,393] | Sí |

- **TF-IDF + SVM y el *fine-tuning* de BERT están empatados.** No podemos afirmar que uno sea mejor que el otro con este test. Para este problema, el modelo lineal sobre TF-IDF consigue lo mismo que el Transformer ajustado, siendo mucho más barato e interpretable.
- **Las ventajas sobre la regresión logística y el MLP son reales, pero pequeñas** (0,016–0,024), y hay que matizarlas: la regresión logística no llegó a converger y su mejor `C` estaba en el borde de la rejilla (§5.1). El MLP usa el mismo TF-IDF, así que la capa oculta no aporta nada sobre el modelo lineal. Es habitual en texto con vectores dispersos de muy alta dimensión: un clasificador lineal ya tiene capacidad de sobra.
- **Todos los modelos sobre vectores densos quedan claramente por debajo** (entre 0,067 y 0,090 menos que la SVM). Entre ellos, el mejor Word2Vec y el mejor BERT sin ajustar están empatados en nivel 2 (§6.2).

### 6.4. Desglose por clase

![F1 por clase](figures/per_class_f1.png)

**Sí: las clases minoritarias son las peores.** La correlación de Spearman entre el número de ejemplos de entrenamiento de una clase y su F1 en test es **ρ = 0,82**.

- Las clases grandes (más de 1.000 ejemplos de entrenamiento) tienen un F1 de entre 0,48 y 0,63.
- Las **5 clases más pequeñas tienen F1 = 0**: *media and communications*, *agricultural biotechnology*, *environmental biotechnology*, *veterinary sciences* y *other medical sciences*. Tienen entre 7 y 29 ejemplos de entrenamiento y entre 1 y 6 en test.
- El F1 de esas clases es muy poco fiable: con 1–6 proyectos en test, acertar uno más o uno menos lo cambia por completo. Además, como el macro-F1 da el mismo peso a cada clase, esas 5 clases (el 0,4 % del test) pesan mucho: si tuvieran el F1 medio de las demás (0,45), el macro-F1 subiría de 0,39 a 0,45.

Detalle completo: [`results/per_class_best_l2.csv`](results/per_class_best_l2.csv).

### 6.5. Análisis de errores

![Matriz de confusión de la mejor configuración](figures/confusion_matrix_best.png)

La matriz está normalizada por filas y agrupa las clases por su raíz de nivel 1. Los recuadros rojos delimitan los bloques de categorías hermanas. Implementación: [`src/errors.py`](src/errors.py).

| Modelo | Tasa de error | % hermanas | % hermanas (azar) | % etiqueta descartada | % hermana o descartada |
|---|---|---|---|---|---|
| TF-IDF + SVM lineal | 46,8 % | 33,4 % | 21,1 % | **56,4 %** | **69,8 %** |
| TF-IDF + regresión logística | 47,6 % | 33,5 % | 21,7 % | 56,4 % | 70,0 % |
| TF-IDF + MLP (PyTorch) | 49,5 % | 34,2 % | 21,4 % | 54,4 % | 69,0 % |
| TF-IDF + Complement NB | 53,0 % | 33,8 % | 22,9 % | 50,8 % | 66,2 % |
| BERT con *fine-tuning* (ponderada) | 52,9 % | 35,0 % | 19,6 % | 47,9 % | 65,0 % |
| Word2Vec + MLP (PyTorch) | 53,2 % | 34,4 % | 21,9 % | 50,6 % | 66,0 % |
| BERT sin ajustar + MLP (PyTorch) | 54,9 % | 35,0 % | 21,7 % | 47,3 % | 64,9 % |
| BERT sin ajustar + regresión logística | 53,8 % | 34,8 % | 22,0 % | 48,2 % | 65,0 % |
| Word2Vec + regresión logística | 55,0 % | 34,5 % | 22,3 % | 48,2 % | 64,9 % |
| Baseline (aleatorio estratificado) | 94,2 % | 21,8 % | 21,8 % | 6,4 % | 26,3 % |

- **¿Entre categorías hermanas o no relacionadas?** El 33 % de los errores de la SVM caen en una categoría hermana (misma raíz de nivel 1). Si los errores se repartieran al azar, con la misma frecuencia de predicción de cada clase, cabría esperar un 21 %. El modelo se equivoca entre hermanas más de lo que tocaría por azar, pero dos de cada tres errores siguen siendo entre raíces distintas.
- **Pero «no relacionadas» según la taxonomía no significa «no relacionadas» de verdad.** Las confusiones más frecuentes entre raíces distintas son *biological sciences* → *basic medicine* (41 casos), *computer and information sciences* → *electrical engineering* (37) y *electrical engineering* → *computer and information sciences* (30). Son áreas muy próximas, pero EuroSciVoc las pone bajo raíces distintas (ciencias naturales frente a ciencias médicas, o frente a ingeniería).
- **¿Ambigüedad de la etiqueta o fallo del modelo?** En el **56 %** de los errores, la clase predicha es **una de las otras categorías de nivel 2 del propio proyecto**, de las descartadas al quedarnos solo con la primera. En test, el 68,8 % de los proyectos tiene más de una categoría de nivel 2. Esos errores no son fallos reales del modelo, sino una consecuencia de convertir el problema en uno de etiqueta única (§1.3).
- **En total, el 70 % de los errores se explican por la taxonomía o por la etiqueta** (hermana o etiqueta descartada). En el baseline aleatorio solo ocurre en el 26 %.
- **El patrón se repite en todos los modelos**, con un matiz. Entre el 65 % y el 70 % de los errores de cualquier modelo son hermana o etiqueta descartada, pero en los modelos TF-IDF la etiqueta descartada pesa más (54–56 %, sin contar Complement NB) que en los densos: Word2Vec, BERT sin ajustar y *fine-tuning* (47–51 %). Una posible explicación es que TF-IDF se apoya en términos literales, que coinciden con los nombres de varios conceptos EuroSciVoc del proyecto (§5.1). Así, cuando falla, suele elegir otra de sus etiquetas reales.
- **Cota del techo.** Si contamos como acierto predecir *cualquiera* de las categorías de nivel 2 del proyecto, la accuracy de la SVM sube de **0,532 a 0,796** (+0,26). Con el resto de modelos la ganancia es parecida (+0,25 a +0,27; el *fine-tuning* pasa de 0,471 a 0,724). Es una cota optimista (el modelo no tiene por qué haber elegido «bien» entre ellas), pero muestra que buena parte del error medido viene de la etiqueta y no del clasificador.

Ejemplos cualitativos (notebook 05, §5.4): el proyecto *eCAP*, una herramienta software para planificar la red eléctrica, tiene como etiqueta *environmental engineering* y el modelo predice *computer and information sciences*, que es su otra categoría. En cambio, *MIRed Streak* (una cámara de infrarrojo medio para procesos ultrarrápidos) es *chemical sciences* y el modelo predice *physical sciences*: es un error real, aunque comprensible a partir del resumen.

---

## 7. Extensión: ¿qué aporta el texto?

Notebook: [`06_extension`](notebooks/06_extension.ipynb). Variables: [`src/metadata.py`](src/metadata.py).

**Pregunta.** ¿Cuánto de lo que consigue un modelo de texto podría obtenerse **sin leer el resumen**, solo con las variables administrativas del proyecto (coste, duración, países, convocatoria…)? Es la primera extensión que propone el enunciado. Usamos la misma etiqueta (nivel 2), la misma partición y el mismo protocolo que en el proyecto básico.

### 7.1. Diseño

**Entradas:**

1. **Solo variables administrativas**, en dos conjuntos:
   - `basic`: las que propone el enunciado. Log del coste total, log de la contribución de la UE, ratio contribución/coste, duración en meses, número de países participantes y país coordinador.
   - `call`: `basic` más el instrumento de financiación (`fundingScheme`, p. ej. `ERC-STG`, `RIA`) y el prefijo del *topic* de la convocatoria (`ICT`, `SC1`, `ERC`, `MSCA`…). No es texto libre, pero el *topic* suele nombrar el área temática. Por eso lo separamos: mide cuánto «sabe» la convocatoria sobre la disciplina.
   - Modelo: *gradient boosting* sobre histogramas (`HistGradientBoostingClassifier`). Capta relaciones no lineales, trata las categóricas de forma nativa y tolera los valores ausentes (11 proyectos sin fechas y 430 con coste 0).
2. **Solo texto:** el mejor modelo del proyecto básico, **TF-IDF + SVM lineal** con los hiperparámetros elegidos en el notebook 02 (§4.1 y §5.1). Comprobamos que sus predicciones coinciden al 100 % con las del notebook 02.
3. **Texto + variables administrativas**, con dos formas de combinarlos. Para cada conjunto se elige la mejor en validación:
   - **Fusión temprana:** se añaden las variables administrativas (numéricas estandarizadas y categóricas en *one-hot*) como columnas extra de la matriz TF-IDF, y se entrena la misma SVM. Un factor `w` regula cuánto pesan las variables administrativas frente al texto.
   - ***Stacking*:** un *gradient boosting* recibe las variables administrativas y las 39 puntuaciones de la SVM de texto (una por clase). En train se usan puntuaciones **fuera de pliegue** (validación cruzada de 5 pliegues): si no, el segundo modelo vería puntuaciones de proyectos que la SVM ya ha memorizado y aprendería a fiarse demasiado del texto.

Todos los hiperparámetros, el peso `w` y la forma de fusión se eligen con **macro-F1 en validación**. En los dos conjuntos ganó la fusión temprana con `w = 0,3` (macro-F1 val ≈ 0,434–0,436, frente a 0,373–0,378 del *stacking*).

### 7.2. Resultados (test)

| Entrada | Accuracy [IC 95 %] | Macro-F1 [IC 95 %] |
|---|---|---|
| Clase mayoritaria | 0,108 [0,100–0,117] | 0,005 [0,005–0,005] |
| Solo variables administrativas (`basic`) | 0,163 [0,153–0,174] | 0,054 [0,048–0,060] |
| Solo variables administrativas (`call`) | 0,210 [0,199–0,221] | 0,090 [0,081–0,098] |
| Solo texto | 0,532 [0,519–0,547] | 0,391 [0,373–0,416] |
| Texto + variables administrativas (`basic`) | 0,532 [0,519–0,546] | 0,392 [0,374–0,417] |
| Texto + variables administrativas (`call`) | 0,531 [0,518–0,545] | 0,389 [0,370–0,409] |

![¿Qué aporta el texto?](figures/extension_comparison.png)

**Fracción de la mejora del texto que se recupera sin texto:** (F1<sub>admin</sub> − F1<sub>base</sub>) / (F1<sub>texto</sub> − F1<sub>base</sub>), con la clase mayoritaria como base.

| Variables | Fracción recuperada (macro-F1) | Fracción recuperada (accuracy) | Δ macro-F1 combinado − texto [IC 95 % pareado] |
|---|---|---|---|
| `basic` | 12,6 % | 12,9 % | +0,001 [−0,005; +0,008] → empate |
| `call` | 21,9 % | 23,9 % | −0,003 [−0,020; +0,007] → empate |

**¿Qué variables importan?** Importancia por permutación en validación (caída del macro-F1 al barajar cada variable) del modelo `call`:

| Variable | Caída de macro-F1 |
|---|---|
| Prefijo del *topic* | 0,051 |
| Instrumento (`fundingScheme`) | 0,015 |
| Log del coste total | 0,007 |
| País coordinador | 0,006 |
| Duración | 0,005 |
| Resto (nº de países, contribución, ratio) | ≤ 0,002 |

### 7.3. Discusión

- **Sin el resumen se recupera muy poco.** Las variables administrativas que propone el enunciado (`basic`) recuperan solo el **13 %** de lo que consigue el texto sobre la clase mayoritaria. El coste, la duración o el país dicen algo sobre el tipo de proyecto, pero casi nada sobre su disciplina entre 39 posibles.
- **La convocatoria sabe más que el presupuesto.** Con el instrumento y el *topic* (`call`) la fracción sube al **22 %**, y el *topic* es, con diferencia, la variable más importante. Tiene sentido: muchos *topics* nombran directamente el área (`SC1` = salud, `ICT` = tecnologías de la información). Aun así, `call` sigue muy lejos del texto: el *topic* indica un área amplia, pero no distingue, por ejemplo, entre *clinical medicine* y *basic medicine*.
- **Las variables administrativas se acercan más al texto en las clases ligadas a un programa concreto.** Su F1 llega a cerca del 58 % del F1 del texto en *environmental engineering*, *economics and business* y *mechanical engineering*, y baja al 27–28 % en *physical sciences* y *mathematics*, que se financian sobre todo por convocatorias abiertas a cualquier disciplina: el 81 % y el 85 % de sus proyectos son ERC o MSCA, frente al 20–28 % de las tres clases anteriores (56 % en todo el conjunto; cálculo en la última celda de la sección 5 del notebook 06). Detalle: [`results/extension_per_class.csv`](results/extension_per_class.csv).
- **Combinar no mejora al texto solo** (resultado negativo). Las dos diferencias son empates según el bootstrap pareado. La explicación más probable es que la información útil de las variables administrativas ya está en el resumen: un proyecto del *topic* `SC1` habla de pacientes y tratamientos, y eso el TF-IDF ya lo capta. En validación también se ve: cuanto más peso se da a las variables administrativas en la fusión temprana (`w = 1`), peor resultado.

---

## 8. Conclusiones y limitaciones

### 8.1. Conclusiones

- **La representación importa más que el clasificador.** TF-IDF es la mejor representación en los dos niveles de la jerarquía (§6.1, §6.2). Con TF-IDF, la SVM lineal, la regresión logística y el MLP quedan a menos de 0,025 de macro-F1 entre sí. En cambio, todos los modelos sobre vectores densos (Word2Vec y BERT sin ajustar) quedan entre 0,067 y 0,090 por debajo de la SVM (§6.3). Para distinguir 39 disciplinas importan las palabras muy concretas de cada área. TF-IDF las mantiene por separado, mientras que al promediar vectores densos se pierden.
- **Un modelo lineal sobre TF-IDF iguala a un Transformer ajustado.** La mejor configuración, elegida en validación, es TF-IDF + SVM lineal: macro-F1 de 0,391 [0,373–0,416] en test. El *fine-tuning* de BERT obtiene 0,381 y la diferencia es un empate según el bootstrap pareado (§6.3). La SVM consigue lo mismo en mucho menos tiempo de cálculo y es más fácil de interpretar.
- **El orden de las representaciones no cambia con el número de clases.** En nivel 1 (6 clases) el macro-F1 de TF-IDF sube de 0,391 a 0,627 y sigue siendo la mejor representación. Lo único que cambia es que su ventaja sobre Word2Vec se reduce a la mitad, probablemente porque para separar grandes áreas basta con el tema general del resumen (§6.2).
- **Buena parte del error se debe a la etiqueta, no al modelo.** El 70 % de los errores de la mejor configuración son confusiones entre categorías hermanas o predicen otra categoría real del proyecto, descartada al quedarnos con la primera. Si se acepta cualquiera de las categorías del proyecto, la accuracy sube de 0,532 a 0,796 (§6.5). Es el techo que anticipaba la §1.3.
- **Las clases minoritarias son las peores.** El F1 de cada clase está muy relacionado con su número de ejemplos de entrenamiento (correlación de Spearman ρ = 0,82), y las cinco clases más pequeñas tienen F1 = 0 (§6.4). Como el macro-F1 da el mismo peso a cada clase, esas cinco clases, que son solo el 0,4 % del test, bajan el macro-F1 de 0,45 a 0,39.
- **El resumen es imprescindible (extensión).** Sin el texto, las variables administrativas que propone el enunciado recuperan solo el 13 % de la mejora que consigue el texto sobre la clase mayoritaria, y el 22 % si se añade la convocatoria. Combinarlas con el texto no mejora nada: en los dos conjuntos la diferencia es un empate (§7.2). La información útil de estas variables sobre la disciplina ya está en el resumen.

### 8.2. Limitaciones

- **Una sola etiqueta por proyecto.** El techo de rendimiento está limitado por la ambigüedad de la etiqueta: solo el 32 % de los proyectos tiene todos sus términos bajo la misma categoría de nivel 2 (§1.3). Las métricas penalizan como error predicciones que corresponden a otra área real del proyecto.
- **Posible sesgo por cómo se generaron las etiquetas.** Los términos EuroSciVoc se sugirieron con herramientas automáticas de NLP aplicadas al mismo texto que usamos como entrada. Esto puede favorecer a TF-IDF, que se fija en las palabras exactas del texto, a menudo parecidas a los nombres de las categorías (§6.5).
- **Clases con muy pocos ejemplos.** Siete clases tienen menos de 100 proyectos (§2.2), y en test algunas tienen entre 1 y 6. Su F1 tiene una varianza muy alta, y las conclusiones por clase solo son fiables para las clases grandes.
- **Una única partición y una única semilla.** Los intervalos de confianza indican cuánto cambiaría el resultado con otro conjunto de test, pero no cuánto cambiaría al volver a entrenar. No repetimos los entrenamientos con varias semillas, y en los modelos con una parte aleatoria (Word2Vec, MLP y *fine-tuning*) el resultado puede variar un poco de una ejecución a otra.
- **Búsqueda de hiperparámetros limitada por el cómputo.** Las rejillas son pequeñas y, en algún caso, el mejor valor quedó en el borde (regresión logística sobre TF-IDF, §5.1). El *fine-tuning* solo compara dos entrenamientos de un único modelo base, y ambos seguían mejorando en la última época permitida (§5.3). Para los embeddings sin ajustar solo se probaron dos modelos (BERT y SciBERT) y dos formas de obtener un vector por documento (CLS y *mean pooling*) (§4.3).
- **Resúmenes duplicados.** Hay 25 resúmenes repetidos en el conjunto de datos. Con la partición común, 6 resúmenes de test aparecen también en train (§2.1). Es una fuga despreciable (0,1 % del test), pero no se eliminó.

---

## 9. Reproducibilidad

### 9.1. Estructura del repositorio

```
.
├── README.md                 # Este informe
├── requirements.txt
├── notebooks/                # Un notebook por bloque
│   ├── 00_eda.ipynb                # análisis exploratorio
│   ├── 01_target_and_split.ipynb
│   ├── 02_tfidf_sklearn.ipynb
│   ├── 03_word2vec_pytorch.ipynb
│   ├── 04_transformers.ipynb       # embeddings + fine-tuning (Colab)
│   ├── 05_evaluation.ipynb
│   └── 06_extension.ipynb
├── src/                      # Código compartido
│   ├── data.py               #   carga y etiqueta
│   ├── splits.py             #   partición común
│   ├── results.py            #   formato común de predicciones
│   ├── preprocessing.py      #   preprocesado con spaCy
│   ├── sklearn_models.py     #   búsqueda de hiperparámetros (Scikit-learn)
│   ├── nn_models.py          #   MLP en PyTorch
│   ├── contextual_embeddings.py  # embeddings con Transformer sin ajustar
│   ├── transformer_finetuning.py # fine-tuning con Hugging Face
│   ├── metrics.py            #   métricas, IC bootstrap y bootstrap pareado
│   ├── errors.py             #   análisis de errores con la taxonomía
│   └── metadata.py           #   variables administrativas (extensión)
├── data/splits/              # Índices de train/val/test (sin datos brutos)
├── results/                  # Predicciones (preds_*.csv) y tablas
└── figures/                  # Figuras usadas en este README
```

### 9.2. Datos

Coloca `projects.xlsx` y `SciVocCodes.xlsx` en una carpeta local e indica su ruta:

```bash
export CORDIS_DATA_DIR=/ruta/a/los/datos   # Linux/macOS
set CORDIS_DATA_DIR=C:\ruta\a\los\datos    # Windows
```

Si no se define, los datos se buscan en la raíz del proyecto. El notebook 04 permite indicar otra ubicación mediante la variable `DATOS`.

### 9.3. Entorno

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

El notebook de Transformers (04) está pensado para ejecutarse en **Google Colab con GPU**.

`requirements.txt` no fija versiones, así que otras versiones de las bibliotecas pueden dar resultados ligeramente distintos. Las usadas en el *fine-tuning* están registradas en [`protocolo.json`](results/transformers/finetuning/protocolo.json).

### 9.4. Orden de ejecución

0. `00_eda` (opcional, independiente del resto): análisis exploratorio y figuras de la sección 2.
1. `01_target_and_split`: construye la etiqueta y guarda los índices de la partición. **No hace falta ejecutarlo:** la partición común ya está en `data/splits/`. Si se ejecuta, carga esa partición y no la sobrescribe; solo la crea si no existe.
2. `02_tfidf_sklearn`: TF-IDF y modelos de scikit-learn.
3. `04_transformers`: embeddings sin ajustar de BERT y *fine-tuning* (ver §9.5). Va **antes** que el 03, porque el 03 usa sus embeddings.
4. Copiar los embeddings de BERT a la carpeta donde los busca el 03: el contenido de `data/cache/contextual_embeddings/entrega_bert_mean/` (`bert_train.npz`, `bert_val.npz`, `bert_test.npz` y `metadata.json`) va a `data/cache/bert/`.
5. `03_word2vec_pytorch`: Word2Vec y redes neuronales en PyTorch (sobre TF-IDF, Word2Vec y BERT sin ajustar).
6. `05_evaluation`: evalúa sobre test y genera las tablas y figuras de la sección 6.
7. `06_extension`: extensión de la sección 7.

**Formato de predicciones.** Cada modelo de `02`–`04` guarda sus predicciones de **validación y test** con:

```python
from src.results import save_predictions
save_predictions("tfidf_logreg", "test", test["projectID"], test["label_l2"], y_pred)  # y "val"
# añadir el sufijo "_l1" al nombre para el experimento de nivel 1 (p. ej. "tfidf_svc_l1")
```

El nombre del modelo es `<representación>_<modelo>`, con prefijos `tfidf`, `w2v` (Word2Vec), `bert` (embeddings sin ajustar) y `bert_ft` (*fine-tuning*), p. ej. `w2v_logreg` o `bert_ft_ponderada`. Se guardan en `results/preds_<modelo>_<split>.csv` (columnas `projectID`, `y_true`, `y_pred`) y `05_evaluation` los recoge automáticamente, comprobando que cubren exactamente el split común y que `y_true` coincide con la etiqueta.

Semilla global: `RANDOM_STATE = 42`.

### 9.5. Ejecución del notebook 04

El notebook requiere los dos módulos propios de `src/`, los datos originales y los splits comunes. La ruta de los Excel se indica mediante `CORDIS_DATA_DIR` o la variable `DATOS` de su segunda celda.

Por defecto, todos los controles de ejecución están en `False`: se cargan los datos y se muestran los resultados y figuras existentes, sin descargar pesos ni repetir entrenamientos. Para reproducir experimentos, se activan únicamente los controles necesarios de la segunda celda, siguiendo el orden del notebook. FT1 y FT2 tienen celdas independientes. Se recomienda Colab con GPU para la extracción completa y el fine-tuning.

- **Resultados originales:** `results/`, con configuración e historiales en `results/transformers/`.
- **Nuevas tablas y predicciones:** `results/transformers/reproduccion/`.
- **Figuras:** `figures/`; `GENERAR_FIGURAS=True` permite regenerarlas con Python y Matplotlib.
- **Artefactos grandes locales:** embeddings en `data/cache/contextual_embeddings/` y modelos en `models/`. En Colab, las rutas de Drive se configuran en la segunda celda.

Los NPZ y pesos no son necesarios para consultar los resultados guardados, pero sí para ejecutar las etapas que los consumen. En Colab deben estar disponibles también los módulos actualizados: tenerlos en el ordenador local no los copia a la sesión.

Las predicciones siguen el formato común `projectID`, `y_true`, `y_pred`, para que el notebook 05 pueda evaluarlas sin repetir los entrenamientos.

---

## 10. Equipo y contribuciones

| Miembro | Contribución principal |
|---|---|
| Marco | Construcción de la etiqueta y partición común; preprocesado y TF-IDF; modelos de Scikit-learn |
| Daniel | Representación Word2Vec (entrenamiento, elección de configuración en validación, tratamiento de OOV); Word2Vec + regresión logística; red neuronal en PyTorch (`src/nn_models.py`, con primera capa dispersa para TF-IDF) y su aplicación a TF-IDF, Word2Vec y los embeddings de BERT; repetición con nivel 1 de Word2Vec y BERT |
| Isabel | Embeddings contextuales (Transformer sin ajustar); fine-tuning con Hugging Face |
| Adrián | Análisis exploratorio; módulo de métricas e intervalos de confianza; análisis de errores; extensión; integración del README |

---

## 11. Referencias y reconocimiento de autoría

- CORDIS – EU research projects under Horizon 2020: <https://data.europa.eu/data/datasets/cordish2020projects>
- EuroSciVoc – European Science Vocabulary: <https://op.europa.eu/en/web/eu-vocabularies/euroscivoc>
- Bibliotecas: scikit-learn, PyTorch, Hugging Face Transformers, Gensim, spaCy, pandas, matplotlib, seaborn, wordcloud.
- Mikolov, T., Chen, K., Corrado, G. y Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781. (Word2Vec: CBOW y skip-gram.)
- Řehůřek, R. y Sojka, P. (2010). *Software Framework for Topic Modelling with Large Corpora*. LREC Workshop on New Challenges for NLP Frameworks. (Gensim, usado para entrenar Word2Vec.)
- Devlin, J., Chang, M.-W., Lee, K. y Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT 2019. arXiv:1810.04805. (Modelo `google-bert/bert-base-uncased`, usado para los embeddings sin ajustar y el *fine-tuning*.)
- Beltagy, I., Lo, K. y Cohan, A. (2019). *SciBERT: A Pretrained Language Model for Scientific Text*. EMNLP-IJCNLP 2019. arXiv:1903.10676. (Modelo `allenai/scibert_scivocab_uncased`, comparado con BERT en §4.3.)
- En el desarrollo del proyecto se ha utilizado, de forma general, un asistente de IA (Claude, Anthropic) como apoyo. Todo el trabajo ha sido revisado y ejecutado por el equipo.
