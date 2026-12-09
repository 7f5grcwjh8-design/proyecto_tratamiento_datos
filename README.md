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

Notebook: [`00_eda.ipynb`](notebooks/00_eda.ipynb).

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
![Proyectos por año de inicio](figures/eda_year.png)
![Proyectos por país coordinador y participante](figures/eda_country.png)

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
- **Incertidumbre:** intervalos de confianza al 95 % por *bootstrap* percentil (1.000 réplicas, remuestreando los proyectos del test con reemplazo). Para comparar dos modelos usamos un **bootstrap pareado**: en cada réplica se remuestrean los mismos proyectos para ambos modelos y se calcula la diferencia de macro-F1. La diferencia es significativa si su IC 95 % no contiene el 0. Este criterio es más adecuado que comprobar si los dos IC individuales se solapan, porque ambos modelos aciertan y fallan en muchos proyectos comunes. Solo interpretamos las diferencias significativas (ver [6.3](#63-significación-de-las-diferencias)). Implementación: [`src/metrics.py`](src/metrics.py).
- **Una sola evaluación común:** cada modelo guarda sus predicciones de validación y test en `results/preds_<modelo>_<split>.csv` ([`src/results.py`](src/results.py)). El notebook [`05_evaluation`](notebooks/05_evaluation.ipynb) las evalúa todas con el mismo código, elige la mejor configuración **por macro-F1 en validación** y solo entonces mira el test.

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

<!-- TODO (Dani) -->

- **Embeddings:** _entrenados sobre el corpus de entrenamiento / preentrenados (indicar cuáles)_.
- **Hiperparámetros:** dimensión _TODO_, ventana _TODO_, `min_count` _TODO_, CBOW / skip-gram.
- **Vector de documento:** media de los embeddings de sus palabras (indicar si se pondera, p. ej., por IDF).
- **Palabras fuera de vocabulario (OOV):** _TODO (se ignoran / …)_. Porcentaje de tokens OOV: _TODO_.

### 4.3. Embeddings contextuales (Transformer congelado)

Notebook: [`04_transformers.ipynb`](notebooks/04_transformers.ipynb). Funciones auxiliares: [`src/contextual_embeddings.py`](src/contextual_embeddings.py).

Comparamos `google-bert/bert-base-uncased` y `allenai/scibert_scivocab_uncased` como extractores congelados. Ambos reciben el `summary` original, sin lematización ni eliminación de stopwords. De su última capa obtenemos dos representaciones de 768 dimensiones: el vector de `[CLS]` y la media de los tokens de contenido, excluyendo padding y tokens especiales. Ambos poolings se calculan en una misma pasada, con el modelo en modo evaluación y sin gradientes.

Las longitudes se midieron sobre train con cada tokenizador. Superaban 512 posiciones el 0,09 % de los documentos con BERT y el 0,06 % con SciBERT; el truncamiento suponía perder aproximadamente el 0,03 % y el 0,02 % del contenido total, respectivamente. Fijamos por ello un máximo de 512 posiciones, incluidos los tokens especiales, con truncamiento y padding dinámico. Esta pequeña pérdida global puede concentrarse en algunos documentos largos.

Seleccionamos la representación mediante una regresión logística fija (`C=1`, `class_weight="balanced"`, `max_iter=1000`), precedida de un `StandardScaler` ajustado solo con train. El criterio fue macro-F1 de validación:

| Modelo congelado | Pooling | Macro-F1 val |
|---|---|---:|
| BERT | CLS | 0,2191 |
| BERT | Mean | **0,2735** |
| SciBERT | CLS | 0,2252 |
| SciBERT | Mean | 0,2672 |

![Comparación de embeddings congelados](figures/isa_embeddings_val.png)

Seleccionamos **BERT + mean pooling** por su mayor puntuación observada. La diferencia respecto a SciBERT + mean es pequeña y no demuestra superioridad estadística. Posteriormente ajustamos la regresión logística sobre esa representación: entre ocho combinaciones de `C` y ponderación, ganó `C=0.01`, sin ponderación, con macro-F1 de validación **0,3149**. Todos los ajustes finales terminaron sin avisos de convergencia.

La extracción se realizó en una Tesla T4 de Colab, con batches de 8. Train y validación requirieron aproximadamente 764 s para BERT y 687 s para SciBERT, excluyendo escritura y validación de archivos. Los embeddings seleccionados se entregan en `bert_train.npz`, `bert_val.npz` y `bert_test.npz`, con claves `projectID` y `embeddings`, tipo `float32` y sin estandarizar. Las predicciones de la regresión logística están en `results/preds_bert_mean_logreg_{val,test}.csv`.

Las revisiones de los modelos, la búsqueda y los detalles de ejecución están documentados en [`results/transformers/EXPERIMENTOS.md`](results/transformers/EXPERIMENTOS.md).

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

<!-- TODO (Dani) -->

- Arquitectura: _TODO (capas, dimensiones, activaciones, dropout)_.
- Entrenamiento: optimizador, tasa de aprendizaje, tamaño de lote, épocas, *early stopping* sobre macro-F1 de validación, función de pérdida (¿ponderada por clase?).

![Curvas de aprendizaje](figures/mlp_learning_curves.png)

### 5.3. Fine-tuning de un Transformer

Notebook: [`04_transformers.ipynb`](notebooks/04_transformers.ipynb). Funciones auxiliares: [`src/transformer_finetuning.py`](src/transformer_finetuning.py).

Este experimento es independiente de los embeddings congelados: partimos de BERT base uncased, añadimos una cabeza de clasificación de 39 categorías y actualizamos todos sus parámetros. Utilizamos los textos originales y las mismas particiones. Los códigos EuroSciVoc se convierten en índices consecutivos durante el entrenamiento y se recuperan antes de guardar las predicciones.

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

<!-- Adri: el notebook 05 recoge automáticamente todos los results/preds_*.csv. Si llegan más modelos (p. ej. MLP sobre Word2Vec o sobre embeddings, o el nivel 1 de Word2Vec/BERT), basta con volver a ejecutarlo y actualizar las tablas de esta sección. -->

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
| Word2Vec | MLP (PyTorch) | _no realizado_ | | | |
| Embeddings contextuales (BERT, *mean pooling*) | Regresión logística | 0,462 | 0,303 [0,288–0,323] | 0,452 | 0,315 |
| Embeddings contextuales | MLP (PyTorch) | _no realizado_ | | | |
| — | BERT con *fine-tuning* (pérdida ponderada) | 0,471 | 0,381 [0,363–0,404] | 0,476 | 0,387 |

![Comparación de macro-F1](figures/comparison_macro_f1.png)

- **La mejor configuración en validación es TF-IDF + SVM lineal**, y también es la de mayor macro-F1 en test. Pero **no gana a todos**: frente al BERT con *fine-tuning* la diferencia (+0,010) es un **empate** según el bootstrap pareado (§6.3).
- **Hay tres escalones claros.** Arriba, la SVM, el *fine-tuning*, la regresión logística y el MLP sobre TF-IDF (0,37–0,39). En medio, Word2Vec y los embeddings contextuales congelados, empatados entre sí (≈ 0,30) y unos 0,09 por debajo de la SVM. Abajo, Complement NB (0,27).
- **Los embeddings congelados no superan a Word2Vec.** Un vector denso de 768 dimensiones, promediado sobre todo el resumen y no adaptado a la tarea, pierde los términos muy específicos que distinguen 39 disciplinas. En cambio, TF-IDF los conserva como columnas individuales. Cuando BERT se ajusta a la tarea (*fine-tuning*), sube de 0,30 a 0,38 y alcanza a TF-IDF, con un coste de cómputo muy superior (≈ 30 min de GPU por entrenamiento, §5.3).
- **Accuracy frente a macro-F1.** El *fine-tuning* con pérdida ponderada tiene un macro-F1 similar al de la SVM, pero una accuracy 0,06 menor (0,471 frente a 0,532). La pérdida ponderada desplaza predicciones hacia las clases pequeñas, a costa de fallar más en las grandes. En todos los modelos, la accuracy es claramente mayor que el macro-F1: aciertan mucho más en las clases grandes que en las pequeñas (§6.4).
- **Validación frente a test.** El macro-F1 de la SVM baja de 0,435 en validación a 0,391 en test. Es lo esperable: se eligió por ser la mejor entre 64 combinaciones, así que su resultado en validación es optimista. En el *fine-tuning*, que solo compitió entre dos entrenamientos, la caída es mínima (0,387 → 0,381). A eso se suma la variabilidad de muestreo: el IC 95 % del macro-F1 es de unos ±0,02 (§6.3).

### 6.2. Nivel 1 frente a nivel 2

¿Cambia el ranking de las tres representaciones al variar la granularidad?

| Representación | Macro-F1 nivel 2 [IC 95 %] | Macro-F1 nivel 1 [IC 95 %] | Ranking nivel 2 | Ranking nivel 1 |
|---|---|---|---|---|
| TF-IDF (SVM lineal) | 0,391 [0,373–0,416] | 0,627 [0,606–0,647] | 1 | _pendiente_ |
| Word2Vec (regresión logística) | 0,301 [0,285–0,322] | _pendiente_ | 2 (empate con BERT) | _pendiente_ |
| Embeddings contextuales (BERT + regresión logística) | 0,303 [0,288–0,323] | _pendiente_ | 2 (empate con Word2Vec) | _pendiente_ |
| Baseline (aleatorio estratificado) | 0,024 [0,021–0,027] | 0,168 [0,158–0,178] | — | — |

<!-- PENDIENTE (Dani/Isa): faltan las predicciones de nivel 1 de Word2Vec y de los embeddings contextuales (results/preds_<modelo>_l1_{val,test}.csv). Con ellas, el notebook 05 completa esta tabla y el ranking. -->

Con 6 clases en lugar de 39 el macro-F1 de TF-IDF sube de 0,39 a 0,63. Parte de la subida es mecánica (hay menos clases entre las que equivocarse y ninguna con muy pocos ejemplos), pero también refleja que muchas confusiones de nivel 2 ocurren dentro de la misma raíz (§6.5): al pasar a nivel 1 dejan de contar como errores.

### 6.3. Significación de las diferencias

Con un test de **4.793 proyectos**, el IC 95 % del macro-F1 de la mejor configuración tiene una semianchura de **±0,022**. Es el orden de magnitud de una diferencia que podemos detectar: diferencias de unas pocas milésimas no significan nada.

Para comparar dos modelos no basta con mirar si sus IC se solapan: ambos se evalúan sobre los mismos proyectos y aciertan y fallan en muchos de ellos a la vez. Usamos el **bootstrap pareado** (§3): una diferencia es significativa si su IC 95 % no contiene el 0. Las diferencias no significativas se reportan como **empates**.

| TF-IDF + SVM lineal frente a… | Δ macro-F1 [IC 95 %] | ¿Significativa? |
|---|---|---|
| BERT con *fine-tuning* (ponderada) | +0,010 [−0,011; +0,033] | **No: empate** |
| TF-IDF + regresión logística | +0,016 [+0,004; +0,030] | Sí, pero pequeña |
| TF-IDF + MLP (PyTorch) | +0,024 [+0,011; +0,039] | Sí, pero pequeña |
| BERT congelado + regresión logística | +0,088 [+0,068; +0,110] | Sí |
| Word2Vec + regresión logística | +0,090 [+0,071; +0,111] | Sí |
| TF-IDF + Complement NB | +0,118 [+0,098; +0,140] | Sí |
| Baseline (aleatorio estratificado) | +0,367 [+0,349; +0,393] | Sí |

- **TF-IDF + SVM y el *fine-tuning* de BERT están empatados.** No podemos afirmar que uno sea mejor que el otro con este test. Para este problema, el modelo lineal sobre TF-IDF consigue lo mismo que el Transformer ajustado, siendo mucho más barato e interpretable.
- **Las ventajas sobre la regresión logística y el MLP son reales, pero pequeñas** (0,016–0,024), y hay que matizarlas: la regresión logística no llegó a converger y su mejor `C` estaba en el borde de la rejilla (§5.1). El MLP usa el mismo TF-IDF, así que la capa oculta no aporta nada sobre el modelo lineal. Es habitual en texto con vectores dispersos de muy alta dimensión: un clasificador lineal ya tiene capacidad de sobra.
- **Word2Vec y los embeddings congelados están empatados entre sí** (sus diferencias con la SVM, 0,088 y 0,090, son prácticamente iguales).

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
| BERT congelado + regresión logística | 53,8 % | 34,8 % | 22,0 % | 48,2 % | 65,0 % |
| Word2Vec + regresión logística | 55,0 % | 34,5 % | 22,3 % | 48,2 % | 64,9 % |
| Baseline (aleatorio estratificado) | 94,2 % | 21,8 % | 21,8 % | 6,4 % | 26,3 % |

- **¿Entre categorías hermanas o no relacionadas?** El 33 % de los errores de la SVM caen en una categoría hermana (misma raíz de nivel 1). Si los errores se repartieran al azar, con la misma frecuencia de predicción de cada clase, cabría esperar un 21 %. El modelo se equivoca entre hermanas más de lo que tocaría por azar, pero dos de cada tres errores siguen siendo entre raíces distintas.
- **Pero «no relacionadas» según la taxonomía no significa «no relacionadas» de verdad.** Las confusiones más frecuentes son *biological sciences* → *basic medicine* (41 casos), *computer and information sciences* → *electrical engineering* (37) y *electrical engineering* → *computer and information sciences* (30). Son áreas muy próximas, pero EuroSciVoc las pone bajo raíces distintas (ciencias naturales frente a ciencias médicas, o frente a ingeniería).
- **¿Ambigüedad de la etiqueta o fallo del modelo?** En el **56 %** de los errores, la clase predicha es **una de las otras categorías de nivel 2 del propio proyecto**, de las descartadas al quedarnos solo con la primera. En test, el 68,8 % de los proyectos tiene más de una categoría de nivel 2. Esos errores no son fallos reales del modelo, sino una consecuencia de convertir el problema en uno de etiqueta única (§1.3).
- **En total, el 70 % de los errores se explican por la taxonomía o por la etiqueta** (hermana o etiqueta descartada). En el baseline aleatorio solo ocurre en el 26 %.
- **El patrón se repite en todos los modelos**, con un matiz. Entre el 65 % y el 70 % de los errores de cualquier modelo son hermana o etiqueta descartada, pero en los modelos TF-IDF la etiqueta descartada pesa más (54–56 %) que en los densos: Word2Vec, BERT congelado y *fine-tuning* (48 %). Una posible explicación es que TF-IDF se apoya en términos literales, que coinciden con los nombres de varios conceptos EuroSciVoc del proyecto (§5.1). Así, cuando falla, suele elegir otra de sus etiquetas reales.
- **Cota del techo.** Si contamos como acierto predecir *cualquiera* de las categorías de nivel 2 del proyecto, la accuracy de la SVM sube de **0,532 a 0,796** (+0,26). Con el resto de modelos la ganancia es parecida (+0,25 a +0,27; el *fine-tuning* pasa de 0,471 a 0,724). Es una cota optimista (el modelo no tiene por qué haber elegido «bien» entre ellas), pero muestra que buena parte del error medido viene de la etiqueta y no del clasificador.

Ejemplos cualitativos (notebook 05, §5.4): el proyecto *eCAP*, una herramienta software para planificar la red eléctrica, tiene como etiqueta *environmental engineering* y el modelo predice *computer and information sciences*, que es su otra categoría. En cambio, *MIRed Streak* (una cámara de infrarrojo medio para procesos ultrarrápidos) es *chemical sciences* y el modelo predice *physical sciences*: es un error real, aunque comprensible a partir del resumen.

---

## 7. Extensión: ¿qué aporta el texto?

Notebook: [`06_extension`](notebooks/06_extension.ipynb). Variables: [`src/metadata.py`](src/metadata.py).

**Pregunta.** ¿Cuánto de lo que consigue un modelo de texto podría obtenerse **sin leer el resumen**, solo con los metadatos administrativos del proyecto? Es la primera extensión que propone el enunciado. Usamos la misma etiqueta (nivel 2), la misma partición y el mismo protocolo que en el proyecto básico.

### 7.1. Diseño

**Entradas:**

1. **Solo metadatos**, en dos conjuntos:
   - `basic`: los que propone el enunciado. Log del coste total, log de la contribución de la UE, ratio contribución/coste, duración en meses, número de países participantes y país coordinador.
   - `call`: `basic` más el instrumento de financiación (`fundingScheme`, p. ej. `ERC-STG`, `RIA`) y el prefijo del *topic* de la convocatoria (`ICT`, `SC1`, `ERC`, `MSCA`…). No es texto libre, pero el *topic* suele nombrar el área temática. Por eso lo separamos: mide cuánto «sabe» la convocatoria sobre la disciplina.
   - Modelo: *gradient boosting* sobre histogramas (`HistGradientBoostingClassifier`). Capta relaciones no lineales, trata las categóricas de forma nativa y tolera los valores ausentes (11 proyectos sin fechas y 520 con coste 0).
2. **Solo texto:** el mejor modelo del proyecto básico, **TF-IDF + SVM lineal** con los hiperparámetros elegidos en el notebook 02 (§4.1 y §5.1). Comprobamos que sus predicciones coinciden al 100 % con las del notebook 02.
3. **Texto + metadatos**, con dos formas de combinarlos. Para cada conjunto se elige la mejor en validación:
   - **Fusión temprana:** se añaden los metadatos (numéricas estandarizadas y categóricas en *one-hot*) como columnas extra de la matriz TF-IDF, y se entrena la misma SVM. Un factor `w` regula cuánto pesan los metadatos frente al texto.
   - ***Stacking*:** un *gradient boosting* recibe los metadatos y las 39 puntuaciones de la SVM de texto (una por clase). En train se usan puntuaciones **fuera de pliegue** (validación cruzada de 5 pliegues): si no, el segundo modelo vería puntuaciones de proyectos que la SVM ya ha memorizado y aprendería a fiarse demasiado del texto.

Todos los hiperparámetros, el peso `w` y la forma de fusión se eligen con **macro-F1 en validación**. En los dos conjuntos ganó la fusión temprana con `w = 0,3` (macro-F1 val ≈ 0,434–0,436, frente a 0,373–0,378 del *stacking*).

### 7.2. Resultados (test)

| Entrada | Accuracy [IC 95 %] | Macro-F1 [IC 95 %] |
|---|---|---|
| Clase mayoritaria | 0,108 [0,100–0,117] | 0,005 [0,005–0,005] |
| Solo metadatos (`basic`) | 0,163 [0,153–0,174] | 0,054 [0,048–0,060] |
| Solo metadatos (`call`) | 0,210 [0,199–0,221] | 0,090 [0,081–0,098] |
| Solo texto | 0,532 [0,519–0,547] | 0,391 [0,373–0,416] |
| Texto + metadatos (`basic`) | 0,532 [0,519–0,546] | 0,392 [0,374–0,417] |
| Texto + metadatos (`call`) | 0,531 [0,518–0,545] | 0,389 [0,370–0,409] |

![¿Qué aporta el texto?](figures/extension_comparison.png)

**Fracción de la mejora del texto que se recupera sin texto:** (F1<sub>meta</sub> − F1<sub>base</sub>) / (F1<sub>texto</sub> − F1<sub>base</sub>), con la clase mayoritaria como base.

| Metadatos | Fracción recuperada (macro-F1) | Fracción recuperada (accuracy) | Δ macro-F1 combinado − texto [IC 95 % pareado] |
|---|---|---|---|
| `basic` | 12,6 % | 12,9 % | +0,001 [−0,005; +0,008] → empate |
| `call` | 21,9 % | 23,9 % | −0,003 [−0,020; +0,007] → empate |

**¿Qué metadatos importan?** Importancia por permutación en validación (caída del macro-F1 al barajar cada variable) del modelo `call`:

| Variable | Caída de macro-F1 |
|---|---|
| Prefijo del *topic* | 0,051 |
| Instrumento (`fundingScheme`) | 0,015 |
| Log del coste total | 0,007 |
| País coordinador | 0,006 |
| Duración | 0,005 |
| Resto (nº de países, contribución, ratio) | ≤ 0,002 |

### 7.3. Discusión

- **Sin el resumen se recupera muy poco.** Los metadatos que propone el enunciado (`basic`) recuperan solo el **13 %** de lo que consigue el texto sobre la clase mayoritaria. El coste, la duración o el país dicen algo sobre el tipo de proyecto, pero casi nada sobre su disciplina entre 39 posibles.
- **La convocatoria sabe más que el presupuesto.** Con el instrumento y el *topic* (`call`) la fracción sube al **22 %**, y el *topic* es, con diferencia, la variable más importante. Tiene sentido: muchos *topics* nombran directamente el área (`SC1` = salud, `ICT` = tecnologías de la información). Aun así, `call` sigue muy lejos del texto: el *topic* indica un área amplia, pero no distingue, por ejemplo, entre *clinical medicine* y *basic medicine*.
- **Los metadatos se acercan más al texto en las clases ligadas a un programa concreto.** Su F1 llega a cerca del 58 % del F1 del texto en *environmental engineering*, *economics and business* y *mechanical engineering*, y baja al 27 % en *physical sciences* o *mathematics*, que se financian sobre todo por convocatorias abiertas a cualquier disciplina: el 81 % y el 85 % de sus proyectos son ERC o MSCA, frente al 20–28 % de las tres clases anteriores (56 % en todo el conjunto). Detalle: [`results/extension_per_class.csv`](results/extension_per_class.csv).
- **Combinar no mejora al texto solo** (resultado negativo). Las dos diferencias son empates según el bootstrap pareado. La explicación más probable es que la información útil de los metadatos ya está en el resumen: un proyecto del *topic* `SC1` habla de pacientes y tratamientos, y eso el TF-IDF ya lo capta. En validación también se ve: cuanto más peso se da a los metadatos en la fusión temprana (`w = 1`), peor resultado.
- **Una advertencia sobre el *stacking*:** quedó claramente por debajo del texto solo en validación (≈ 0,38 frente a 0,435). Nuestra hipótesis es que, al aprender a combinar 39 puntuaciones con *gradient boosting*, sobreajusta las clases pequeñas, que tienen muy pocos ejemplos para estimar esa combinación. En cualquier caso, la validación lo descartó.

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
│   ├── contextual_embeddings.py  # embeddings con Transformer congelado
│   ├── transformer_finetuning.py # fine-tuning con Hugging Face
│   ├── metrics.py            #   métricas, IC bootstrap y bootstrap pareado
│   ├── errors.py             #   análisis de errores con la taxonomía
│   └── metadata.py           #   variables de metadatos (extensión)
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

Los notebooks de Transformers están pensados para ejecutarse en **Google Colab con GPU**.

### 9.4. Orden de ejecución

0. `00_eda` (opcional, independiente del resto): análisis exploratorio y figuras de la sección 2.
1. `01_target_and_split`: construye la etiqueta y guarda los índices de la partición.
2. `02`–`04`: generan las representaciones y entrenan los modelos.
3. `05_evaluation`: evalúa sobre test y genera las tablas y figuras de la sección 6.
4. `06_extension`: extensión de la sección 7.

**Formato de predicciones.** Cada modelo de `02`–`04` guarda sus predicciones de **validación y test** con:

```python
from src.results import save_predictions
save_predictions("tfidf_logreg", "test", test["projectID"], test["label_l2"], y_pred)  # y "val"
# añadir el sufijo "_l1" al nombre para el experimento de nivel 1 (p. ej. "tfidf_svc_l1")
```

El nombre del modelo es `<representación>_<modelo>`, con prefijos `tfidf`, `w2v` (Word2Vec), `bert` (embeddings congelados) y `bert_ft` (*fine-tuning*), p. ej. `w2v_logreg` o `bert_ft_ponderada`. Se guardan en `results/preds_<modelo>_<split>.csv` (columnas `projectID`, `y_true`, `y_pred`) y `05_evaluation` los recoge automáticamente, comprobando que cubren exactamente el split común y que `y_true` coincide con la etiqueta.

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
| Dani | Word2Vec; red neuronal en PyTorch; repetición con el nivel 1 |
| Isa | Embeddings contextuales (Transformer congelado); fine-tuning con Hugging Face |
| Adri | Análisis exploratorio; módulo de métricas e intervalos de confianza; análisis de errores; extensión; integración del README |

---

## 11. Referencias y reconocimiento de autoría

- CORDIS – EU research projects under Horizon 2020: <https://data.europa.eu/data/datasets/cordish2020projects>
- EuroSciVoc – European Science Vocabulary: <https://op.europa.eu/en/web/eu-vocabularies/euroscivoc>
- Bibliotecas: scikit-learn, PyTorch, Hugging Face Transformers, Gensim, spaCy, pandas, matplotlib, seaborn, wordcloud.
- _TODO: indicar aquí cualquier fragmento de código externo o material de terceros que se haya utilizado, con su fuente._
