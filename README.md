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

Si no se define, los datos se buscan en la raíz del proyecto. El notebook 04 permite indicar otra ubicación mediante la variable `DATOS`.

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
| Adri | Módulo de métricas e intervalos de confianza; análisis de errores; extensión; integración del README |

El análisis exploratorio (§2) lo realizó _TODO_.

---

## 11. Referencias y reconocimiento de autoría

- CORDIS – EU research projects under Horizon 2020: <https://data.europa.eu/data/datasets/cordish2020projects>
- EuroSciVoc – European Science Vocabulary: <https://op.europa.eu/en/web/eu-vocabularies/euroscivoc>
- Bibliotecas: scikit-learn, PyTorch, Hugging Face Transformers, Gensim, spaCy, pandas, matplotlib, seaborn, wordcloud.
- _TODO: indicar aquí cualquier fragmento de código externo o material de terceros que se haya utilizado, con su fuente._
