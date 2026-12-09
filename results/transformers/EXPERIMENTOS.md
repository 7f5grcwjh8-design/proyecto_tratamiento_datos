# Configuración, recursos y tiempos de los experimentos de Isa

Registro de lo ejecutado, elaborado el 6 de diciembre de 2026 a partir de los metadatos, historiales y salidas guardadas de los notebooks. No contiene nuevas ejecuciones ni métricas de test. Complementa el [índice de resultados](README.md); su contenido se resumirá en los apartados 4.3 y 5.3 del README principal durante la integración.

## 1. Datos y protocolo común

- Entrada: texto original de `summary`, sin lematización ni eliminación de stopwords para Transformers.
- Dataset etiquetado común: 31.951 proyectos, 39 clases de nivel 2. Se mantiene la construcción de etiquetas del equipo; no se cambia `first_code_only=True` de `src/data.py`.
- Particiones existentes: train 22.365, validación 4.793, test 4.793; estratificación y semilla 42. Se reutilizan los identificadores de `data/splits/` mediante `load_splits`.
- Identificadores únicos, ausencia de solapamientos, cobertura, presencia de las 39 clases y textos válidos comprobados. El orden de vectores y etiquetas se vincula mediante `projectID`, no mediante el orden de los CSV de splits.
- Todos los escaladores y clasificadores se ajustan solo con train. Validación se utiliza para selección de representación, hiperparámetros y checkpoint. No se reentrena con train+val.
- Test se ha representado y se han guardado sus predicciones tras cerrar las selecciones. No se han calculado sus métricas de clasificación; se reservan para la evaluación conjunta con Adrián.
- Código común utilizado en Colab: commit `069b9c773042c5864821080bef6dcf527c3ef365`, trasladado con `git archive` de `src/`, splits y requirements. Los Excel se subieron directamente a la sesión.

Las huellas SHA-256 de IDs, textos, etiquetas y orden de train/val están en los metadatos originales. Se han contrastado los CSV finales con los identificadores y las etiquetas comunes del repositorio.

## 2. Longitudes y representación congelada

Se midieron los 22.365 textos de train sin truncamiento ni padding, incluyendo CLS y SEP. Estas son mediciones reales de los tokenizadores, frente a la estimación previa del EDA. Las estadísticas de la tabla se conservan con el redondeo mostrado en la salida original.

| Medida en train | BERT | SciBERT |
|---|---:|---:|
| Media de posiciones | 354.79 | 339.84 |
| Mediana | 367 | 351 |
| Percentil 95 | 423 | 403 |
| Percentil 99 | 450 | 430 |
| Máximo | 838 | 763 |
| Documentos >256 | 20.803 (93.02 %) | 20.538 (91.83 %) |
| Documentos >512 | 20 (0.09 %) | 13 (0.06 %) |
| Tokens de contenido perdidos al truncar a 512 | 2.148 | 1.719 |
| Porcentaje del contenido total perdido | 0.03 % | 0.02 % |

Decisión: longitud máxima de 512 posiciones, incluidos los dos tokens especiales, truncamiento por la derecha y padding dinámico por lote. No se implementó chunking. La pérdida global es pequeña, aunque puede ser relevante para algunos documentos largos; la proporción global no mide por sí sola el impacto en cada documento o clase.

### Modelos y revisiones

- BERT: `google-bert/bert-base-uncased`, revisión de modelo y tokenizador `86b5e0934494bd15c9632b12f734a8a67f723594`.
- SciBERT: `allenai/scibert_scivocab_uncased`, revisión de modelo y tokenizador `24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1`.
- Ambos: 12 capas, dimensión oculta 768 y 512 posiciones máximas.
- Extracción con `AutoModel`, parámetros congelados, `eval()` e `inference_mode()`, pesos y vectores float32. GPU CUDA en la extracción completa.
- CLS: representación de la primera posición de la última capa oculta, comprobando que contiene CLS; no se usa `pooler_output`.
- Mean: promedio de la última capa en posiciones con attention_mask válida y special_tokens_mask falsa. Se excluyen padding, CLS y SEP. Ambos poolings se obtienen en una misma pasada.
- Batch físico 8. Persistencia por bloques de hasta 1.024 documentos, con `projectID`, CLS, mean, firma de metadatos y tiempo de extracción. Los archivos existentes solo se omiten tras validarlos; no se sobrescriben automáticamente.

### Selección de la representación

Cada representación se evaluó mediante un pipeline nuevo de StandardScaler y regresión logística: C=1, class_weight=balanced, solver=lbfgs y max_iter=1000, con el escalador ajustado exclusivamente en train. Todos los ajustes terminaron sin ConvergenceWarning.

| Modelo | Pooling | Macro-F1 val | Iteraciones LR | Ajuste LR (s) |
|---|---|---|---|---|
| bert | mean | 0.273453 | 398 | 113.66 |
| scibert | mean | 0.267214 | 311 | 85.39 |
| scibert | cls | 0.225152 | 301 | 118.54 |
| bert | cls | 0.219082 | 284 | 87.34 |

Se seleccionó BERT mean por el mayor macro-F1 de validación. La diferencia respecto a SciBERT mean es aproximadamente 0.00624; no se ha demostrado significación estadística. Comparar ambos modelos cambia corpus de preentrenamiento y vocabulario, por lo que una diferencia no puede atribuirse exclusivamente a uno de esos factores.

### Embeddings entregados a Daniel

`bert_train.npz`, `bert_val.npz`, `bert_test.npz`: claves `projectID` y `embeddings`, IDs int64, vectores float32 de 768 dimensiones sin estandarizar. Formas: (22365,768), (4793,768), (4793,768). Carga comprobada con allow_pickle=False. [Metadatos y SHA-256](embeddings/entrega_bert_mean_metadata.json).

El escalado se efectúa posteriormente en cada clasificador, siempre ajustándolo solo con train. Los mismos vectores pueden utilizarse con etiquetas de nivel 1 sin volver a ejecutar el encoder.

## 3. Regresión logística ajustada

Se reutilizaron `src.sklearn_models.tune_on_val`, `best_row`, las métricas comunes y `save_predictions`. Rejilla: C en {0.01, 0.1, 1, 10} y class_weight en {None, balanced}, ocho configuraciones, con solver=lbfgs y max_iter inicial 1000.

El único ajuste con aviso de convergencia, C=10 sin ponderación, se repitió con max_iter=3000. No se repitieron los otros siete. Todos los resultados finales están sin ConvergenceWarning. Los avisos de deprecación de SciPy y datetime no impidieron los cálculos.

Configuración final: C=0.01, class_weight=None, solver=lbfgs, max_iter=1000. El modelo final se volvió a ajustar solo con train y terminó en 287 iteraciones.

- Macro-F1 val: 0.314942924.
- Accuracy val: 0.451283121.
- Weighted-F1 val: 0.442403278.
- Ajuste del ganador durante la búsqueda: 86.84 s.
- Ajuste final: 83.46 s.
- Suma de tiempos de los ocho ajustes finales de la tabla: 1101.38 s. No incluye el primer intento no convergente de C=10 ni predicción/guardado; no representa todo el tiempo de la sesión.

El ganador está en el borde inferior de la rejilla. Se informa como mejor configuración probada, no como óptimo global. No se amplió la búsqueda ni se utilizó test para ajustar la selección.

Fuentes: [búsqueda](../bert_mean_logreg_val_search.csv) y [metadatos finales](../bert_mean_logreg_metadata.json).

## 4. Fine-tuning de BERT

Se ejecutaron dos experimentos independientes desde la misma revisión preentrenada de BERT y semilla 42. Cada uno incorpora una cabeza nueva de 39 clases; todos los parámetros son entrenables (109.512.231 parámetros). FT2 no continúa desde los pesos de FT1. No se ejecutaron los experimentos opcionales de SciBERT.

Los códigos EuroSciVoc de train, ordenados, se codificaron como 0..38. Se conservó la correspondencia inversa y se comprobó su reversibilidad. Los datasets de Hugging Face contienen projectID, entrada tokenizada y labels; projectID no se entrega al modelo. DataCollatorWithPadding aplica padding dinámico.

### Pérdidas

- FT1: CrossEntropy estándar.
- FT2: CrossEntropy ponderada, con `w_c = N / (K * n_c)`, calculado exclusivamente con train, K=39. Pesos mínimo 0.236576542 y máximo 81.923080444; el vector completo está en el protocolo.
- En ambos casos se suma la pérdida del microbatch y se divide por el número real de ejemplos del lote acumulado, mediante num_items_in_batch de compute_loss_func. Si ese argumento no se proporciona, se divide entre los ejemplos del lote actual.
- La pérdida ponderada se normaliza por número de ejemplos, no por suma de pesos del microbatch. Así se mantiene el criterio durante la acumulación de gradientes. Las pérdidas de FT1 y FT2 no se usan como puntuaciones directamente comparables; la selección se hace por macro-F1.
- Los logits de la pérdida se convierten a float32; el entrenamiento utiliza autocast FP16.

### Hiperparámetros ejecutados

| Parámetro de TrainingArguments | Valor ejecutado |
|---|---|
| `learning_rate` | 2e-05 |
| `num_train_epochs` | 3 |
| `per_device_train_batch_size` | 8 |
| `per_device_eval_batch_size` | 8 |
| `gradient_accumulation_steps` | 4 |
| `weight_decay` | 0.01 |
| `warmup_steps` | 210 |
| `optim` | adamw_torch |
| `lr_scheduler_type` | linear |
| `adam_beta1` | 0.9 |
| `adam_beta2` | 0.999 |
| `adam_epsilon` | 1e-08 |
| `max_grad_norm` | 1.0 |
| `fp16` | True |
| `bf16` | False |
| `eval_strategy` | epoch |
| `save_strategy` | epoch |
| `save_total_limit` | 2 |
| `load_best_model_at_end` | True |
| `metric_for_best_model` | macro_f1 |
| `seed` | 42 |
| `data_seed` | 42 |
| `gradient_checkpointing` | False |
| `full_determinism` | False |

Batch efectivo habitual: 32 en una GPU; el último lote acumulado puede ser menor. Se realizaron 699 actualizaciones por época y 2.097 en total por experimento. El warmup de 210 pasos corresponde aproximadamente al 10 % de las actualizaciones previstas.

Se configuró early stopping con paciencia de dos evaluaciones. Ambos experimentos completaron las tres épocas y obtuvieron el mejor resultado en la última: el límite de épocas se alcanzó sin demostrar convergencia ni óptimo global. Se fijaron semillas, pero full_determinism no estuvo activado.

### Resultados y tiempos

| Experimento | Mejor época | Macro-F1 val | Accuracy val | Weighted-F1 val | Duración de train (s) |
|---|---:|---:|---:|---:|---:|
| FT1 estándar | 3 | 0.348696 | 0.585437 | 0.567297 | 1709.49 |
| FT2 ponderada | 3 | 0.387045 | 0.473607 | 0.478128 | 1699.24 |

Se seleccionó FT2 por validación: mejora observada del macro-F1 de 0.038349, con menor accuracy. No se ha estimado la incertidumbre de la diferencia. La duración medida alrededor de train incluye entrenamiento, validaciones y guardados de checkpoint; excluye el guardado final posterior y la inferencia de la etapa 21.

Fuentes: [protocolo completo](finetuning/protocolo.json), [comparación](finetuning/comparacion_ft_val.csv), [selección](finetuning/seleccion_ft.json), [tabla por época](tablas/finetuning_por_epoca.csv) e historiales de cada experimento.

### Incidencia de restauración de checkpoints

Durante load_best_model_at_end se detectaron nombres LayerNorm gamma/beta sobrantes y weight/bias ausentes. No se descartó el aviso como inocuo:

1. FT1: lectura del safetensors, normalización exclusiva de los nombres LayerNorm y comparación exacta de los 201 tensores contra el modelo en memoria. Todos coincidían; su mejor checkpoint era también el último.
2. FT2: normalización de esos nombres, carga mediante load_state_dict(strict=True) y comparación exacta de todos los tensores antes de guardar el modelo seleccionado.

La restauración estricta debe conservarse en el código integrado, sin asumir que una advertencia de claves ausentes equivale a una carga correcta. No fue necesario repetir los entrenamientos.

## 5. Recursos y versiones

Desarrollo y pruebas iniciales: Mac Apple M2 con 8 GB de memoria unificada, Python 3.12.10 arm64, entorno .venv e intérprete del notebook comprobados. MPS disponible y probado mediante una operación pequeña; las primeras pruebas de SciBERT se ejecutaron en CPU.

Experimentos completos: Google Colab gratuito, GPU Tesla T4 con 14.56 GiB de memoria GPU mostrada por PyTorch. La regresión logística se ejecutó en CPU; la GPU se utilizó para extracción y fine-tuning.

| Componente | Versión de Colab registrada |
|---|---|
| Python | 3.13.16 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| torch | 2.14.1+cu130 |
| transformers | 5.24.0 |
| openpyxl | 3.1.5 |
| scikit-learn | 1.6.1 |
| datasets | 4.8.5 |
| accelerate | 1.16.0 |
| tqdm | 4.67.3 |

Las versiones locales y de Colab difieren. Estos son los valores registrados en la sesión que produjo los resultados completos; no se afirma que requirements.txt general fije esas versiones.

### Extracción completa

| Modelo | Partición | Documentos | Bloques | Extracción (s) |
|---|---|---|---|---|
| BERT | train | 22365 | 22 | 627.66 |
| BERT | val | 4793 | 5 | 136.06 |
| SciBERT | train | 22365 | 22 | 565.38 |
| SciBERT | val | 4793 | 5 | 121.88 |
| BERT | test | 4793 | 5 | 127.28 |

Estos tiempos incluyen tokenización, transferencias, inferencia y pooling. Excluyen escritura y validación de los bloques. Los tiempos se acumulan desde los archivos, incluidos los bloques ya calculados que se reutilizan; no son tiempos de pared de cada ejecución del bucle.

### Pruebas de memoria

- Inferencia BERT, entrada (8,512): 0.289 s para pasada y pooling, pico asignado por PyTorch 0.55 GiB; excluye tokenización y transferencia.
- Prueba de backward antes de entrenar, entrada (8,512): pico asignado 2.231 GiB. No se había creado el estado de AdamW ni se había aplicado un paso de optimizador.
- No se midió el pico máximo de memoria del entrenamiento completo. Los valores anteriores no representan todo el consumo de la GPU ni deben presentarse como esa medida.

## 6. Archivos y evaluación pendiente

Predicciones de logística y FT2 en la raíz de results/, siguiendo src.results. Cada CSV tiene projectID, y_true, y_pred con códigos originales. Los CSV se guardaron, releyeron y comprobaron contra sus arrays; los de validación permiten reproducir las métricas documentadas sin ejecutar modelos.

La inferencia final de FT2 tardó 37.5957 s en val y 33.3447 s en test. Son estadísticas de ejecución; no métricas de clasificación de test.

Los NPZ y modelos permanecen como artefactos grandes fuera de esta incorporación a Git. Las rutas /content/drive/... de los JSON son procedencia de Colab; la copia local necesita configurar ubicaciones equivalentes. El código de reproducción, lectura de artefactos y restauración ya está integrado en el notebook 04 y los dos módulos propios. El modo consulta está comprobado de principio a fin; no se han vuelto a ejecutar los experimentos completos con la refactorización. Los controles de ejecución vienen desactivados y las nuevas salidas se separan de los resultados originales.

El control de nivel 1 de BERT congelado está completado. Reutiliza los
embeddings BERT mean y las particiones comunes, con StandardScaler y
regresión logística (`C=0.01`, class_weight=None), sin una nueva búsqueda
de hiperparámetros. Converge en 160 iteraciones y 29,64 s. En validación
obtiene accuracy 0,645316, macro-F1 0,567097 y weighted-F1 0,642357.
Los dos CSV y `bert_mean_logreg_l1_metadata.json` están en la raíz de
`results/`. El notebook 04 incluye su reproducción mediante
`GUARDAR_LOGREG_L1`.

Adrián realizará la evaluación conjunta de test, los intervalos de
confianza y el análisis de errores. Queda pendiente integrar esos
resultados en el informe y completar la comparación entre representaciones.

La limpieza global del repositorio, incluida la revisión de los datos brutos versionados, se pospone según el acuerdo del equipo. Este documento no modifica los experimentos de los compañeros ni sustituye la revisión final de requisitos del enunciado.
