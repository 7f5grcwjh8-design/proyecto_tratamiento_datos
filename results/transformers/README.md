# Resultados de Isa: Transformers

Este índice reúne los resultados de clasificación clásica y fine-tuning disponibles para el equipo. Las predicciones están en la raíz de `results/`, siguiendo `src/results.py`. Los demás archivos conservan la configuración, las búsquedas y los historiales de los experimentos.

## Evaluación con Adrián

| Modelo para `load_predictions` | Validación | Test |
|---|---|---|
| `bert_mean_logreg` | `results/preds_bert_mean_logreg_val.csv` | `results/preds_bert_mean_logreg_test.csv` |
| `bert_ft_ponderada` | `results/preds_bert_ft_ponderada_val.csv` | `results/preds_bert_ft_ponderada_test.csv` |

Cada CSV tiene las columnas `projectID`, `y_true`, `y_pred`, con códigos EuroSciVoc originales de nivel 2. Cada conjunto contiene 4.793 proyectos. Se han contrastado los identificadores con los splits comunes y las etiquetas reales con las predicciones de referencia existentes. Para análisis con otros datos, relacionar siempre por `projectID`, sin asumir coincidencia del orden.

Las métricas de test NO se han calculado en esta parte del trabajo. Adrián puede obtener las métricas e intervalos de confianza mediante `src.metrics`, sin repetir entrenamientos, e integrarlos en el notebook 05. No se debe utilizar test para reajustar la selección de modelos o hiperparámetros.

## Resultados de validación

| Modelo final | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| BERT mean + regresión logística | 0.451283 | 0.314943 | 0.442403 |
| BERT fine-tuning, pérdida ponderada | 0.473607 | 0.387045 | 0.478128 |

Estas métricas se han reproducido a partir de los CSV de validación. Las diferencias se presentan como observadas; no se ha demostrado significación estadística.

### Regresión logística

- Representación seleccionada entre BERT/SciBERT y CLS/mean con un clasificador fijo; ver `embeddings/comparacion_embeddings_val.csv` y `embeddings/seleccion.json`.
- Embeddings de BERT base uncased, mean de la última capa excluyendo tokens especiales y padding; longitud máxima 512.
- Ajuste posterior: StandardScaler y regresión logística, C=0.01, class_weight=None, solver=lbfgs, max_iter=1000. Escalador y clasificador ajustados solo con train, sin incorporar validación.
- Búsqueda: `results/bert_mean_logreg_val_search.csv`. Configuración y métricas: `results/bert_mean_logreg_metadata.json`.
- Se resolvió el único aviso de convergencia de la búsqueda repitiendo C=10, class_weight=None con max_iter=3000. No hubo avisos de convergencia en los resultados finales.

### Fine-tuning

- Se compararon FT1 estándar y FT2 ponderado con BERT base uncased y el mismo protocolo, partiendo independientemente de los pesos preentrenados y semilla 42.
- Máximo 3 épocas, batch físico 8, acumulación 4, learning rate 2e-5, AdamW, FP16, 512 tokens, padding dinámico y selección por macro-F1 de validación.
- FT1: mejor macro-F1 val 0.348696; FT2: 0.387045. En ambos, el mejor checkpoint corresponde a la época 3. Se seleccionó FT2 por validación.
- `finetuning/protocolo.json`: argumentos, versiones, mapa de clases y pesos calculados solo con train.
- `finetuning/comparacion_ft_val.csv` y `finetuning/seleccion_ft.json`: comparación y selección.
- `finetuning/FT1_estandar/` y `finetuning/FT2_ponderada/`: `historial.csv` y `resumen.json` de cada ejecución. El historial contiene registros de entrenamiento y evaluación; los campos vacíos son normales cuando el registro corresponde a otro evento.
- `results/bert_ft_ponderada_metadata.json`: configuración seleccionada, métricas val, mapa inverso de clases y estadísticas de inferencia.
- Se detectó una discrepancia de nombres LayerNorm gamma/beta frente a weight/bias durante la restauración automática. FT1 se contrastó exactamente contra los 201 tensores del mejor checkpoint. En FT2 se normalizaron esos nombres, se restauró con carga estricta y se comprobaron todos los tensores antes de guardar el modelo final.

## Embeddings y artefactos grandes

Los metadatos de BERT y SciBERT están en `embeddings/bert_metadata.json` y `embeddings/scibert_metadata.json`. `embeddings/entrega_bert_mean_metadata.json` documenta los tres NPZ entregados a Daniel y sus SHA-256.

Los NPZ contienen `projectID` y `embeddings` float32 sin estandarizar: train (22365,768), val/test (4793,768). Daniel debe asociar las etiquetas por identificador y ajustar su escalador solo con train.

Las matrices NPZ, los pesos y checkpoints no se incluyen en esta incorporación. Permanecen en Drive bajo `CORDIS_Isa/`. Las rutas `/content/drive/...` de los JSON son las rutas de procedencia en Colab, no rutas utilizables automáticamente desde el clon local. Para reproducción local se debe configurar la ubicación correspondiente y consultar las instrucciones del notebook cuando se complete su integración.

## Configuración, recursos y tiempos

[Registro completo de experimentos](EXPERIMENTOS.md): datos y particiones, longitudes reales, revisiones de modelos, hiperparámetros, pérdidas y su normalización, versiones, hardware, tiempos medidos, incidencia de checkpoints y límites de lo que se ha comprobado. Los tiempos se distinguen por alcance para no confundir extracción con escritura ni una prueba de memoria con el consumo del entrenamiento completo.

## Tablas y figuras de validación

Las figuras se han generado leyendo los CSV y JSON anteriores, sin volver a entrenar ni evaluar test:

- [Selección de embeddings con clasificador fijo](../../figures/isa_embeddings_val.png): BERT/SciBERT y CLS/mean, con C=1 y ponderación balanced.
- [Búsqueda de regresión logística](../../figures/isa_logreg_val_search.png): ocho configuraciones sobre BERT mean, con mejor C=0.01 sin ponderación dentro de la rejilla probada.
- [Curvas de fine-tuning](../../figures/isa_finetuning_curvas.png): macro-F1 y accuracy de validación por época y pérdidas de cada experimento por separado. La pérdida de train corresponde a registros por ventana, no a una media de época; la pérdida de validación corresponde a la época completa. Las pérdidas estándar y ponderada tienen distinta ponderación.
- [Resumen de modelos de Isa](../../figures/isa_modelos_val.png): métricas de validación de la logística ajustada y mejores épocas de FT1/FT2.

Tablas derivadas con trazabilidad a los resultados originales:

- [Resumen de métricas de validación](tablas/resumen_modelos_val.csv).
- [Fine-tuning por época](tablas/finetuning_por_epoca.csv).

El notebook 04 permite regenerar estas figuras mediante GENERAR_FIGURAS=True, utilizando Python y Matplotlib. Por defecto conserva y muestra los PNG existentes. Estas figuras no sustituyen la evaluación conjunta de test ni el análisis de incertidumbre de Adrián.

## Estado de integración

Los archivos originales proceden del paquete exportado por Isa desde Colab y se incorporaron sin cambiar sus bytes. El notebook 04 ya está unificado en 15 celdas de código y utiliza los módulos propios `src/contextual_embeddings.py` y `src/transformer_finetuning.py`. La configuración común se conserva intacta. Se ha comprobado su ejecución completa en modo consulta, sin repetir los entrenamientos con la refactorización.

Los apartados 4.3 y 5.3 y las instrucciones de ejecución del README principal ya están completados. Quedan la evaluación conjunta de test, la integración de resultados del equipo y la coordinación del control de nivel 1. La limpieza final del repositorio se pospone hasta que Adrián termine su parte. Para que el equipo acceda al trabajo mediante GitHub se debe publicar esta rama y acordar su integración; tener los archivos en una copia local no los publica automáticamente.
