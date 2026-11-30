"""Guardado de predicciones en un formato común para la evaluación final (notebook 05).

Responsable: Marco (propuesta de formato; acordar con Adri).

Cada modelo guarda un CSV por conjunto en results/:
    results/preds_<modelo>_<split>.csv   columnas: projectID, y_true, y_pred
donde <split> es "val" o "test" y las etiquetas son los códigos EuroSciVoc
(label_l2 o label_l1). Así Adri puede calcular todas las métricas con
src.metrics.evaluate sin volver a ejecutar ningún modelo.
"""
import pandas as pd

from .data import ROOT

RESULTS_DIR = ROOT / "results"


def save_predictions(model_name, split, project_ids, y_true, y_pred, results_dir=RESULTS_DIR):
    results_dir.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"projectID": list(project_ids),
                        "y_true": list(y_true),
                        "y_pred": list(y_pred)})
    path = results_dir / f"preds_{model_name}_{split}.csv"
    out.to_csv(path, index=False)
    return path


def load_predictions(model_name, split, results_dir=RESULTS_DIR):
    return pd.read_csv(results_dir / f"preds_{model_name}_{split}.csv")
