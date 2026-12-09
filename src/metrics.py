"""Métricas comunes e intervalos de confianza por bootstrap.

Responsable: Adri.
Todos los modelos se evalúan con `evaluate` para que las tablas sean comparables.

- `evaluate`: métricas puntuales + IC 95 % (bootstrap percentil sobre el test).
- `paired_bootstrap`: diferencia entre dos modelos evaluados sobre LOS MISMOS
  proyectos. Es la forma correcta de decidir si un modelo supera a otro: los
  dos IC individuales se solapan con frecuencia aunque la diferencia sea real,
  porque ambos modelos aciertan y fallan en muchos proyectos comunes.
- `per_class_report`: precisión, recall y F1 por clase.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .data import RANDOM_STATE

METRICS = ("accuracy", "macro_f1", "weighted_f1")


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def bootstrap_ci(y_true, y_pred, n_boot=1000, alpha=0.05, random_state=RANDOM_STATE):
    """IC al (1 - alpha) de cada métrica, remuestreando el conjunto de evaluación."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    rng = np.random.default_rng(random_state)

    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)            # n proyectos al azar, con reemplazo
        samples.append(compute_metrics(y_true[idx], y_pred[idx]))
    samples = pd.DataFrame(samples)                 # una fila por réplica, una columna por métrica

    lo = samples.quantile(alpha / 2)                # percentil 2,5
    hi = samples.quantile(1 - alpha / 2)            # percentil 97,5
    return {m: (lo[m], hi[m]) for m in samples.columns}


def evaluate(y_true, y_pred, name="", n_boot=1000):
    """Métricas + IC 95 % en una fila, lista para concatenar en la tabla de resultados."""
    point = compute_metrics(y_true, y_pred)
    ci = bootstrap_ci(y_true, y_pred, n_boot=n_boot)
    row = {"modelo": name}
    for m, v in point.items():
        row[m] = v
        row[f"{m}_lo"], row[f"{m}_hi"] = ci[m]
    return row


def paired_bootstrap(y_true, pred_a, pred_b, metric="macro_f1", n_boot=1000,
                     alpha=0.05, random_state=RANDOM_STATE):
    """Diferencia metric(A) - metric(B) con IC por bootstrap pareado.

    Se remuestrean los mismos índices para ambos modelos. La diferencia es
    significativa (al nivel alpha) si el IC no contiene el 0. `p_value` es la
    proporción bilateral de réplicas en las que el signo de la diferencia se invierte.
    """
    y_true, pred_a, pred_b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    n = len(y_true)
    rng = np.random.default_rng(random_state)

    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)            # LOS MISMOS proyectos para A y para B
        a = compute_metrics(y_true[idx], pred_a[idx])[metric]
        b = compute_metrics(y_true[idx], pred_b[idx])[metric]
        diffs.append(a - b)
    diffs = np.array(diffs)

    point = compute_metrics(y_true, pred_a)[metric] - compute_metrics(y_true, pred_b)[metric]
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p_value = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"diff": point, "diff_lo": lo, "diff_hi": hi, "p_value": p_value,
            "significant": not (lo <= 0 <= hi)}


def ci_halfwidth(row, metric="macro_f1"):
    """Semianchura del IC de una fila de `evaluate`: el umbral de 'empate' (README §6.3)."""
    return (row[f"{metric}_hi"] - row[f"{metric}_lo"]) / 2


def per_class_report(y_true, y_pred, target_names=None):
    """Precisión, recall, F1 y soporte por clase, como DataFrame."""
    rep = classification_report(y_true, y_pred, target_names=target_names,
                                output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T
