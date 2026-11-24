"""Métricas comunes e intervalos de confianza por bootstrap.

Responsable: Adri.
Todos los modelos se evalúan con `evaluate` para que las tablas sean comparables.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .data import RANDOM_STATE


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def bootstrap_ci(y_true, y_pred, n_boot=1000, alpha=0.05, random_state=RANDOM_STATE):
    """IC al (1 - alpha) de cada métrica, remuestreando el conjunto de evaluación."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        samples.append(compute_metrics(y_true[idx], y_pred[idx]))
    samples = pd.DataFrame(samples)
    lo, hi = samples.quantile(alpha / 2), samples.quantile(1 - alpha / 2)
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


def per_class_report(y_true, y_pred, target_names=None):
    """Precisión, recall, F1 y soporte por clase, como DataFrame."""
    rep = classification_report(y_true, y_pred, target_names=target_names,
                                output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T
