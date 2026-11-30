"""Búsqueda de hiperparámetros con un conjunto de validación fijo.

Responsable: Marco.
Sirve para cualquier representación (TF-IDF disperso, Word2Vec o embeddings
contextuales densos), así que la tabla de §6.1 se rellena con el mismo
procedimiento para todas.

Por qué validación fija y no validación cruzada: todo el equipo comparte los
mismos splits (data/splits/) y la red de PyTorch usa val para early stopping.
Usar el mismo conjunto de validación en todos los modelos hace que las
decisiones sean comparables. El test NUNCA se usa aquí.
"""
import itertools
import time

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score


def param_combinations(grid):
    """{'C': [1, 10], 'class_weight': [None, 'balanced']} -> lista de dicts."""
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]


def tune_on_val(estimator, grid, X_tr, y_tr, X_val, y_val, extra=None, verbose=True):
    """Entrena una copia de `estimator` por cada combinación de `grid` sobre train
    y la puntúa en val. Devuelve un DataFrame con una fila por combinación.

    `extra` permite añadir columnas fijas a cada fila (p. ej. la configuración
    del vectorizador) para juntar varias búsquedas en una sola tabla.
    """
    rows = []
    for params in param_combinations(grid):
        model = clone(estimator).set_params(**params)
        t0 = time.time()
        model.fit(X_tr, y_tr)
        y_hat = model.predict(X_val)
        row = {**(extra or {}), **params,
               "val_macro_f1": f1_score(y_val, y_hat, average="macro", zero_division=0),
               "val_accuracy": accuracy_score(y_val, y_hat),
               "fit_seconds": time.time() - t0}
        rows.append(row)
        if verbose:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return pd.DataFrame(rows)


def best_row(results, metric="val_macro_f1"):
    """Fila con mejor métrica de validación (en caso de empate, la primera)."""
    return results.loc[results[metric].idxmax()]
