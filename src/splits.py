"""Partición train / validación / test común a todo el proyecto.

Responsable: Marco.
`make_splits` se ejecuta UNA vez (notebook 01) y guarda los projectID en
data/splits/. El resto de notebooks solo llaman a `load_splits`.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import RANDOM_STATE, SPLITS_DIR

# TODO (Marco): fijar las proporciones definitivas y reflejarlas en el README (§3)
VAL_SIZE = 0.15
TEST_SIZE = 0.15


def make_splits(df, label_col="label_l2", val_size=VAL_SIZE, test_size=TEST_SIZE,
                random_state=RANDOM_STATE, out_dir=SPLITS_DIR, overwrite=False):
    """Partición estratificada; guarda train/val/test.csv con la columna projectID."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "train.csv").exists() and not overwrite:
        raise FileExistsError(
            f"Ya existen splits en {out_dir}. Usa overwrite=True solo si el equipo "
            "está de acuerdo: cambiarlos invalida todos los resultados."
        )
    ids, y = df["projectID"], df[label_col]
    ids_trval, ids_test, y_trval, _ = train_test_split(
        ids, y, test_size=test_size, stratify=y, random_state=random_state)
    ids_train, ids_val = train_test_split(
        ids_trval, test_size=val_size / (1 - test_size), stratify=y_trval,
        random_state=random_state)
    for name, s in [("train", ids_train), ("val", ids_val), ("test", ids_test)]:
        s.sort_values().to_frame().to_csv(out_dir / f"{name}.csv", index=False)
    return load_splits(df, out_dir)


def load_splits(df, splits_dir=SPLITS_DIR):
    """Devuelve (train, val, test) como subconjuntos de df, según los projectID guardados."""
    out = []
    for name in ["train", "val", "test"]:
        ids = pd.read_csv(splits_dir / f"{name}.csv")["projectID"]
        out.append(df[df["projectID"].isin(ids)].reset_index(drop=True))
    return tuple(out)
