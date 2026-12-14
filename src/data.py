"""Carga de datos y construcción de la variable objetivo.

Responsable: Marco.
Usado por: todos los notebooks. No modificar sin avisar al equipo.

La lógica de la etiqueta es la misma que en `notebooks/00_eda.ipynb` (EDA):
se conserva el 90,31 % de los proyectos (punto de control del enunciado).
"""
import ast
import os
import re
from pathlib import Path

import pandas as pd

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CORDIS_DATA_DIR", ROOT))
SPLITS_DIR = ROOT / "data" / "splits"
FIGURES_DIR = ROOT / "figures"


def parse_list(x):
    """Convierte una cadena tipo "[1, 2, 3]" en lista; NaN -> lista vacía.

    Alguna celda está truncada al límite de 32.767 caracteres de Excel: en ese
    caso se recuperan solo los elementos completos (entre comillas).
    """
    if not isinstance(x, str):
        return []
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        return re.findall(r"'([^']+)'", x)


def load_raw(data_dir=DATA_DIR):
    """Devuelve (projects, scivoc) tal cual vienen en los Excel."""
    data_dir = Path(data_dir)
    projects = pd.read_excel(data_dir / "projects.xlsx")
    scivoc = pd.read_excel(data_dir / "SciVocCodes.xlsx")
    return projects, scivoc


def build_hierarchy(scivoc):
    """Devuelve (code_path, code_title): ruta de códigos y nombre de cada término."""
    voc = scivoc.dropna(subset=["code"]).copy()
    voc["code"] = voc["code"].astype(int)
    code_path = {
        c: [int(t) for t in fc.split("/") if t]
        for c, fc in zip(voc["code"], voc["full_code"])
    }
    code_title = dict(zip(voc["code"], voc["title"]))
    return code_path, code_title


def build_labels(projects, scivoc, first_code_only=True):
    """Añade las etiquetas de nivel 1 y 2 y descarta los proyectos sin etiqueta.

    Columnas nuevas: scivoc_codes, label_l1, label_l2, label_l1_name, label_l2_name.
    """
    code_path, code_title = build_hierarchy(scivoc)

    def level_pair(code):
        path = code_path.get(int(code))
        return (path[0], path[1]) if path and len(path) >= 2 else None

    def first_valid_level2(codes):
        for c in (codes[:1] if first_code_only else codes):
            pair = level_pair(c)
            if pair is not None:
                return pair
        return None

    df = projects.copy()
    df["scivoc_codes"] = df["euroSciVocCode"].map(parse_list)
    pairs = df["scivoc_codes"].map(first_valid_level2)
    df = df[pairs.notna()].copy()
    pairs = pairs[pairs.notna()]
    df["label_l1"] = pairs.str[0]
    df["label_l2"] = pairs.str[1]
    df["label_l1_name"] = df["label_l1"].map(code_title)
    df["label_l2_name"] = df["label_l2"].map(code_title)
    return df.reset_index(drop=True)


def load_labeled(data_dir=DATA_DIR):
    """Atajo: carga los Excel y devuelve el DataFrame ya etiquetado."""
    projects, scivoc = load_raw(data_dir)
    return build_labels(projects, scivoc)
