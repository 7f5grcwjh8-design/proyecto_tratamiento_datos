"""Variables administrativas para la extensión «¿Qué aporta el texto?» (README §7).

Responsable: Adri.
Usado por: notebook 06.

Dos conjuntos:

- `BASIC`: las variables administrativas que propone el enunciado, sin relación directa con el
  resumen: coste, contribución de la UE, duración, país coordinador y número de
  países participantes.
- `CALL`: además, el instrumento (`fundingScheme`) y el prefijo del `topic` de
  la convocatoria (p. ej. "ICT", "SC1", "ERC", "MSCA"). No son texto libre, pero
  el topic suele nombrar el área temática, así que se analiza aparte.

Ninguna variable se calcula con estadísticas del conjunto: no hay riesgo de
fuga entre train y test en esta etapa (el escalado se ajusta luego con train).
"""
import numpy as np
import pandas as pd

BASIC_NUMERIC = ["log_total_cost", "log_ec_contribution", "ec_ratio",
                 "duration_months", "n_countries"]
BASIC_CATEGORICAL = ["coordinatorCountry"]
CALL_CATEGORICAL = ["fundingScheme", "topic_prefix"]

FEATURE_SETS = {
    "basic": (BASIC_NUMERIC, BASIC_CATEGORICAL),
    "call": (BASIC_NUMERIC, BASIC_CATEGORICAL + CALL_CATEGORICAL),
}


def build_metadata(df):
    """Devuelve un DataFrame (mismo índice que df) con todas las variables administrativas."""
    out = pd.DataFrame(index=df.index)
    total = df["totalCost"].where(df["totalCost"] > 0)
    out["log_total_cost"] = np.log1p(df["totalCost"].clip(lower=0))
    out["log_ec_contribution"] = np.log1p(df["ecMaxContribution"].clip(lower=0))
    out["ec_ratio"] = (df["ecMaxContribution"] / total).clip(upper=1.5)  # NaN si coste 0
    out["duration_months"] = (df["endDate"] - df["startDate"]).dt.days / 30.44
    out["n_countries"] = df["countryContr"].fillna("").str.count(r"[A-Z]{2}\|").astype(float)
    out["coordinatorCountry"] = df["coordinatorCountry"].fillna("NA").astype(str)
    out["fundingScheme"] = df["fundingScheme"].fillna("NA").astype(str)
    out["topic_prefix"] = df["topic"].fillna("NA").astype(str).str.split("-").str[0]
    return out


def feature_columns(feature_set):
    numeric, categorical = FEATURE_SETS[feature_set]
    return numeric, categorical
