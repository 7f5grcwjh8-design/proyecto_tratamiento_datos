"""Red neuronal (MLP) en PyTorch para clasificar vectores de documento.

Responsable: Dani.
Sirve para cualquier representación: Word2Vec (denso), TF-IDF (disperso, scipy.sparse)
o embeddings contextuales (denso). Así las filas "MLP (PyTorch)" de la tabla §6.1
se obtienen con exactamente el mismo modelo y el mismo procedimiento.

Protocolo (igual que en src/sklearn_models.py):
  - Se entrena con train y se hace early stopping con el macro-F1 de validación.
  - Se restauran los pesos de la mejor época.
  - El test NUNCA se usa aquí.

Las etiquetas deben ser enteros 0..K-1: usa un LabelEncoder ajustado en train y
`inverse_transform` antes de guardar las predicciones con src.results.save_predictions.
"""
import copy
import itertools
import time

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from .data import RANDOM_STATE


class MLP(nn.Module):
    """Entrada -> Linear -> ReLU -> Dropout -> Linear -> logits (una salida por clase).

    No lleva softmax al final: nn.CrossEntropyLoss ya la aplica internamente.
    """

    def __init__(self, d_in, n_classes, hidden=512, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def set_seed(seed=RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _to_tensor(X, idx):
    """Filas `idx` de X como tensor float32. Las matrices dispersas se densifican
    solo por lotes, para no tener nunca la matriz TF-IDF completa en memoria densa."""
    xb = X[idx]
    if sparse.issparse(xb):
        xb = xb.toarray()
    return torch.as_tensor(np.asarray(xb), dtype=torch.float32)


@torch.no_grad()
def predict_logits(model, X, batch_size=1024, device=None):
    device = device or default_device()
    model.eval()
    out = []
    for i in range(0, X.shape[0], batch_size):
        idx = np.arange(i, min(i + batch_size, X.shape[0]))
        out.append(model(_to_tensor(X, idx).to(device)).cpu())
    return torch.cat(out)


def predict(model, X, batch_size=1024, device=None):
    """Clase predicha (entero 0..K-1) para cada fila de X."""
    return predict_logits(model, X, batch_size, device).argmax(dim=1).numpy()


def train_mlp(X_tr, y_tr, X_va, y_va, hidden=512, dropout=0.3, lr=1e-3,
              weight_decay=0.0, batch_size=256, max_epochs=50, patience=5,
              weighted_loss=True, seed=RANDOM_STATE, device=None, verbose=True):
    """Entrena un MLP con early stopping sobre el macro-F1 de validación.

    weighted_loss=True pondera la pérdida por clase con pesos "balanced" calculados
    en train (equivalente a class_weight="balanced" de scikit-learn).

    Devuelve (modelo con los pesos de la mejor época, historial por época como DataFrame).
    """
    device = device or default_device()
    set_seed(seed)
    rng = np.random.default_rng(seed)
    y_tr, y_va = np.asarray(y_tr, dtype=np.int64), np.asarray(y_va, dtype=np.int64)
    n_classes = int(max(y_tr.max(), y_va.max())) + 1

    model = MLP(X_tr.shape[1], n_classes, hidden, dropout).to(device)
    weight = None
    if weighted_loss:
        w = compute_class_weight("balanced", classes=np.arange(n_classes), y=y_tr)
        weight = torch.as_tensor(w, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    y_tr_t = torch.as_tensor(y_tr)
    y_va_t = torch.as_tensor(y_va)

    history, best_f1, best_state, bad_epochs = [], -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(X_tr.shape[0])
        total = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = _to_tensor(X_tr, idx).to(device), y_tr_t[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        logits_va = predict_logits(model, X_va, device=device)
        val_loss = loss_fn(logits_va.to(device), y_va_t.to(device)).item()
        y_hat = logits_va.argmax(dim=1).numpy()
        row = {"epoch": epoch,
               "train_loss": total / len(perm),
               "val_loss": val_loss,
               "val_macro_f1": f1_score(y_va, y_hat, average="macro", zero_division=0),
               "val_accuracy": accuracy_score(y_va, y_hat),
               "seconds": time.time() - t0}
        history.append(row)
        if verbose:
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})

        if row["val_macro_f1"] > best_f1:
            best_f1, best_state, bad_epochs = row["val_macro_f1"], copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def tune_mlp_on_val(grid, X_tr, y_tr, X_va, y_va, extra=None, **fixed):
    """Prueba cada combinación de `grid` (p. ej. {"hidden": [256, 512], "dropout": [0.3, 0.5]})
    y devuelve una tabla con el mejor macro-F1 de validación de cada una.

    Mismo formato de columnas que src.sklearn_models.tune_on_val.
    """
    rows = []
    keys = list(grid)
    for vals in itertools.product(*grid.values()):
        params = dict(zip(keys, vals))
        t0 = time.time()
        _, hist = train_mlp(X_tr, y_tr, X_va, y_va, verbose=False, **fixed, **params)
        best = hist.loc[hist["val_macro_f1"].idxmax()]
        row = {**(extra or {}), **params,
               "best_epoch": int(best["epoch"]),
               "val_macro_f1": best["val_macro_f1"],
               "val_accuracy": best["val_accuracy"],
               "fit_seconds": time.time() - t0}
        rows.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    return pd.DataFrame(rows)
