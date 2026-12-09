"""Análisis de errores apoyado en la taxonomía EuroSciVoc.

Responsable: Adri.
Usado por: notebook 05 (README §6.5).

Para cada error (y_pred != y_true) responde a dos preguntas del enunciado:

1. ¿Es un error entre categorías HERMANAS? La clase predicha cuelga de la
   misma raíz de nivel 1 que la real.
2. ¿Es un error por AMBIGÜEDAD DE LA ETIQUETA? La clase predicha es una de las
   categorías de nivel 2 del propio proyecto que se descartaron al quedarnos
   solo con la primera. Esos errores no son realmente fallos del modelo.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .data import build_hierarchy


def taxonomy_maps(scivoc):
    """Devuelve (l2_to_l1, code_title): raíz de cada clase de nivel 2 y nombres."""
    code_path, code_title = build_hierarchy(scivoc)
    l2_to_l1 = {path[1]: path[0] for path in code_path.values() if len(path) >= 2}
    return l2_to_l1, code_title


def all_level2(codes, scivoc):
    """Para cada lista de códigos, el conjunto de TODAS sus categorías válidas de nivel 2."""
    code_path, _ = build_hierarchy(scivoc)

    def level2_set(cs):
        return {code_path[int(c)][1] for c in cs
                if int(c) in code_path and len(code_path[int(c)]) >= 2}

    return [level2_set(cs) for cs in codes]


def error_breakdown(y_true, y_pred, l2_to_l1, project_l2_sets=None):
    """Tabla por error: real, predicha, si son hermanas y si la predicha era una etiqueta descartada."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    wrong = np.flatnonzero(y_true != y_pred)
    out = pd.DataFrame({
        "pos": wrong,
        "y_true": y_true[wrong],
        "y_pred": y_pred[wrong],
    })
    out["sibling"] = [l2_to_l1.get(t) == l2_to_l1.get(p)
                      for t, p in zip(out["y_true"], out["y_pred"])]
    if project_l2_sets is not None:
        out["in_discarded"] = [p in project_l2_sets[i]
                               for i, p in zip(out["pos"], out["y_pred"])]
    return out


def summarize_errors(y_true, y_pred, l2_to_l1, project_l2_sets=None):
    """Resumen en una fila: tasa de error, % hermanas y % que eran etiqueta descartada."""
    errs = error_breakdown(y_true, y_pred, l2_to_l1, project_l2_sets)
    row = {
        "n": len(y_true),
        "errores": len(errs),
        "tasa_error": len(errs) / len(y_true),
        "pct_hermanas": errs["sibling"].mean() if len(errs) else np.nan,
    }
    if project_l2_sets is not None:
        row["pct_etiqueta_descartada"] = errs["in_discarded"].mean() if len(errs) else np.nan
        row["pct_hermana_o_descartada"] = ((errs["sibling"] | errs["in_discarded"]).mean()
                                           if len(errs) else np.nan)
    return row


def sibling_rate_by_chance(y_true, y_pred_dist, l2_to_l1):
    """% de errores entre hermanas que cabría esperar por azar.

    Supone que, cuando el modelo se equivoca, la clase predicha se elige con la
    distribución `y_pred_dist` (dict clase -> probabilidad) entre las clases
    distintas de la real. Sirve de referencia para interpretar `pct_hermanas`.
    """
    classes = np.array(list(y_pred_dist))
    probs = np.array([y_pred_dist[c] for c in classes])
    roots = np.array([l2_to_l1.get(c) for c in classes])
    rates = []
    for t in np.asarray(y_true):
        mask = classes != t
        p = probs[mask] / probs[mask].sum()
        rates.append(p[roots[mask] == l2_to_l1.get(t)].sum())
    return float(np.mean(rates))


def top_confusions(y_true, y_pred, code_title, l2_to_l1, k=15):
    """Las k parejas (real -> predicha) más frecuentes entre los errores."""
    errs = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    errs = errs[errs["y_true"] != errs["y_pred"]]
    counts = errs.value_counts().rename("n").reset_index().head(k)
    counts["real"] = counts["y_true"].map(code_title)
    counts["predicha"] = counts["y_pred"].map(code_title)
    counts["hermanas"] = counts["y_true"].map(l2_to_l1) == counts["y_pred"].map(l2_to_l1)
    return counts[["real", "predicha", "n", "hermanas"]]


def taxonomy_order(classes, l2_to_l1, code_title):
    """Ordena las clases agrupándolas por raíz de nivel 1 (para la matriz de confusión)."""
    return sorted(classes, key=lambda c: (code_title.get(l2_to_l1.get(c), ""),
                                          code_title.get(c, "")))


def plot_confusion(y_true, y_pred, l2_to_l1, code_title, ax=None, title=None):
    """Matriz de confusión normalizada por filas (recall), agrupada por raíz de nivel 1.

    Los recuadros marcan los bloques de categorías hermanas: un error dentro de
    un recuadro es una confusión entre hermanas.
    """
    classes = taxonomy_order(np.unique(np.concatenate([y_true, y_pred])),
                             l2_to_l1, code_title)
    cm = confusion_matrix(y_true, y_pred, labels=classes).astype(float)
    cm = np.divide(cm, cm.sum(axis=1, keepdims=True),
                   out=np.zeros_like(cm), where=cm.sum(axis=1, keepdims=True) > 0)

    if ax is None:
        _, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    names = [code_title.get(c, str(c)) for c in classes]
    ax.set_xticks(range(len(classes)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), names, fontsize=7)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")

    roots = [l2_to_l1.get(c) for c in classes]
    start = 0
    for i in range(1, len(classes) + 1):
        if i == len(classes) or roots[i] != roots[start]:
            ax.add_patch(plt.Rectangle((start - 0.5, start - 0.5), i - start, i - start,
                                       fill=False, edgecolor="#d62728", linewidth=1.2))
            start = i
    plt.colorbar(im, ax=ax, fraction=0.04, label="Proporción de la clase real")
    if title:
        ax.set_title(title)
    return ax
