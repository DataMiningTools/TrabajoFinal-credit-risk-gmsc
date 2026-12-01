"""Métricas, selección de umbral y tablas de ganancia."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def threshold_metrics(y_true, proba, threshold):
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "umbral": float(threshold), "recall": recall_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0), "f1": f1_score(y_true, pred, zero_division=0),
        "marcados_%": pred.mean() * 100, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def ranking_metrics(y_true, proba):
    """Métricas que no dependen del umbral (cómo ordena el modelo a los clientes)."""
    return {"roc_auc": roc_auc_score(y_true, proba), "avg_precision": average_precision_score(y_true, proba),
            "brier": brier_score_loss(y_true, proba)}


def threshold_for_recall(y_true, proba, target_recall):
    """Umbral más alto (mayor precision) con recall >= target_recall."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    cands = np.unique(proba)[::-1]
    pos = y_true.sum()
    order = np.argsort(-proba)
    cum_tp = np.cumsum(y_true[order])
    sorted_p = proba[order]
    ok = np.where(cum_tp / pos >= target_recall)[0][0]
    return float(sorted_p[ok])


def threshold_for_top_k(proba, frac):
    """Umbral para marcar aproximadamente a la fracción `frac` de clientes con más riesgo."""
    return float(np.quantile(np.asarray(proba), 1 - frac))


def threshold_min_cost(y_true, proba, cost_fn_over_fp):
    """Umbral que minimiza costo = cost_fn_over_fp * FN + 1 * FP (en unidades de 'costo de revisar a un cliente')."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    grid = np.unique(np.quantile(proba, np.linspace(0, 1, 1001)))
    costs = []
    for t in grid:
        pred = proba >= t
        fn = ((~pred) & (y_true == 1)).sum()
        fp = (pred & (y_true == 0)).sum()
        costs.append(cost_fn_over_fp * fn + fp)
    return float(grid[int(np.argmin(costs))])


def scenario_thresholds(y_true, proba, scenarios):
    """Calcula el umbral de cada escenario con (y, proba) de VALIDATION."""
    out = {}
    for key, s in scenarios.items():
        if s["tipo"] == "recall_min":
            t = threshold_for_recall(y_true, proba, s["valor"])
        elif s["tipo"] == "top_k":
            t = threshold_for_top_k(proba, s["valor"])
        elif s["tipo"] == "costo":
            t = threshold_min_cost(y_true, proba, s["valor"])
        else:
            raise ValueError(s["tipo"])
        out[key] = t
    return out


def gains_table(y_true, proba, n_bins=10):
    """Deciles de riesgo: tasa de mora y lift por tramo (1 = más riesgo)."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)}).sort_values("p", ascending=False)
    d["decil"] = np.floor(np.arange(len(d)) / len(d) * n_bins).astype(int) + 1
    g = d.groupby("decil").agg(clientes=("y", "size"), moras=("y", "sum"), tasa_mora=("y", "mean"))
    g["lift"] = g["tasa_mora"] / d["y"].mean()
    g["recall_acumulado"] = g["moras"].cumsum() / d["y"].sum()
    return g.reset_index()
