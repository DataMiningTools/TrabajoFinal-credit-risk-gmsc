"""Utilidades de experimentación: validación cruzada sobre train, ablaciones y registro en MLflow."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE
from .preprocessing import build_preprocessor

SCORING = {"roc_auc": "roc_auc", "avg_precision": "average_precision", "brier": "neg_brier_score"}


def make_cv(n_splits=5):
    """Los MISMOS folds para todos los modelos (comparación justa)."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def make_pipeline(model, prep_config=None, scale=False, log1p=False):
    return Pipeline([("prep", build_preprocessor(prep_config, scale=scale, log1p=log1p)), ("clf", model)])


def cv_evaluate(pipe, X, y, cv=None, n_jobs=1):
    """Devuelve media y desviación (entre folds) de ROC-AUC, AP y Brier, más el tiempo de ajuste."""
    cv = cv or make_cv()
    t0 = time.time()
    res = cross_validate(clone(pipe), X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs)
    out = {}
    for m in SCORING:
        v = res[f"test_{m}"] * (-1 if m == "brier" else 1)
        out[f"{m}_mean"], out[f"{m}_std"] = float(np.mean(v)), float(np.std(v))
    out["seg_cv"] = round(time.time() - t0, 1)
    return out


def log_run(experiment, run_name, params, metrics, tags=None):
    """Registra una corrida en MLflow (SQLite local). Si MLflow no está disponible, no rompe el notebook."""
    try:
        import mlflow
        from .config import ROOT
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.floating))})
            if tags:
                mlflow.set_tags(tags)
    except Exception as e:  # pragma: no cover
        print(f"[aviso] MLflow no registró '{run_name}': {e}")
