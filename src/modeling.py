"""Definición de modelos y espacios de búsqueda de hiperparámetros (Optuna)."""
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .config import PREP_FINAL, RANDOM_STATE
from .experiments import make_pipeline

# La regresión logística necesita variables escaladas y menos asimétricas; los árboles no.
NEEDS_SCALING = {"logreg": True}
NEEDS_LOG = {"logreg": True}


def build_model(name, params=None):
    p = dict(params or {})
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return LogisticRegression(max_iter=3000, random_state=RANDOM_STATE, **p)
    if name == "rf":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1, **{"n_estimators": 200, **p})
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=RANDOM_STATE, **p)
    if name == "lgbm":
        return LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=1, deterministic=True,
                              force_row_wise=True, **p)
    raise ValueError(name)


def build_pipeline(name, params=None, prep_config=None):
    """Pipeline completo (limpieza -> imputación/escalado -> modelo) listo para fit / predict_proba."""
    cfg = PREP_FINAL if prep_config is None else prep_config
    return make_pipeline(build_model(name, params), cfg,
                         scale=NEEDS_SCALING.get(name, False), log1p=NEEDS_LOG.get(name, False))


def suggest_params(name, trial):
    """Espacios de búsqueda acotados (el objetivo es una búsqueda razonable y trazable, no exhaustiva)."""
    if name == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 10, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    if name == "rf":
        return {"max_depth": trial.suggest_int("max_depth", 4, 14),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 200, log=True),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced_subsample"])}
    if name == "lgbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 8, 64, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0), "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    raise ValueError(name)
