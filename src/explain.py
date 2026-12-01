"""Explicaciones con SHAP para el pipeline guardado (modelos de árboles)."""
import warnings

import numpy as np
import pandas as pd

from .config import FEATURE_LABELS


def transform_features(pipe, X):
    """Aplica limpieza + imputación del pipeline (todo menos el clasificador)."""
    return pipe[:-1].transform(X)


def _positive_class(sv):
    if isinstance(sv, list):          # versiones antiguas de shap: lista [clase0, clase1]
        sv = sv[1]
    sv = np.asarray(sv)
    return sv[..., 1] if sv.ndim == 3 else sv


def shap_values(pipe, X):
    """Devuelve (Z, valores SHAP en log-odds de la clase 'mora', valor base)."""
    import shap
    Z = transform_features(pipe, X)
    expl = shap.TreeExplainer(pipe[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # shap avisa del formato de salida de LightGBM binario
        sv = _positive_class(expl.shap_values(Z))
    base = np.ravel(expl.expected_value)[-1]
    return Z, sv, float(base)


def local_contributions(pipe, row_df, top=8):
    """Contribución de cada variable a la predicción de UN cliente (log-odds; > 0 sube el riesgo)."""
    Z, sv, base = shap_values(pipe, row_df)
    out = pd.DataFrame({"variable": Z.columns, "valor": Z.iloc[0].values, "contribucion": sv[0]})
    out["etiqueta"] = out["variable"].map(FEATURE_LABELS).fillna(out["variable"])
    out = out.reindex(out["contribucion"].abs().sort_values(ascending=False).index).head(top)
    return out, base
