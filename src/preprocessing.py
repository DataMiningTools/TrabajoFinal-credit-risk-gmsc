"""Preparación reproducible: limpieza con reglas de negocio (transformer propio) + imputación/escalado.

Todo lo que se 'aprende' de los datos (percentiles de recorte, medianas, medias del escalado) se ajusta
SOLO con train, porque vive dentro de un Pipeline. Las reglas fijas (edad 0, códigos 96/98) no aprenden nada.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CONTINUOUS_COLS, LATE_CODES, LATE_COLS, PREP_FINAL, RAW_FEATURES

FLAG_LATE = "late_code_96_98"
FLAG_INCOME = "income_missing"
TOTAL_LATE = "total_late"


class CreditCleaner(BaseEstimator, TransformerMixin):
    """Reglas de limpieza del TF1, encapsuladas para que corran igual en entrenamiento, validación y app.

    Parámetros
    ----------
    late_codes : 'keep' | 'nan' | 'flag_nan'
        Qué hacer con los valores 96/98 de las variables de atrasos (269 filas, 54.65% de mora en el TP1).
        'flag_nan' = crear indicador `late_code_96_98` y poner esos valores como faltantes.
    income_flag : añade `income_missing` (1 si MonthlyIncome es nulo).
    debt_ratio_no_income : 'keep' | 'nan'. Si falta el ingreso, DebtRatio no es una razón (mediana 1,159 contra
        0.30 cuando hay ingreso); 'nan' lo marca como faltante en esas filas.
    clip_quantile : recorta las variables continuas en el percentil indicado, calculado con train (None = no recorta).
    total_late : añade `total_late` = suma de los tres tipos de atraso.
    log1p : aplica log1p a las variables asimétricas (útil para regresión logística).
    """

    def __init__(self, late_codes="flag_nan", income_flag=True, debt_ratio_no_income="nan",
                 clip_quantile=0.99, total_late=True, log1p=False):
        self.late_codes = late_codes
        self.income_flag = income_flag
        self.debt_ratio_no_income = debt_ratio_no_income
        self.clip_quantile = clip_quantile
        self.total_late = total_late
        self.log1p = log1p

    # --- utilidades -------------------------------------------------------------------------------
    def _rules(self, X):
        """Reglas fijas (no dependen de train)."""
        missing = [c for c in RAW_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Faltan columnas en la entrada: {missing}")
        X = X[RAW_FEATURES].copy().astype("float64")
        X.loc[(X["age"] <= 0), "age"] = np.nan                        # edad 0 no es válida
        code_mask = X[LATE_COLS].isin(LATE_CODES).any(axis=1)
        if self.late_codes in ("nan", "flag_nan"):
            X[LATE_COLS] = X[LATE_COLS].mask(X[LATE_COLS].isin(LATE_CODES))
        if self.late_codes == "flag_nan":
            X[FLAG_LATE] = code_mask.astype("float64")
        if self.income_flag:
            X[FLAG_INCOME] = X["MonthlyIncome"].isna().astype("float64")
        if self.debt_ratio_no_income == "nan":
            X.loc[X["MonthlyIncome"].isna(), "DebtRatio"] = np.nan
        if self.total_late:
            X[TOTAL_LATE] = X[LATE_COLS].fillna(0).sum(axis=1)
        return X

    @property
    def output_columns_(self):
        cols = list(RAW_FEATURES)
        if self.late_codes == "flag_nan":
            cols.append(FLAG_LATE)
        if self.income_flag:
            cols.append(FLAG_INCOME)
        if self.total_late:
            cols.append(TOTAL_LATE)
        return cols

    # --- API scikit-learn -------------------------------------------------------------------------
    def fit(self, X, y=None):
        X = self._rules(X)
        self.clip_bounds_ = {}
        if self.clip_quantile is not None:
            for c in CONTINUOUS_COLS:
                self.clip_bounds_[c] = float(X[c].quantile(self.clip_quantile))
        self.feature_names_in_ = np.array(RAW_FEATURES)
        return self

    def transform(self, X):
        X = self._rules(X)
        for c, hi in self.clip_bounds_.items():
            X[c] = X[c].clip(lower=0, upper=hi)
        if self.log1p:
            for c in CONTINUOUS_COLS + LATE_COLS + ([TOTAL_LATE] if self.total_late else []):
                X[c] = np.log1p(X[c].clip(lower=0))
        return X[self.output_columns_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.output_columns_)


def build_preprocessor(prep_config=None, scale=False, log1p=False):
    """CreditCleaner + imputación (NumberOfDependents -> 0, resto -> mediana de train) + escalado opcional."""
    cfg = dict(PREP_FINAL if prep_config is None else prep_config)
    cfg["log1p"] = log1p
    cleaner = CreditCleaner(**cfg)
    cols = cleaner.output_columns_
    dep = ["NumberOfDependents"]
    rest = [c for c in cols if c not in dep]

    def branch(imputer):
        steps = [("imputer", imputer)]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps)

    ct = ColumnTransformer(
        [("dependientes", branch(SimpleImputer(strategy="constant", fill_value=0)), dep),
         ("resto", branch(SimpleImputer(strategy="median")), rest)],
        verbose_feature_names_out=False,
    )
    pipe = Pipeline([("cleaner", cleaner), ("imputer_scaler", ct)])
    pipe.set_output(transform="pandas")
    return pipe
