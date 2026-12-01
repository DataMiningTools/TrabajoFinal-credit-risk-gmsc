"""Perfiles sintéticos para probar la interfaz; no sirven para evaluar el modelo."""

import numpy as np
import pandas as pd

from .config import RAW_FEATURES


def make_demo_clients(n=500, seed=42):
    """Genera entradas plausibles sin copiar filas ni etiquetas del dataset."""
    rng = np.random.default_rng(seed)
    income_missing = rng.random(n) < 0.18
    income = rng.lognormal(mean=np.log(4800), sigma=0.65, size=n).round()
    income[income_missing] = np.nan
    debt_ratio = rng.beta(2, 5, size=n).round(4)
    debt_ratio[income_missing] = rng.integers(100, 3500, size=income_missing.sum())
    late_choices = [0, 1, 2, 3]

    demo = pd.DataFrame({
        "RevolvingUtilizationOfUnsecuredLines": rng.beta(1.3, 2.2, size=n).round(4),
        "age": rng.integers(21, 80, size=n),
        "NumberOfTime30-59DaysPastDueNotWorse": rng.choice(late_choices, n, p=[0.78, 0.16, 0.05, 0.01]),
        "DebtRatio": debt_ratio,
        "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 16, size=n),
        "NumberOfTimes90DaysLate": rng.choice(late_choices, n, p=[0.88, 0.09, 0.025, 0.005]),
        "NumberRealEstateLoansOrLines": rng.choice([0, 1, 2, 3], n, p=[0.35, 0.42, 0.20, 0.03]),
        "NumberOfTime60-89DaysPastDueNotWorse": rng.choice(late_choices, n, p=[0.88, 0.09, 0.025, 0.005]),
        "NumberOfDependents": rng.choice([0, 1, 2, 3, 4], n, p=[0.38, 0.25, 0.22, 0.11, 0.04]),
    })
    return demo[RAW_FEATURES]
