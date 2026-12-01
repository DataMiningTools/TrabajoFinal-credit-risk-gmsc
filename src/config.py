"""Configuración central del proyecto (rutas, semilla, columnas y escenarios de umbral)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "cs-training.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TARGET = "SeriousDlqin2yrs"
INDEX_COL = "Unnamed: 0"

# Mismo split que el TP1: 70 / 15 / 15 estratificado (para que los resultados sean comparables).
VAL_SIZE = 0.15
TEST_SIZE = 0.15

RAW_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]
LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
LATE_CODES = (96, 98)
CONTINUOUS_COLS = ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome"]

# Configuración de preparación del TP1 (punto de partida) y de la versión final del TF1.
# La final se eligió con la ablación del notebook 02 (validación cruzada solo sobre train).
PREP_TP1 = dict(late_codes="keep", income_flag=False, debt_ratio_no_income="keep",
                clip_quantile=None, total_late=False, log1p=False)
PREP_FINAL = dict(late_codes="flag_nan", income_flag=False, debt_ratio_no_income="keep",
                  clip_quantile=0.99, total_late=False, log1p=False)

# Escenarios de umbral. El dataset NO trae costos reales: son supuestos explícitos.
SCENARIOS = {
    "cobertura": {
        "nombre": "Cobertura: detectar al menos 70% de las moras",
        "tipo": "recall_min", "valor": 0.70,
        "descripcion": "Criterio de utilidad definido en el TP1 (recall >= 0.70) con la mayor precision posible.",
    },
    "capacidad": {
        "nombre": "Capacidad: revisar al 10% de clientes con más riesgo",
        "tipo": "top_k", "valor": 0.10,
        "descripcion": "Para un equipo que solo puede revisar 1 de cada 10 clientes.",
    },
    "costo": {
        "nombre": "Costo: dejar pasar una mora cuesta 5 veces revisar a un cliente",
        "tipo": "costo", "valor": 5.0,
        "descripcion": "Supuesto ilustrativo (costo FN = 5 x costo FP); minimiza el costo total esperado.",
    },
}
DEFAULT_SCENARIO = "cobertura"

# Nombres legibles para la app y los gráficos
FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "Uso de líneas de crédito (tarjetas)",
    "age": "Edad",
    "NumberOfTime30-59DaysPastDueNotWorse": "Atrasos de 30-59 días",
    "DebtRatio": "Razón de deuda (DebtRatio)",
    "MonthlyIncome": "Ingreso mensual",
    "NumberOfOpenCreditLinesAndLoans": "Líneas de crédito y préstamos abiertos",
    "NumberOfTimes90DaysLate": "Atrasos de 90+ días",
    "NumberRealEstateLoansOrLines": "Préstamos inmobiliarios",
    "NumberOfTime60-89DaysPastDueNotWorse": "Atrasos de 60-89 días",
    "NumberOfDependents": "Dependientes",
    "late_code_96_98": "Código especial 96/98 en atrasos",
    "income_missing": "Ingreso no informado",
    "total_late": "Total de atrasos",
}
