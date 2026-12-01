"""Inferencia fuera del notebook: carga el pipeline guardado y puntúa clientes.

Uso por consola:  python -m src.predict --input clientes.csv --escenario cobertura --output resultados.csv
El CSV puede venir en el formato original de Kaggle (con o sin SeriousDlqin2yrs y Unnamed: 0).
"""
import argparse
import json

import joblib
import pandas as pd

from .config import DEFAULT_SCENARIO, MODELS_DIR, RAW_FEATURES, SCENARIOS

PIPELINE_PATH = MODELS_DIR / "credit_risk_pipeline.joblib"
CARD_PATH = MODELS_DIR / "model_card.json"


def load_artifacts():
    pipe = joblib.load(PIPELINE_PATH)
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    return pipe, card


def score(df: pd.DataFrame, pipe=None, card=None, scenario=DEFAULT_SCENARIO, threshold=None) -> pd.DataFrame:
    """Devuelve el DataFrame con probabilidad de mora y decisión de priorización."""
    if pipe is None or card is None:
        pipe, card = load_artifacts()
    thr = threshold if threshold is not None else card["umbrales"][scenario]["umbral"]
    out = df.copy()
    proba = pipe.predict_proba(df[RAW_FEATURES])[:, 1]
    out["prob_mora_grave"] = proba
    out["prioridad_revision"] = (proba >= thr).astype(int)
    return out


def main():
    ap = argparse.ArgumentParser(description="Puntúa clientes con el pipeline guardado.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="resultados.csv")
    ap.add_argument("--escenario", default=DEFAULT_SCENARIO, choices=list(SCENARIOS))
    a = ap.parse_args()
    res = score(pd.read_csv(a.input), scenario=a.escenario)
    res.to_csv(a.output, index=False)
    print(f"{len(res)} clientes puntuados; {int(res['prioridad_revision'].sum())} marcados para revisión -> {a.output}")


if __name__ == "__main__":
    main()
