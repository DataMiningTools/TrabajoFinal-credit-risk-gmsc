"""Inferencia fuera del notebook: carga el pipeline guardado y puntúa clientes.

Uso por consola:  python -m src.predict --input clientes.csv --cupo 50 --output resultados.csv
El cupo lo indica el usuario según la capacidad real de revisión; no se presupone un porcentaje.
El CSV puede venir en el formato original de Kaggle (con o sin SeriousDlqin2yrs y Unnamed: 0).
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT_SCENARIO, MODELS_DIR, RAW_FEATURES, SCENARIOS

PIPELINE_PATH = MODELS_DIR / "credit_risk_pipeline.joblib"
CARD_PATH = MODELS_DIR / "model_card.json"


def load_artifacts():
    pipe = joblib.load(PIPELINE_PATH)
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    return pipe, card


def score(df: pd.DataFrame, pipe=None, card=None, scenario=DEFAULT_SCENARIO,
          threshold=None, capacity=None) -> pd.DataFrame:
    """Puntúa clientes; un cupo marca exactamente los primeros del lote."""
    if scenario not in ("cobertura", "capacidad"):
        raise ValueError("Este escenario es solo de análisis; usa cobertura o indica un cupo.")
    if pipe is None or card is None:
        pipe, card = load_artifacts()
    out = df.copy()
    proba = pipe.predict_proba(df[RAW_FEATURES])[:, 1]
    out["prob_mora_grave"] = proba
    if scenario == "capacidad":
        if threshold is not None:
            raise ValueError("El cupo y el umbral no se pueden aplicar a la vez.")
        if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or not 1 <= capacity <= len(df):
            raise ValueError(f"Indica un cupo entero entre 1 y {len(df)}.")
        orden = np.argsort(-proba, kind="stable")
        prioridad = np.zeros(len(df), dtype=int)
        prioridad[orden[:capacity]] = 1
        out["prioridad_revision"] = prioridad
    else:
        if capacity is not None:
            raise ValueError("El cupo solo se usa con el escenario de capacidad.")
        thr = threshold if threshold is not None else card["umbrales"][scenario]["umbral"]
        out["prioridad_revision"] = (proba >= thr).astype(int)
    return out


def main():
    ap = argparse.ArgumentParser(description="Puntúa clientes con el pipeline guardado.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="resultados.csv")
    modo = ap.add_mutually_exclusive_group()
    modo.add_argument("--escenario", default=DEFAULT_SCENARIO, choices=["cobertura"])
    modo.add_argument("--cupo", type=int, help="Número exacto de clientes que se pueden revisar en este lote")
    a = ap.parse_args()
    escenario = "capacidad" if a.cupo is not None else a.escenario
    try:
        res = score(pd.read_csv(a.input), scenario=escenario, capacity=a.cupo)
    except ValueError as exc:
        ap.error(str(exc))
    res.to_csv(a.output, index=False)
    print(f"{len(res)} clientes puntuados; {int(res['prioridad_revision'].sum())} marcados para revisión -> {a.output}")


if __name__ == "__main__":
    main()
