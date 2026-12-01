"""Entrena el pipeline final y guarda el artefacto de inferencia.

Uso:  python -m src.train
Lee los hiperparámetros elegidos en el notebook 02 (models/best_params.json), ajusta SOLO con train,
calcula los umbrales de cada escenario con VALIDATION y guarda:
  - models/credit_risk_pipeline.joblib   (limpieza + imputación + modelo)
  - models/model_card.json               (parámetros, umbrales, métricas en validation)
No entrena ni elige umbrales con test. El modelo final se evalúa en el notebook 03; ese mismo conjunto ya se examinó durante el TP.
"""
import json
from datetime import datetime

import joblib
import sklearn

from .config import MODELS_DIR, PREP_FINAL, RANDOM_STATE, SCENARIOS, TARGET
from .data import load_raw, save_split_manifest, split_data
from .evaluation import ranking_metrics, scenario_thresholds, threshold_metrics
from .modeling import build_pipeline

PIPELINE_PATH = MODELS_DIR / "credit_risk_pipeline.joblib"
CARD_PATH = MODELS_DIR / "model_card.json"
PARAMS_PATH = MODELS_DIR / "best_params.json"


def main():
    best = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    name, params = best["model"], best["params"]
    df = load_raw()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    save_split_manifest(X_train, X_val, X_test, y_train, y_val, y_test)

    pipe = build_pipeline(name, params)
    pipe.fit(X_train, y_train)

    p_val = pipe.predict_proba(X_val)[:, 1]
    thresholds = scenario_thresholds(y_val, p_val, SCENARIOS)
    card = {
        "creado": datetime.now().isoformat(timespec="seconds"),
        "modelo": name, "parametros": params, "preparacion": PREP_FINAL,
        "random_state": RANDOM_STATE, "sklearn": sklearn.__version__,
        "columnas_entrada": list(X_train.columns), "objetivo": TARGET,
        "umbrales": {k: {"umbral": round(t, 5), "nombre": SCENARIOS[k]["nombre"],
                         "metricas_validation": {m: round(float(v), 4) for m, v in threshold_metrics(y_val, p_val, t).items()}}
                     for k, t in thresholds.items()},
        "metricas_validation": {k: round(float(v), 4) for k, v in ranking_metrics(y_val, p_val).items()},
        "nota": "Umbrales elegidos con validation. El modelo final se evalúa en notebooks/03; el mismo test ya se examinó durante el TP.",
    }
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, PIPELINE_PATH, compress=3)
    CARD_PATH.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modelo guardado en {PIPELINE_PATH}")
    print(json.dumps(card["metricas_validation"], indent=2))
    return pipe, card


if __name__ == "__main__":
    main()
